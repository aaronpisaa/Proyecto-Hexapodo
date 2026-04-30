#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import gym
import numpy as np
import yaml
from packaging import version

from isaaclab.app import AppLauncher

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Train low-level PPO 6-phase with RSL-RL")

parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--max_iterations", type=int, default=2000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--log_dir", type=str, default="/workspace/isaaclab/source/fusion_hexapod/logs/")
parser.add_argument("--experiment_name", type=str, default="hexapod_lowlevel_6phase_rslrl_tracking_v1")
parser.add_argument("--run_name", type=str, default="")
parser.add_argument("--logger", type=str, default="tensorboard", choices=["tensorboard", "wandb", "neptune"])
parser.add_argument(
    "--render_interval",
    type=int,
    default=None,
    help=(
        "Cada cuántos physics steps renderizar. En GUI, valores más altos aceleran "
        "el entrenamiento a costa de una visualización más entrecortada. Ej: 16 o 32."
    ),
)
parser.add_argument(
    "--debug_env_count",
    type=int,
    default=1,
    help="Cantidad de entornos con debug detallado por step. Bajar esto acelera entrenamiento con GUI.",
)

parser.add_argument(
    "--tracking_key",
    type=str,
    default=None,
    help=(
        "Clave exacta de tracking a usar para best_tracking. "
        "Puede ser una sola clave (ej: rew_tracking_lin_vel) "
        "o suma de varias separadas por '+' "
        "(ej: rew_tracking_lin_vel+rew_tracking_ang_vel)."
    ),
)
parser.add_argument(
    "--tracking_candidates",
    type=str,
    default="tracking,tracking_reward,rew_tracking,reward_tracking,tracking_total,tracking_combined,track_reward,track",
    help="Claves alternativas separadas por coma. Solo se usan si --tracking_key no está definido.",
)
parser.add_argument(
    "--tracking_reduction",
    type=str,
    default="mean",
    choices=["mean", "sum"],
    help="Cómo consolidar tracking por episodio para elegir best_tracking.pt.",
)
parser.add_argument(
    "--save_last_every_iters",
    type=int,
    default=25,
    help="Cada cuántas iteraciones guardar last.pt.",
)
parser.add_argument(
    "--checkpoint_poll_s",
    type=float,
    default=5.0,
    help="Cada cuántos segundos evaluar si corresponde guardar checkpoints.",
)

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -----------------------------------------------------------------------------
# PATHS
# -----------------------------------------------------------------------------
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(THIS_DIR)
PROJECT_ROOT = os.path.dirname(PKG_ROOT)
SOURCE_ROOT = os.path.dirname(PROJECT_ROOT)

for p in [PROJECT_ROOT, SOURCE_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

# -----------------------------------------------------------------------------
# VERSION CHECK
# -----------------------------------------------------------------------------
RSL_RL_MIN_VERSION = "3.0.1"
installed_version = metadata.version("rsl-rl-lib")
if version.parse(installed_version) < version.parse(RSL_RL_MIN_VERSION):
    raise RuntimeError(
        f"rsl-rl-lib instalado: {installed_version}. "
        f"Se requiere al menos {RSL_RL_MIN_VERSION}."
    )

# -----------------------------------------------------------------------------
# IMPORTS
# -----------------------------------------------------------------------------
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlVecEnvWrapper,
    handle_deprecated_rsl_rl_cfg,
)

from hiercherical_controller.envs.hexapod_lowlevel_6phase_env_cfg import HexapodLowLevel6PhaseEnvCfg
from hiercherical_controller.envs.hexapod_lowlevel_6phase_env import HexapodLowLevel6PhaseEnv

# -----------------------------------------------------------------------------
# GLOBALS
# -----------------------------------------------------------------------------
ROLLOUTS = 256

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------
def parse_candidate_csv(text: str | None) -> list[str]:
    if not text:
        return []
    return [x.strip() for x in text.split(",") if x.strip()]


def to_plain_python(obj: Any):
    if isinstance(obj, dict):
        return {str(k): to_plain_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain_python(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return obj


def recursive_find(mapping: Any, key: str):
    if isinstance(mapping, dict):
        if key in mapping:
            return mapping[key]
        for v in mapping.values():
            out = recursive_find(v, key)
            if out is not None:
                return out
    return None


def to_env_vector(value: Any, num_envs: int) -> np.ndarray | None:
    if value is None:
        return None

    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().numpy().reshape(-1)
    elif isinstance(value, np.ndarray):
        arr = value.reshape(-1)
    elif isinstance(value, (list, tuple)):
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    else:
        try:
            scalar = float(value)
            arr = np.full((num_envs,), scalar, dtype=np.float64)
        except Exception:
            return None

    if arr.size == 0:
        return None
    if arr.size == 1:
        return np.full((num_envs,), float(arr[0]), dtype=np.float64)
    if arr.size < num_envs:
        pad = np.full((num_envs,), np.nan, dtype=np.float64)
        pad[: arr.size] = arr.astype(np.float64)
        return pad
    return arr[:num_envs].astype(np.float64)


def extract_metric_from_mapping(mapping: Any, num_envs: int, key_spec: str | None, candidate_keys: list[str]) -> np.ndarray | None:
    if key_spec:
        keys = [k.strip() for k in key_spec.split("+") if k.strip()]
        if not keys:
            return None

        acc = None
        found_any = False
        for key in keys:
            value = recursive_find(mapping, key)
            vec = to_env_vector(value, num_envs)
            if vec is None:
                continue
            found_any = True
            if acc is None:
                acc = vec
            else:
                acc = np.nan_to_num(acc, nan=0.0) + np.nan_to_num(vec, nan=0.0)
        return acc if found_any else None

    for key in candidate_keys:
        value = recursive_find(mapping, key)
        vec = to_env_vector(value, num_envs)
        if vec is not None:
            return vec

    return None


def extract_tracking_vector(
    info: Any,
    env: Any,
    num_envs: int,
    tracking_key: str | None,
    tracking_candidates: list[str],
) -> np.ndarray | None:
    vec = extract_metric_from_mapping(info, num_envs, tracking_key, tracking_candidates)
    if vec is not None:
        return vec

    if hasattr(env, "get_debug_row"):
        rows = []
        found_any = False
        for env_id in range(num_envs):
            try:
                row = env.get_debug_row(env_id)
            except Exception:
                row = None
            rows.append(row if isinstance(row, dict) else {})
        if rows:
            if tracking_key:
                keys = [k.strip() for k in tracking_key.split("+") if k.strip()]
                values = np.zeros((num_envs,), dtype=np.float64)
                mask = np.zeros((num_envs,), dtype=bool)
                for key in keys:
                    partial = np.full((num_envs,), np.nan, dtype=np.float64)
                    for i, row in enumerate(rows):
                        val = recursive_find(row, key)
                        if val is None:
                            continue
                        try:
                            partial[i] = float(val)
                        except Exception:
                            continue
                    ok = np.isfinite(partial)
                    if np.any(ok):
                        found_any = True
                        values = values + np.nan_to_num(partial, nan=0.0)
                        mask = np.logical_or(mask, ok)
                if found_any:
                    values[~mask] = np.nan
                    return values
            else:
                for key in tracking_candidates:
                    values = np.full((num_envs,), np.nan, dtype=np.float64)
                    for i, row in enumerate(rows):
                        val = recursive_find(row, key)
                        if val is None:
                            continue
                        try:
                            values[i] = float(val)
                        except Exception:
                            continue
                    if np.any(np.isfinite(values)):
                        return values

    return None


def write_yaml(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            to_plain_python(payload),
            f,
            sort_keys=False,
            allow_unicode=True,
        )


def build_env_cfg_snapshot(env_cfg: HexapodLowLevel6PhaseEnvCfg) -> dict[str, Any]:
    """Keep config logging small enough to avoid stalling before training starts."""
    return {
        "sim": {
            "device": env_cfg.sim.device,
            "dt": env_cfg.sim.dt,
            "render_interval": env_cfg.sim.render_interval,
            "gravity": env_cfg.sim.gravity,
        },
        "scene": {
            "num_envs": env_cfg.scene.num_envs,
            "env_spacing": env_cfg.scene.env_spacing,
            "replicate_physics": env_cfg.scene.replicate_physics,
        },
        "env": {
            "decimation": env_cfg.decimation,
            "episode_length_s": env_cfg.episode_length_s,
            "action_space": env_cfg.action_space,
            "observation_space": env_cfg.observation_space,
            "command_resample_s": env_cfg.command_resample_s,
            "max_d_cmd_rich": env_cfg.max_d_cmd_rich,
            "default_rich_command": env_cfg.default_rich_command,
            "debug_env_count": env_cfg.debug_env_count,
        },
        "termination": {
            "base_height_min": env_cfg.base_height_min,
            "base_height_band": env_cfg.base_height_band,
            "base_height_band_timeout_s": env_cfg.base_height_band_timeout_s,
            "terminate_on_base_contact": env_cfg.terminate_on_base_contact,
            "base_contact_force_threshold": env_cfg.base_contact_force_threshold,
            "max_lateral": env_cfg.max_lateral,
            "roll_limit": env_cfg.roll_limit,
            "pitch_limit": env_cfg.pitch_limit,
        },
        "curriculum": {
            "use_curriculum": env_cfg.use_curriculum,
            "curriculum_initial_progress": env_cfg.curriculum_initial_progress,
            "curriculum_delta_per_env_reset": env_cfg.curriculum_delta_per_env_reset,
            "curriculum_use_perf_gate": env_cfg.curriculum_use_perf_gate,
        },
    }


# -----------------------------------------------------------------------------
# RUNNER CFG
# -----------------------------------------------------------------------------
@configclass
class HexapodLowLevel6PhasePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    device = "cuda:0"

    num_steps_per_env = ROLLOUTS
    max_iterations = 2000
    save_interval = 10_000_000

    experiment_name = "hexapod_lowlevel_6phase_rslrl_tracking_v1"
    run_name = ""
    logger = "tensorboard"

    empirical_normalization = False
    check_for_nan = True
    clip_actions = None

    actor = RslRlMLPModelCfg(
        hidden_dims=[1024, 512],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=0.35,
            std_type="scalar",
        ),
    )

    critic = RslRlMLPModelCfg(
        hidden_dims=[1024, 512],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=None,
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=8,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


def build_rsl_rl_cfg(device: str):
    cfg = HexapodLowLevel6PhasePPORunnerCfg()
    cfg.device = device
    cfg.seed = args_cli.seed
    cfg.num_steps_per_env = ROLLOUTS
    cfg.max_iterations = args_cli.max_iterations
    cfg.experiment_name = args_cli.experiment_name
    cfg.run_name = args_cli.run_name
    cfg.logger = args_cli.logger
    cfg.obs_groups = {
        "actor": ["policy"],
        "critic": ["policy"],
    }
    return cfg


# -----------------------------------------------------------------------------
# EPISODE STATS WRAPPER
# -----------------------------------------------------------------------------
class EpisodeStatsWrapper(gym.Wrapper):
    def __init__(
        self,
        env,
        num_envs: int,
        rolling_window: int = 100,
        tracking_key: str | None = None,
        tracking_candidates: list[str] | None = None,
        tracking_reduction: str = "mean",
    ):
        super().__init__(env)
        self.num_envs = int(num_envs)
        self.rolling_window = int(rolling_window)

        self.tracking_key = tracking_key
        self.tracking_candidates = tracking_candidates or []
        self.tracking_reduction = str(tracking_reduction).lower()

        self.global_step = 0
        self.ep_returns = np.zeros(self.num_envs, dtype=np.float64)
        self.ep_lengths = np.zeros(self.num_envs, dtype=np.int64)

        self.ep_tracking_sum = np.zeros(self.num_envs, dtype=np.float64)
        self.ep_tracking_count = np.zeros(self.num_envs, dtype=np.int64)

        self.finished_returns = deque(maxlen=self.rolling_window)
        self.finished_lengths = deque(maxlen=self.rolling_window)
        self.finished_tracking = deque(maxlen=self.rolling_window)

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        reward_np = reward.detach().cpu().numpy().reshape(-1) if isinstance(reward, torch.Tensor) else np.asarray(reward).reshape(-1)
        terminated_np = terminated.detach().cpu().numpy().reshape(-1).astype(bool) if isinstance(terminated, torch.Tensor) else np.asarray(terminated).reshape(-1).astype(bool)
        truncated_np = truncated.detach().cpu().numpy().reshape(-1).astype(bool) if isinstance(truncated, torch.Tensor) else np.asarray(truncated).reshape(-1).astype(bool)

        done_np = np.logical_or(terminated_np, truncated_np)

        self.ep_returns += reward_np
        self.ep_lengths += 1
        self.global_step += self.num_envs

        tracking_np = extract_tracking_vector(
            info=info,
            env=self.env,
            num_envs=self.num_envs,
            tracking_key=self.tracking_key,
            tracking_candidates=self.tracking_candidates,
        )
        if tracking_np is not None:
            mask = np.isfinite(tracking_np)
            self.ep_tracking_sum[mask] += tracking_np[mask]
            self.ep_tracking_count[mask] += 1

        done_ids = np.where(done_np)[0]
        for idx in done_ids:
            self.finished_returns.append(float(self.ep_returns[idx]))
            self.finished_lengths.append(int(self.ep_lengths[idx]))

            if self.ep_tracking_count[idx] > 0:
                if self.tracking_reduction == "sum":
                    tracking_score = float(self.ep_tracking_sum[idx])
                else:
                    tracking_score = float(self.ep_tracking_sum[idx] / max(1, self.ep_tracking_count[idx]))
                self.finished_tracking.append(tracking_score)

            self.ep_returns[idx] = 0.0
            self.ep_lengths[idx] = 0
            self.ep_tracking_sum[idx] = 0.0
            self.ep_tracking_count[idx] = 0

        return obs, reward, terminated, truncated, info

    def get_mean_return(self):
        if len(self.finished_returns) == 0:
            return None
        return float(np.mean(self.finished_returns))

    def get_mean_length(self):
        if len(self.finished_lengths) == 0:
            return None
        return float(np.mean(self.finished_lengths))

    def get_mean_tracking(self):
        if len(self.finished_tracking) == 0:
            return None
        return float(np.mean(self.finished_tracking))


class CheckpointManager:
    def __init__(
        self,
        runner,
        stats_env: EpisodeStatsWrapper,
        ckpt_dir: str | Path,
        save_last_every_iters: int = 25,
        poll_s: float = 5.0,
    ):
        self.runner = runner
        self.stats_env = stats_env
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.save_last_every_iters = max(1, int(save_last_every_iters))
        self.poll_s = float(poll_s)

        self.best_reward_score = -float("inf")
        self.best_tracking_score = -float("inf")
        self.last_saved_iter = -1

        self._stop_event = threading.Event()
        self._thread = None

    def _save(self, path: Path, kind: str, reward_score: float | None, tracking_score: float | None):
        infos = {
            "kind": kind,
            "global_step": int(self.stats_env.global_step),
            "mean_return": None if reward_score is None else float(reward_score),
            "mean_tracking": None if tracking_score is None else float(tracking_score),
            "mean_ep_len": self.stats_env.get_mean_length(),
            "finished_returns_window": list(self.stats_env.finished_returns),
            "finished_lengths_window": list(self.stats_env.finished_lengths),
            "finished_tracking_window": list(self.stats_env.finished_tracking),
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        self.runner.save(str(tmp), infos=infos)
        os.replace(tmp, path)

    def _maybe_save_last(self):
        current_iter = int(getattr(self.runner, "current_learning_iteration", 0))
        if current_iter <= 0:
            return

        if current_iter - self.last_saved_iter >= self.save_last_every_iters:
            last_path = self.ckpt_dir / "last.pt"
            reward_score = self.stats_env.get_mean_return()
            tracking_score = self.stats_env.get_mean_tracking()
            self._save(last_path, kind="last", reward_score=reward_score, tracking_score=tracking_score)
            self.last_saved_iter = current_iter
            print(
                "[CKPT] last.pt guardado | "
                f"iter={current_iter} | step={self.stats_env.global_step:,} | "
                f"reward={reward_score} | tracking={tracking_score}",
                flush=True,
            )

    def _maybe_save_best_reward(self):
        score = self.stats_env.get_mean_return()
        if score is None:
            return

        if score > self.best_reward_score:
            self.best_reward_score = score
            best_path = self.ckpt_dir / "best_reward.pt"
            tracking_score = self.stats_env.get_mean_tracking()
            self._save(best_path, kind="best_reward", reward_score=score, tracking_score=tracking_score)
            print(
                "[CKPT] best_reward.pt actualizado | "
                f"iter={self.runner.current_learning_iteration} | step={self.stats_env.global_step:,} | reward={score:.6f}",
                flush=True,
            )

    def _maybe_save_best_tracking(self):
        score = self.stats_env.get_mean_tracking()
        if score is None:
            return

        if score > self.best_tracking_score:
            self.best_tracking_score = score
            best_path = self.ckpt_dir / "best_tracking.pt"
            reward_score = self.stats_env.get_mean_return()
            self._save(best_path, kind="best_tracking", reward_score=reward_score, tracking_score=score)
            print(
                "[CKPT] best_tracking.pt actualizado | "
                f"iter={self.runner.current_learning_iteration} | step={self.stats_env.global_step:,} | tracking={score:.6f}",
                flush=True,
            )

    def _worker(self):
        while not self._stop_event.is_set():
            try:
                self._maybe_save_last()
                self._maybe_save_best_reward()
                self._maybe_save_best_tracking()
            except Exception as e:
                print(f"[WARN] Error en CheckpointManager: {e}", flush=True)
            self._stop_event.wait(self.poll_s)

    def start(self):
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)

    def save_final(self):
        final_path = self.ckpt_dir / "final.pt"
        reward_score = self.stats_env.get_mean_return()
        tracking_score = self.stats_env.get_mean_tracking()
        self._save(final_path, kind="final", reward_score=reward_score, tracking_score=tracking_score)
        print(
            "[CKPT] final.pt guardado | "
            f"iter={self.runner.current_learning_iteration} | step={self.stats_env.global_step:,} | "
            f"reward={reward_score} | tracking={tracking_score}",
            flush=True,
        )


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main():
    device = args_cli.device if getattr(args_cli, "device", None) else "cuda:0"
    tracking_candidates = parse_candidate_csv(args_cli.tracking_candidates)

    print("=" * 100, flush=True)
    print("[INFO] Inicio entrenamiento RSL-RL tracking", flush=True)
    print(f"[INFO] installed rsl-rl-lib : {installed_version}", flush=True)
    print(f"[INFO] device               : {device}", flush=True)
    print(f"[INFO] num_envs             : {args_cli.num_envs}", flush=True)
    print(f"[INFO] max_iterations       : {args_cli.max_iterations}", flush=True)
    print(f"[INFO] rollouts             : {ROLLOUTS}", flush=True)
    print(f"[INFO] tracking_key         : {args_cli.tracking_key}", flush=True)
    print(f"[INFO] tracking_candidates  : {tracking_candidates}", flush=True)
    print(f"[INFO] tracking_reduction   : {args_cli.tracking_reduction}", flush=True)
    print("=" * 100, flush=True)

    env_cfg = HexapodLowLevel6PhaseEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = device
    env_cfg.seed = args_cli.seed
    env_cfg.debug_env_count = max(0, int(args_cli.debug_env_count))
    if args_cli.render_interval is not None:
        env_cfg.sim.render_interval = max(1, int(args_cli.render_interval))

    print("[DEBUG] Creating HexapodLowLevel6PhaseEnv...", flush=True)
    env = HexapodLowLevel6PhaseEnv(cfg=env_cfg)
    print("[DEBUG] Raw env created", flush=True)

    stats_env = EpisodeStatsWrapper(
        env,
        num_envs=args_cli.num_envs,
        rolling_window=100,
        tracking_key=args_cli.tracking_key,
        tracking_candidates=tracking_candidates,
        tracking_reduction=args_cli.tracking_reduction,
    )
    print("[DEBUG] EpisodeStatsWrapper OK", flush=True)

    agent_cfg = build_rsl_rl_cfg(device=device)

    print("[DEBUG] Applying handle_deprecated_rsl_rl_cfg...", flush=True)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    print("[DEBUG] Config compatibility OK", flush=True)

    agent_cfg_dict = agent_cfg.to_dict()

    log_root_path = Path(args_cli.log_dir).expanduser().resolve() / agent_cfg.experiment_name
    log_root_path.mkdir(parents=True, exist_ok=True)

    run_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        run_stamp += f"_{agent_cfg.run_name}"

    log_dir_path = log_root_path / run_stamp
    log_dir_path.mkdir(parents=True, exist_ok=True)
    ckpt_dir = log_dir_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_dir = str(log_dir_path)

    print(f"[INFO] Logging experiment in directory: {log_dir}", flush=True)

    config_payload = {
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "train_script": os.path.abspath(__file__),
            "rsl_rl_version": installed_version,
            "isaaclab_device_arg": device,
        },
        "paths": {
            "log_root_path": str(log_root_path),
            "log_dir": str(log_dir_path),
            "checkpoint_dir": str(ckpt_dir),
            "default_replay_checkpoint": str(ckpt_dir / "best_reward.pt"),
        },
        "env": {
            "env_module": HexapodLowLevel6PhaseEnv.__module__,
            "env_class": HexapodLowLevel6PhaseEnv.__name__,
            "env_cfg_module": HexapodLowLevel6PhaseEnvCfg.__module__,
            "env_cfg_class": HexapodLowLevel6PhaseEnvCfg.__name__,
            "env_cfg_snapshot": build_env_cfg_snapshot(env_cfg),
            "runtime_overrides": {
                "num_envs": args_cli.num_envs,
                "seed": args_cli.seed,
                "device": device,
            },
        },
        "runner": {
            "agent_cfg": agent_cfg_dict,
        },
        "tracking": {
            "tracking_key": args_cli.tracking_key,
            "tracking_candidates": tracking_candidates,
            "tracking_reduction": args_cli.tracking_reduction,
        },
        "checkpointing": {
            "save_last_every_iters": args_cli.save_last_every_iters,
            "checkpoint_poll_s": args_cli.checkpoint_poll_s,
            "best_reward_filename": "best_reward.pt",
            "best_tracking_filename": "best_tracking.pt",
            "last_filename": "last.pt",
            "final_filename": "final.pt",
        },
        "cli": vars(args_cli),
    }

    write_yaml(log_dir_path / "config.yaml", config_payload)
    write_yaml(ckpt_dir / "config.yaml", config_payload)
    print(f"[INFO] config.yaml guardado en: {log_dir_path / 'config.yaml'}", flush=True)

    print("[DEBUG] Wrapping env with RslRlVecEnvWrapper...", flush=True)
    env = RslRlVecEnvWrapper(stats_env, clip_actions=agent_cfg.clip_actions)
    print("[DEBUG] RslRlVecEnvWrapper OK", flush=True)

    print(f"[INFO] obs_space: {env.observation_space}", flush=True)
    print(f"[INFO] act_space: {env.action_space}", flush=True)

    print("[DEBUG] Creating OnPolicyRunner...", flush=True)
    runner = OnPolicyRunner(env, agent_cfg_dict, log_dir=log_dir, device=agent_cfg.device)
    print("[DEBUG] OnPolicyRunner OK", flush=True)

    ckpt_mgr = CheckpointManager(
        runner=runner,
        stats_env=stats_env,
        ckpt_dir=ckpt_dir,
        save_last_every_iters=args_cli.save_last_every_iters,
        poll_s=args_cli.checkpoint_poll_s,
    )
    print(f"[DEBUG] CheckpointManager OK -> {ckpt_dir}", flush=True)

    start = time.time()

    ckpt_mgr.start()
    print("[DEBUG] Starting learn()...", flush=True)

    try:
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    finally:
        ckpt_mgr.stop()
        ckpt_mgr.save_final()

    print(f"[INFO] Training time: {time.time() - start:.2f} s", flush=True)

    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
