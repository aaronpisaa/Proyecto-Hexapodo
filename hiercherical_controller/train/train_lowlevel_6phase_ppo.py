#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import threading
import time
from collections import deque
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Entrena low-level PPO 6 fases v3")
parser.add_argument("--num_envs", type=int, default=24)
parser.add_argument("--max_iterations", type=int, default=1200)
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument(
    "--log_dir",
    type=str,
    default="/workspace/isaaclab/source/fusion_hexapod/logs/" ,
)
parser.add_argument("--print_every", type=int, default=200, help="Cada cuántos env-steps imprimir resumen")
parser.add_argument("--rolling_window", type=int, default=100, help="Ventana rolling para episodios")
parser.add_argument("--seed", type=int, default=42)

# saver custom
parser.add_argument("--save_best_every", type=int, default=50000,
                    help="Guardar solo el mejor checkpoint de cada intervalo de env-steps")
parser.add_argument("--save_poll_s", type=float, default=60.0,
                    help="Cada cuántos segundos revisar si hay nuevo mejor checkpoint")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(THIS_DIR)
PROJECT_ROOT = os.path.dirname(PKG_ROOT)
SOURCE_ROOT = os.path.dirname(PROJECT_ROOT)

for p in [PROJECT_ROOT, SOURCE_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

import gymnasium as gym
import numpy as np
import torch

from skrl.envs.wrappers.torch import wrap_env
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.memories.torch import RandomMemory
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed

from hiercherical_controller.envs.hexapod_lowlevel_6phase_env_cfg import HexapodLowLevel6PhaseEnvCfg
from hiercherical_controller.envs.hexapod_lowlevel_6phase_env import HexapodLowLevel6PhaseEnv
from hiercherical_controller.models.lowlevel import Policy, Value


ROLLOUTS = 256 


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


class TerminalStatsWrapper(gym.Wrapper):
    def __init__(
        self,
        env,
        num_envs: int,
        print_every: int = 200,
        rolling_window: int = 100,
        rollout_length: int = 24,
    ):
        super().__init__(env)
        self.num_envs = num_envs
        self.print_every = max(1, int(print_every))
        self.rolling_window = max(1, int(rolling_window))
        self.rollout_length = max(1, int(rollout_length))

        self.global_step = 0
        self.start_time = time.time()

        self.ep_returns = np.zeros(self.num_envs, dtype=np.float64)
        self.ep_lengths = np.zeros(self.num_envs, dtype=np.int64)

        self.finished_returns = deque(maxlen=self.rolling_window)
        self.finished_lengths = deque(maxlen=self.rolling_window)

        self.last_obs = None

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)
        if isinstance(out, tuple) and len(out) == 2:
            obs, info = out
            self.last_obs = obs
            return obs, info
        self.last_obs = out
        return out

    def step(self, action):
        out = self.env.step(action)

        if len(out) != 5:
            raise RuntimeError("Se esperaba step() con 5 elementos: obs, reward, terminated, truncated, info")

        obs, reward, terminated, truncated, info = out

        reward_np = to_numpy(reward).reshape(-1)
        terminated_np = to_numpy(terminated).reshape(-1).astype(bool)
        truncated_np = to_numpy(truncated).reshape(-1).astype(bool)
        done_np = np.logical_or(terminated_np, truncated_np)

        self.ep_returns += reward_np
        self.ep_lengths += 1

        done_ids = np.where(done_np)[0]
        for idx in done_ids:
            self.finished_returns.append(float(self.ep_returns[idx]))
            self.finished_lengths.append(int(self.ep_lengths[idx]))
            self.ep_returns[idx] = 0.0
            self.ep_lengths[idx] = 0

        self.global_step += self.num_envs

        if (self.global_step // self.num_envs) % self.print_every == 0:
            self._print_stats(reward_np, done_ids)

        self.last_obs = obs
        return obs, reward, terminated, truncated, info

    def _print_stats(self, reward_np, done_ids):
        elapsed = time.time() - self.start_time
        sps = self.global_step / max(elapsed, 1e-6)
        approx_iter = self.global_step / float(self.num_envs * self.rollout_length)

        mean_reward_step = float(np.mean(reward_np))
        mean_reward_step_std = float(np.std(reward_np))

        if len(self.finished_returns) > 0:
            mean_ep_return = float(np.mean(self.finished_returns))
            std_ep_return = float(np.std(self.finished_returns))
            mean_ep_len = float(np.mean(self.finished_lengths))
        else:
            mean_ep_return = float("nan")
            std_ep_return = float("nan")
            mean_ep_len = float("nan")

        active_mean_return = float(np.mean(self.ep_returns))
        active_mean_len = float(np.mean(self.ep_lengths))

        print(
            (
                f"[TRAIN] "
                f"global_step={self.global_step:,} | "
                f"iter_aprox={approx_iter:.1f} | "
                f"step_reward={mean_reward_step:+.4f}±{mean_reward_step_std:.4f} | "
                f"ep_return(win)={mean_ep_return:+.3f}±{std_ep_return:.3f} | "
                f"ep_len(win)={mean_ep_len:.1f} | "
                f"active_ret={active_mean_return:+.3f} | "
                f"active_len={active_mean_len:.1f} | "
                f"dones_now={len(done_ids)} | "
                f"SPS={sps:,.0f} | "
                f"elapsed={elapsed/60:.1f} min"
            ),
            flush=True,
        )


class IntervalBestCheckpointSaver:
    """
    Guarda SOLO el mejor checkpoint dentro de cada intervalo fijo de env-steps.

    Score:
        media rolling de episodios terminados (finished_returns)
    """

    def __init__(
        self,
        stats_env: TerminalStatsWrapper,
        models: dict,
        agent,
        out_dir: str,
        interval_steps: int = 50000,
        poll_s: float = 2.0,
    ):
        self.stats_env = stats_env
        self.models = models
        self.agent = agent
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.interval_steps = int(interval_steps)
        self.poll_s = float(poll_s)

        self._stop_event = threading.Event()
        self._thread = None

        self._current_interval_idx = 0
        self._best_score = -float("inf")
        self._best_path_tmp: Path | None = None

    def _get_score(self) -> float | None:
        if len(self.stats_env.finished_returns) == 0:
            return None
        return float(np.mean(self.stats_env.finished_returns))

    def _interval_bounds(self, step: int) -> tuple[int, int, int]:
        idx = step // self.interval_steps
        lo = idx * self.interval_steps
        hi = (idx + 1) * self.interval_steps
        return idx, lo, hi

    def _save_snapshot(self, path: Path, step: int, score: float):
        payload = {
            "policy": self.models["policy"].state_dict(),
            "value": self.models["value"].state_dict(),
            "optimizer": self.agent.optimizer.state_dict() if hasattr(self.agent, "optimizer") else None,
            "global_step": int(step),
            "score": float(score),
        }
        torch.save(payload, path)

    def _finalize_previous_interval(self, interval_idx: int):
        if self._best_path_tmp is None or not self._best_path_tmp.exists():
            return

        ckpt = torch.load(self._best_path_tmp, map_location="cpu")
        best_step = int(ckpt.get("global_step", 0))
        best_score = float(ckpt.get("score", float("nan")))

        lo = interval_idx * self.interval_steps
        hi = (interval_idx + 1) * self.interval_steps

        score_str = f"{best_score:.3f}" if math.isfinite(best_score) else "nan"
        score_str = score_str.replace("-", "m").replace(".", "p")

        final_path = self.out_dir / (
            f"best_interval_{lo:08d}_{hi:08d}"
            f"_step_{best_step:08d}"
            f"_score_{score_str}.pt"
        )

        if final_path.exists():
            final_path.unlink()

        shutil.move(str(self._best_path_tmp), str(final_path))
        print(
            f"[CKPT] Guardado mejor intervalo [{lo}, {hi}) "
            f"| step={best_step:,} | score={best_score:.3f} -> {final_path}",
            flush=True,
        )

    def _worker(self):
        self._current_interval_idx = 0
        self._best_score = -float("inf")
        self._best_path_tmp = self.out_dir / "_best_current_interval.tmp.pt"

        while not self._stop_event.is_set():
            step = int(self.stats_env.global_step)
            score = self._get_score()

            interval_idx, lo, hi = self._interval_bounds(step)

            if interval_idx != self._current_interval_idx:
                self._finalize_previous_interval(self._current_interval_idx)
                self._current_interval_idx = interval_idx
                self._best_score = -float("inf")
                self._best_path_tmp = self.out_dir / "_best_current_interval.tmp.pt"

            if score is not None and score > self._best_score:
                self._best_score = score
                self._save_snapshot(self._best_path_tmp, step, score)
                print(
                    f"[CKPT] Nuevo mejor en intervalo [{lo}, {hi}) | "
                    f"step={step:,} | score={score:.3f}",
                    flush=True,
                )

            self._stop_event.wait(self.poll_s)

        self._finalize_previous_interval(self._current_interval_idx)

    def start(self):
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)


def make_env(num_envs: int, device: str):
    env_cfg = HexapodLowLevel6PhaseEnvCfg()
    env_cfg.scene.num_envs = num_envs
    env_cfg.sim.device = device

    env = HexapodLowLevel6PhaseEnv(cfg=env_cfg)

    env = TerminalStatsWrapper(
        env,
        num_envs=num_envs,
        print_every=args_cli.print_every,
        rolling_window=args_cli.rolling_window,
        rollout_length=ROLLOUTS,
    )
    return env


def build_ppo_config(log_dir: str) -> dict:
    cfg = PPO_DEFAULT_CONFIG.copy()

    cfg["rollouts"] = ROLLOUTS
    cfg["learning_epochs"] = 4
    cfg["mini_batches"] = 8

    cfg["discount_factor"] = 0.99
    cfg["lambda"] = 0.95

    cfg["learning_rate"] = 3e-4
    cfg["learning_rate_scheduler"] = KLAdaptiveRL
    cfg["learning_rate_scheduler_kwargs"] = {"kl_threshold": 0.016}

    cfg["grad_norm_clip"] = 1.0
    cfg["ratio_clip"] = 0.2
    cfg["value_clip"] = 0.2
    cfg["clip_predicted_values"] = True

    cfg["value_loss_scale"] = 1.0
    cfg["entropy_loss_scale"] = 0.001
    cfg["kl_threshold"] = 0.0

    cfg["state_preprocessor"] = None
    cfg["value_preprocessor"] = None

    cfg["experiment"]["directory"] = log_dir
    cfg["experiment"]["experiment_name"] = "hexapod_lowlevel_6phase_ppo_v3"
    cfg["experiment"]["write_interval"] = 100
    cfg["experiment"]["checkpoint_interval"] = 0
    cfg["experiment"]["store_separately"] = False

    return cfg

def main():
    set_seed(args_cli.seed)

    device = args_cli.device if getattr(args_cli, "device", None) else "cuda:0"
    os.makedirs(args_cli.log_dir, exist_ok=True)

    total_timesteps = args_cli.max_iterations * ROLLOUTS * args_cli.num_envs

    print("=" * 100, flush=True)
    print("[INFO] Iniciando entrenamiento PPO low-level 6 fases v3", flush=True)
    print(f"[INFO] headless          : {getattr(args_cli, 'headless', False)}", flush=True)
    print(f"[INFO] device            : {device}", flush=True)
    print(f"[INFO] num_envs          : {args_cli.num_envs}", flush=True)
    print(f"[INFO] max_iterations    : {args_cli.max_iterations}", flush=True)
    print(f"[INFO] rollouts          : {ROLLOUTS}", flush=True)
    print(f"[INFO] total_timesteps   : {total_timesteps:,}", flush=True)
    print(f"[INFO] checkpoint        : {args_cli.checkpoint}", flush=True)
    print(f"[INFO] log_dir           : {args_cli.log_dir}", flush=True)
    print(f"[INFO] print_every       : {args_cli.print_every} env-steps", flush=True)
    print(f"[INFO] rolling_window    : {args_cli.rolling_window} episodios", flush=True)
    print(f"[INFO] save_best_every   : {args_cli.save_best_every}", flush=True)
    print("=" * 100, flush=True)

    # env real con stats
    stats_env = make_env(args_cli.num_envs, device)

    # wrapper skrl
    env = wrap_env(stats_env)

    print(f"[INFO] obs_space: {env.observation_space}", flush=True)
    print(f"[INFO] act_space: {env.action_space}", flush=True)

    memory = RandomMemory(
        memory_size=ROLLOUTS,
        num_envs=env.num_envs,
        device=device,
    )

    models = {
        "policy": Policy(env.observation_space, env.action_space, device),
        "value": Value(env.observation_space, env.action_space, device),
    }

    agent = PPO(
        models=models,
        memory=memory,
        cfg=build_ppo_config(args_cli.log_dir),
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=device,
    )

    # carga compatible con checkpoint custom
    if args_cli.checkpoint:
        print(f"[INFO] Cargando checkpoint: {args_cli.checkpoint}", flush=True)
        ckpt = torch.load(args_cli.checkpoint, map_location=device)

        if isinstance(ckpt, dict) and "policy" in ckpt:
            models["policy"].load_state_dict(ckpt["policy"])
            if "value" in ckpt:
                models["value"].load_state_dict(ckpt["value"])
            if "optimizer" in ckpt and ckpt["optimizer"] is not None:
                try:
                    agent.optimizer.load_state_dict(ckpt["optimizer"])
                except Exception as e:
                    print(f"[WARN] No se pudo restaurar optimizer: {e}", flush=True)
            print(
                f"[INFO] Checkpoint custom cargado. "
                f"step={ckpt.get('global_step', 'NA')} score={ckpt.get('score', 'NA')}",
                flush=True,
            )
        else:
            # fallback si alguna vez cargas uno guardado por skrl
            print("[WARN] Checkpoint no parece custom; intentando agent.load(...)", flush=True)
            agent.load(args_cli.checkpoint)

    ckpt_dir = os.path.join(
        args_cli.log_dir,
        "hexapod_lowlevel_6phase_ppo_v3",
        "best_interval_checkpoints",
    )
    saver = IntervalBestCheckpointSaver(
        stats_env=stats_env,
        models=models,
        agent=agent,
        out_dir=ckpt_dir,
        interval_steps=args_cli.save_best_every,
        poll_s=args_cli.save_poll_s,
    )

    trainer = SequentialTrainer(
        cfg={
            "timesteps": total_timesteps,
            "headless": getattr(args_cli, "headless", True),
        },
        env=env,
        agents=agent,
    )

    train_start = time.time()
    saver.start()
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n[WARN] Entrenamiento interrumpido por usuario", flush=True)
    finally:
        saver.stop()
        elapsed = time.time() - train_start
        print(f"[INFO] Tiempo total entrenamiento: {elapsed/60:.2f} min", flush=True)
        env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()