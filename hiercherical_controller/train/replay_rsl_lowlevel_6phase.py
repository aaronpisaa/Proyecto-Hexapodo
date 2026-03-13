#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import importlib
import importlib.metadata as metadata
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from packaging import version

from isaaclab.app import AppLauncher

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Replay RSL-RL para hexapod low-level 6 fases leyendo config.yaml del train"
)

parser.add_argument(
    "--checkpoint",
    type=str,
    required=True,
    help="Ruta al checkpoint .pt (best_reward.pt / best_tracking.pt / last.pt / final.pt)",
)
parser.add_argument(
    "--config",
    type=str,
    default=None,
    help="Ruta al config.yaml. Si no se pasa, se busca automáticamente junto al checkpoint.",
)
parser.add_argument("--num_envs", type=int, default=None, help="Override opcional de num_envs.")
parser.add_argument("--steps", type=int, default=5000)
parser.add_argument("--seed", type=int, default=None, help="Override opcional de seed.")
parser.add_argument("--print_every", type=int, default=50)
parser.add_argument(
    "--csv_path",
    type=str,
    default=None,
    help="Ruta CSV de salida. Si no se pasa, se guarda junto al checkpoint.",
)
parser.add_argument(
    "--manual_reset_on_done",
    action="store_true",
    help="Hace reset manual cuando done=1. Recomendado solo con --num_envs 1",
)

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

print("[BOOT] Args parseados", flush=True)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

print("[BOOT] Simulation app creada", flush=True)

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

print(f"[BOOT] rsl-rl-lib={installed_version}", flush=True)

# -----------------------------------------------------------------------------
# IMPORTS
# -----------------------------------------------------------------------------
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------
def tensor_to_list(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().flatten().tolist()
    if isinstance(x, (list, tuple)):
        return [float(v) for v in x]
    return [float(x)]


def scalar_env0(x, default=0.0):
    if x is None:
        return default

    if isinstance(x, torch.Tensor):
        if x.numel() == 0:
            return default
        x = x.detach().cpu()
        return float(x.reshape(-1)[0].item())

    if isinstance(x, (list, tuple)):
        if len(x) == 0:
            return default
        try:
            return float(x[0])
        except Exception:
            return default

    try:
        return float(x)
    except Exception:
        return default


def int_env0(x, default=0):
    return int(round(scalar_env0(x, default=default)))


def get_reset_obs(env):
    reset_out = env.reset()
    if isinstance(reset_out, tuple):
        return reset_out[0]
    return reset_out


def get_initial_obs(env):
    obs_out = env.get_observations()
    if isinstance(obs_out, tuple):
        return obs_out[0]
    return obs_out


def parse_step_output(step_out):
    if len(step_out) == 4:
        obs, reward, done, info = step_out
        if isinstance(done, torch.Tensor):
            terminated = done
            truncated = torch.zeros_like(done)
        else:
            terminated = done
            truncated = 0
        return obs, reward, terminated, truncated, info

    if len(step_out) == 5:
        obs, reward, terminated, truncated, info = step_out
        return obs, reward, terminated, truncated, info

    raise RuntimeError(f"Salida inesperada de env.step(): len={len(step_out)}")


def get_debug_row_safe(raw_env, env_id: int = 0) -> dict:
    try:
        row = raw_env.get_debug_row(env_id)
        if isinstance(row, dict):
            return row
    except Exception:
        pass
    return {}


def recursive_find(mapping: Any, key: str):
    if isinstance(mapping, dict):
        if key in mapping:
            return mapping[key]
        for v in mapping.values():
            out = recursive_find(v, key)
            if out is not None:
                return out
    return None


def parse_candidate_csv(text: str | None) -> list[str]:
    if not text:
        return []
    return [x.strip() for x in text.split(",") if x.strip()]


def import_attr(module_name: str, attr_name: str):
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def deep_update_cfg(cfg_obj: Any, data: Any):
    if not isinstance(data, dict):
        return cfg_obj

    for key, value in data.items():
        if not hasattr(cfg_obj, key):
            continue

        current = getattr(cfg_obj, key)

        if isinstance(value, dict) and current is not None and hasattr(current, "__dict__"):
            deep_update_cfg(current, value)
        else:
            setattr(cfg_obj, key, value)

    return cfg_obj


def auto_find_config(checkpoint_path: Path) -> Path:
    candidates = [
        checkpoint_path.parent / "config.yaml",
        checkpoint_path.parent.parent / "config.yaml",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "No encontré config.yaml automáticamente. "
        f"Busqué en: {[str(c) for c in candidates]}"
    )


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise RuntimeError(f"config.yaml inválido: {path}")
    return data


def find_tracking_value_env0(info: Any, debug_row: dict, tracking_key: str | None, tracking_candidates: list[str]):
    if tracking_key:
        keys = [k.strip() for k in tracking_key.split("+") if k.strip()]
        value = 0.0
        found = False
        for key in keys:
            v = recursive_find(info, key)
            if v is None:
                v = recursive_find(debug_row, key)
            if v is None:
                continue
            try:
                value += scalar_env0(v, default=0.0)
                found = True
            except Exception:
                pass
        return value if found else None

    for key in tracking_candidates:
        v = recursive_find(info, key)
        if v is None:
            v = recursive_find(debug_row, key)
        if v is None:
            continue
        try:
            return scalar_env0(v, default=0.0)
        except Exception:
            pass

    return None


class CsvLogger:
    def __init__(self, csv_path: str | Path, fieldnames: list[str]):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=fieldnames)
        self.writer.writeheader()
        self.file.flush()

    def write_row(self, row: dict):
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        try:
            self.file.close()
        except Exception:
            pass


def print_header():
    print("=" * 196, flush=True)
    print(
        f"{'step':>7} | {'ep':>4} | {'reward':>10} | {'track':>10} | {'done':>4} | "
        f"{'vx_cmd':>8} | {'vx_meas':>8} | {'wz_cmd':>8} | {'wz_meas':>8} | "
        f"{'gait':>4} | {'mix':>7} | {'freq':>7} | {'step_h':>7} | {'step_l':>7} | {'clear':>7} | actions",
        flush=True,
    )
    print("=" * 196, flush=True)


def print_row(i, episode_idx, reward0, tracking0, d, action_list):
    action_str = ", ".join(f"{a:+.3f}" for a in action_list)
    tracking_str = "None" if tracking0 is None else f"{tracking0:+10.4f}"
    print(
        f"{i:7d} | {episode_idx:4d} | {reward0:+10.4f} | {tracking_str:>10} | {int(d.get('done', 0)):4d} | "
        f"{float(d.get('vx_cmd', 0.0)):8.3f} | {float(d.get('vx_meas', 0.0)):8.3f} | "
        f"{float(d.get('wz_cmd', 0.0)):8.3f} | {float(d.get('wz_meas', 0.0)):8.3f} | "
        f"{int(d.get('gait_id', 0)):4d} | {float(d.get('gait_mix', 0.0)):7.3f} | "
        f"{float(d.get('freq_hz', 0.0)):7.3f} | {float(d.get('step_h', 0.0)):7.3f} | "
        f"{float(d.get('step_l', 0.0)):7.3f} | {float(d.get('clearance', 0.0)):7.3f} | "
        f"{action_str}",
        flush=True,
    )


def main():
    print("[MAIN] Entró a main()", flush=True)

    checkpoint_path = Path(args_cli.checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"No existe checkpoint: {checkpoint_path}")

    if args_cli.config is None:
        config_path = auto_find_config(checkpoint_path)
    else:
        config_path = Path(args_cli.config).expanduser().resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"No existe config.yaml: {config_path}")

    run_cfg = load_yaml(config_path)

    env_block = run_cfg.get("env", {})
    runner_block = run_cfg.get("runner", {})
    tracking_block = run_cfg.get("tracking", {})

    tracking_key = tracking_block.get("tracking_key")
    tracking_candidates = parse_candidate_csv(",".join(tracking_block.get("tracking_candidates", []))) \
        if isinstance(tracking_block.get("tracking_candidates"), list) else parse_candidate_csv(tracking_block.get("tracking_candidates"))

    default_device = (
        runner_block.get("agent_cfg", {}).get("device")
        or env_block.get("runtime_overrides", {}).get("device")
        or "cuda:0"
    )
    device = args_cli.device if getattr(args_cli, "device", None) else default_device

    if args_cli.csv_path is None:
        csv_path = checkpoint_path.parent / f"replay_{checkpoint_path.stem}.csv"
    else:
        csv_path = Path(args_cli.csv_path).expanduser().resolve()

    print("=" * 100, flush=True)
    print("[INFO] Replay RSL-RL hexapod", flush=True)
    print(f"[INFO] checkpoint : {checkpoint_path}", flush=True)
    print(f"[INFO] config     : {config_path}", flush=True)
    print(f"[INFO] csv_path   : {csv_path}", flush=True)
    print(f"[INFO] device     : {device}", flush=True)
    print(f"[INFO] num_envs   : {args_cli.num_envs}", flush=True)
    print(f"[INFO] steps      : {args_cli.steps}", flush=True)
    print(f"[INFO] seed       : {args_cli.seed}", flush=True)
    print(f"[INFO] tracking   : key={tracking_key} | candidates={tracking_candidates}", flush=True)
    print("=" * 100, flush=True)

    # -------------------------------------------------------------------------
    # ENV desde YAML
    # -------------------------------------------------------------------------
    env_cls = import_attr(env_block["env_module"], env_block["env_class"])
    env_cfg_cls = import_attr(env_block["env_cfg_module"], env_block["env_cfg_class"])

    env_cfg = env_cfg_cls()

    env_cfg_snapshot = env_block.get("env_cfg_snapshot")
    if isinstance(env_cfg_snapshot, dict):
        deep_update_cfg(env_cfg, env_cfg_snapshot)

    runtime_overrides = env_block.get("runtime_overrides", {})
    final_num_envs = args_cli.num_envs if args_cli.num_envs is not None else runtime_overrides.get("num_envs", 1)
    final_seed = args_cli.seed if args_cli.seed is not None else runtime_overrides.get("seed", 42)

    if hasattr(env_cfg, "scene") and hasattr(env_cfg.scene, "num_envs"):
        env_cfg.scene.num_envs = int(final_num_envs)
    if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "device"):
        env_cfg.sim.device = device
    if hasattr(env_cfg, "seed"):
        env_cfg.seed = int(final_seed)

    print("[DEBUG] Creating raw env...", flush=True)
    raw_env = env_cls(cfg=env_cfg)
    print("[DEBUG] Raw env OK", flush=True)

    # -------------------------------------------------------------------------
    # AGENT CFG desde YAML
    # -------------------------------------------------------------------------
    agent_cfg_dict = runner_block.get("agent_cfg")
    if not isinstance(agent_cfg_dict, dict):
        raise RuntimeError("config.yaml no contiene runner.agent_cfg válido")

    agent_cfg_dict = dict(agent_cfg_dict)
    agent_cfg_dict["device"] = device
    agent_cfg_dict["seed"] = int(final_seed)

    if "obs_groups" not in agent_cfg_dict:
        agent_cfg_dict["obs_groups"] = {
            "actor": ["policy"],
            "critic": ["policy"],
        }

    print("[DEBUG] Wrapping env with RslRlVecEnvWrapper...", flush=True)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg_dict.get("clip_actions"))
    print("[DEBUG] RslRlVecEnvWrapper OK", flush=True)

    print(f"[INFO] obs_space: {env.observation_space}", flush=True)
    print(f"[INFO] act_space: {env.action_space}", flush=True)

    # -------------------------------------------------------------------------
    # RUNNER
    # -------------------------------------------------------------------------
    print("[DEBUG] Creating OnPolicyRunner...", flush=True)
    runner = OnPolicyRunner(env, agent_cfg_dict, log_dir=None, device=device)
    print("[DEBUG] OnPolicyRunner OK", flush=True)

    print(f"[DEBUG] Loading checkpoint: {checkpoint_path}", flush=True)
    runner.load(str(checkpoint_path))
    print("[DEBUG] Checkpoint loaded OK", flush=True)

    policy = runner.get_inference_policy(device=env.unwrapped.device)
    print("[DEBUG] Inference policy OK", flush=True)

    # -------------------------------------------------------------------------
    # LOGGER
    # -------------------------------------------------------------------------
    action_dim = int(env.action_space.shape[-1])
    fieldnames = [
        "step",
        "episode",
        "reward",
        "tracking_metric",
        "done",
        "terminated",
        "truncated",
        "episode_return_running",
        "episode_tracking_running",
        "episode_tracking_steps",
        "episode_len_running",
        "gait_id",
        "gait_mix",
        "vx_cmd",
        "vx_meas",
        "wz_cmd",
        "wz_meas",
        "step_h",
        "step_l",
        "clearance",
        "freq_hz",
    ] + [f"action_{j}" for j in range(action_dim)]

    csv_logger = CsvLogger(csv_path=csv_path, fieldnames=fieldnames)
    print(f"[DEBUG] CSV logger OK -> {csv_path}", flush=True)

    # -------------------------------------------------------------------------
    # RESET + LOOP
    # -------------------------------------------------------------------------
    print("[DEBUG] Getting initial observations...", flush=True)
    obs = get_initial_obs(env)
    print("[DEBUG] Initial observations OK", flush=True)

    episode_idx = 0
    episode_return = 0.0
    episode_tracking_sum = 0.0
    episode_tracking_steps = 0
    episode_len = 0

    print_header()
    print("[DEBUG] Entering replay loop...", flush=True)

    try:
        for i in range(args_cli.steps):
            if not simulation_app.is_running():
                print("[INFO] simulation_app dejó de correr", flush=True)
                break

            with torch.inference_mode():
                action = policy(obs)
                step_out = env.step(action)

            obs, reward, terminated, truncated, info = parse_step_output(step_out)

            reward0 = scalar_env0(reward, default=0.0)
            term0 = int_env0(terminated, default=0)
            trunc0 = int_env0(truncated, default=0)
            done0 = int(term0 or trunc0)

            episode_return += reward0
            episode_len += 1

            debug_row = get_debug_row_safe(raw_env, env_id=0)
            tracking0 = find_tracking_value_env0(
                info=info,
                debug_row=debug_row,
                tracking_key=tracking_key,
                tracking_candidates=tracking_candidates,
            )
            if tracking0 is not None:
                episode_tracking_sum += float(tracking0)
                episode_tracking_steps += 1

            d = {
                "done": done0,
                "terminated": term0,
                "truncated": trunc0,
                "gait_id": int(debug_row.get("gait_id", 0)),
                "gait_mix": float(debug_row.get("gait_mix", 0.0)),
                "vx_cmd": float(debug_row.get("vx_cmd", 0.0)),
                "vx_meas": float(debug_row.get("vx_meas", 0.0)),
                "wz_cmd": float(debug_row.get("wz_cmd", 0.0)),
                "wz_meas": float(debug_row.get("wz_meas", 0.0)),
                "step_h": float(debug_row.get("step_h", 0.0)),
                "step_l": float(debug_row.get("step_l", 0.0)),
                "clearance": float(debug_row.get("clearance", 0.0)),
                "freq_hz": float(debug_row.get("freq_hz", 0.0)),
            }

            if i == 0:
                print("[DEBUG] raw_env.get_debug_row(0):", debug_row, flush=True)

            action0 = action[0] if isinstance(action, torch.Tensor) and action.ndim > 1 else action
            action_list = tensor_to_list(action0)

            if i % max(1, args_cli.print_every) == 0:
                print_row(i, episode_idx, reward0, tracking0, d, action_list)

            row = {
                "step": i,
                "episode": episode_idx,
                "reward": reward0,
                "tracking_metric": tracking0,
                "done": int(done0),
                "terminated": int(term0),
                "truncated": int(trunc0),
                "episode_return_running": episode_return,
                "episode_tracking_running": episode_tracking_sum,
                "episode_tracking_steps": episode_tracking_steps,
                "episode_len_running": episode_len,
                "gait_id": int(d.get("gait_id", 0)),
                "gait_mix": float(d.get("gait_mix", 0.0)),
                "vx_cmd": float(d.get("vx_cmd", 0.0)),
                "vx_meas": float(d.get("vx_meas", 0.0)),
                "wz_cmd": float(d.get("wz_cmd", 0.0)),
                "wz_meas": float(d.get("wz_meas", 0.0)),
                "step_h": float(d.get("step_h", 0.0)),
                "step_l": float(d.get("step_l", 0.0)),
                "clearance": float(d.get("clearance", 0.0)),
                "freq_hz": float(d.get("freq_hz", 0.0)),
            }

            for j, a in enumerate(action_list):
                row[f"action_{j}"] = float(a)

            csv_logger.write_row(row)

            if done0:
                ep_tracking_mean = None
                if episode_tracking_steps > 0:
                    ep_tracking_mean = episode_tracking_sum / max(1, episode_tracking_steps)

                print("-" * 176, flush=True)
                print(
                    f"[reset] ep={episode_idx} | ep_return={episode_return:+.4f} | "
                    f"ep_tracking_mean={ep_tracking_mean} | ep_len={episode_len}",
                    flush=True,
                )
                print("-" * 176, flush=True)

                episode_idx += 1
                episode_return = 0.0
                episode_tracking_sum = 0.0
                episode_tracking_steps = 0
                episode_len = 0
                print_header()

                if args_cli.manual_reset_on_done:
                    obs = get_reset_obs(env)

        print("[INFO] Replay terminado", flush=True)

    finally:
        csv_logger.close()
        print(f"[INFO] CSV guardado en: {csv_path}", flush=True)
        env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[FATAL] {type(e).__name__}: {e}", flush=True)
        raise
    finally:
        print("[BOOT] Cerrando simulation_app", flush=True)
        simulation_app.close()