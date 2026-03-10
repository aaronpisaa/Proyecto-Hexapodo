# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

# =============================================================================
# Ejemplo:
#
# ./isaaclab.sh -p source/fusion_hexapod/hiercherical_controller/train/replay_lowlevel_6phase.py \
#   --num_envs 1 \
#   --steps 1500 \
#   --checkpoint source/fusion_hexapod/logs/logs_lowlevel_6phase/hexapod_lowlevel_6phase_ppo/checkpoints/agent_10000.pt \
#   --device cuda:0 \
#   --video \
#   --video_folder source/fusion_hexapod/videos/lowlevel_6phase \
#   --video_length 1000 \
#   --csv_path source/fusion_hexapod/videos/lowlevel_6phase/replay_debug.csv
#   --enable_cameras
# =============================================================================

parser = argparse.ArgumentParser(description="Replay low-level 6phase PPO v2")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--seed", type=int, default=42)

parser.add_argument("--video", action="store_true", default=False, help="Grabar video")
parser.add_argument("--video_folder", type=str, default="videos/replay_lowlevel_6phase")
parser.add_argument("--video_name", type=str, default="replay")
parser.add_argument("--video_length", type=int, default=1000)

parser.add_argument("--csv_path", type=str, default=None, help="Ruta CSV para guardar debug por paso")
parser.add_argument("--print_every", type=int, default=1, help="Imprimir cada N pasos")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# =============================================================================
# Paths
# =============================================================================
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(THIS_DIR)          # .../hiercherical_controller
PROJECT_ROOT = os.path.dirname(PKG_ROOT)      # .../fusion_hexapod
SOURCE_ROOT = os.path.dirname(PROJECT_ROOT)   # .../source o carpeta superior

for p in [PROJECT_ROOT, SOURCE_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

# =============================================================================
# Imports
# =============================================================================
import gymnasium as gym
import torch

from skrl.envs.wrappers.torch import wrap_env
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.memories.torch import RandomMemory
from skrl.utils import set_seed

from hiercherical_controller.envs.hexapod_lowlevel_6phase_env_cfg import HexapodLowLevel6PhaseEnvCfg
from hiercherical_controller.envs.hexapod_lowlevel_6phase_env import HexapodLowLevel6PhaseEnv
from hiercherical_controller.models.lowlevel import Policy, Value


ROLLOUTS = 24


# =============================================================================
# Utils
# =============================================================================
def to_scalar(x):
    if isinstance(x, torch.Tensor):
        if x.numel() == 1:
            return float(x.item())
        return float(x.reshape(-1)[0].item())
    return float(x)


def tensor_to_list(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().reshape(-1).tolist()
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def build_eval_ppo_config() -> dict:
    cfg = PPO_DEFAULT_CONFIG.copy()

    cfg["rollouts"] = ROLLOUTS
    cfg["mini_batches"] = 4
    cfg["discount_factor"] = 0.99
    cfg["lambda"] = 0.95

    cfg["learning_rate"] = 1e-4
    cfg["learning_epochs"] = 4
    cfg["entropy_loss_scale"] = 0.0005
    cfg["value_loss_scale"] = 1.0
    cfg["ratio_clip"] = 0.2
    cfg["value_clip"] = 0.2
    cfg["clip_predicted_values"] = True
    cfg["grad_norm_clip"] = 1.0

    cfg["state_preprocessor"] = None
    cfg["value_preprocessor"] = None

    return cfg


def print_header():
    print(
        f"{'step':>5} | {'ep':>3} | {'rew':>8} | "
        f"{'vx_cmd':>6} {'vx':>6} | {'wz_cmd':>7} {'wz':>7} | "
        f"{'sh':>5} {'sl':>5} {'clr':>5} {'gmix':>6} | "
        f"{'freq':>5} | "
        f"{'a0':>6} {'a1':>6} {'a2':>6} {'a3':>6} {'a4':>6} {'a5':>6}"
    )
    print("-" * 140)


def print_row(i: int, ep: int, reward: float, d: dict, action_list: list[float]):
    def g(k, default=0.0):
        return float(d.get(k, default))

    a = list(action_list) + [0.0] * max(0, 6 - len(action_list))

    print(
        f"{i:5d} | {ep:3d} | {reward:8.4f} | "
        f"{g('vx_cmd'):6.2f} {g('vx_meas'):6.2f} | "
        f"{g('wz_cmd'):7.2f} {g('wz_meas'):7.2f} | "
        f"{g('step_h'):5.2f} {g('step_l'):5.2f} {g('clearance'):5.2f} {g('gait_mix'):6.2f} | "
        f"{g('freq_hz'):5.2f} | "
        f"{a[0]:6.2f} {a[1]:6.2f} {a[2]:6.2f} {a[3]:6.2f} {a[4]:6.2f} {a[5]:6.2f}"
    )


class CSVLogger:
    def __init__(self, path: str | None):
        self.path = path
        self.file = None
        self.writer = None

        if self.path is not None:
            out_path = Path(self.path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            self.file = open(out_path, "w", newline="", encoding="utf-8")

    def write_row(self, row: dict):
        if self.file is None:
            return
        if self.writer is None:
            fieldnames = list(row.keys())
            self.writer = csv.DictWriter(self.file, fieldnames=fieldnames)
            self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


# =============================================================================
# Main
# =============================================================================
def main():
    set_seed(args_cli.seed)

    device = args_cli.device if getattr(args_cli, "device", None) else "cuda:0"

    cfg = HexapodLowLevel6PhaseEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = device

    env = HexapodLowLevel6PhaseEnv(
        cfg=cfg,
        render_mode="rgb_array" if args_cli.video else None,
    )

    if args_cli.video:
        video_folder = Path(args_cli.video_folder)
        video_folder.mkdir(parents=True, exist_ok=True)

        print(f"[INFO] env.render_mode  : {getattr(env, 'render_mode', None)}", flush=True)
        print(f"[INFO] env.metadata     : {getattr(env, 'metadata', {})}", flush=True)

        env = gym.wrappers.RecordVideo(
            env,
            video_folder=str(video_folder),
            episode_trigger=lambda episode_id: episode_id == 0,
            video_length=args_cli.video_length,
            name_prefix=args_cli.video_name,
            disable_logger=True,
        )

    env = wrap_env(env)

    print("=" * 90, flush=True)
    print("[INFO] Replay PPO low-level 6 fases (v2)", flush=True)
    print(f"[INFO] checkpoint   : {args_cli.checkpoint}", flush=True)
    print(f"[INFO] device       : {device}", flush=True)
    print(f"[INFO] num_envs     : {args_cli.num_envs}", flush=True)
    print(f"[INFO] steps        : {args_cli.steps}", flush=True)
    print(f"[INFO] video        : {args_cli.video}", flush=True)
    if args_cli.video:
        print(f"[INFO] video_folder : {args_cli.video_folder}", flush=True)
        print(f"[INFO] video_name   : {args_cli.video_name}", flush=True)
        print(f"[INFO] video_length : {args_cli.video_length}", flush=True)
    print(f"[INFO] csv_path     : {args_cli.csv_path}", flush=True)
    print(f"[INFO] obs_space    : {env.observation_space}", flush=True)
    print(f"[INFO] act_space    : {env.action_space}", flush=True)
    print("=" * 90, flush=True)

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
        cfg=build_eval_ppo_config(),
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=device,
    )

    print(f"[INFO] Loading checkpoint: {args_cli.checkpoint}", flush=True)
    agent.load(args_cli.checkpoint)

    policy = agent.models["policy"]
    policy.eval()

    obs, _ = env.reset()

    csv_logger = CSVLogger(args_cli.csv_path)

    episode_idx = 0
    episode_return = 0.0
    episode_len = 0

    print_header()

    try:
        for i in range(args_cli.steps):
            with torch.no_grad():
                mean, _, _ = policy.compute({"states": obs}, role="policy")
                action = torch.tanh(mean)

            obs, reward, terminated, truncated, info = env.step(action)

            reward0 = to_scalar(reward[0] if isinstance(reward, torch.Tensor) and reward.ndim > 0 else reward)
            term0 = bool((terminated[0] if isinstance(terminated, torch.Tensor) and terminated.ndim > 0 else terminated).item())
            trunc0 = bool((truncated[0] if isinstance(truncated, torch.Tensor) and truncated.ndim > 0 else truncated).item())
            done0 = term0 or trunc0

            episode_return += reward0
            episode_len += 1

            # debug dict desde el env real
            if hasattr(env.unwrapped, "get_debug_row"):
                d = env.unwrapped.get_debug_row(0)
            else:
                d = {}

            action0 = action[0] if isinstance(action, torch.Tensor) and action.ndim > 1 else action
            action_list = tensor_to_list(action0)

            if i % max(1, args_cli.print_every) == 0:
                print_row(i, episode_idx, reward0, d, action_list)

            row = {
                "step": i,
                "episode": episode_idx,
                "reward": reward0,
                "done": int(done0),
                "terminated": int(term0),
                "truncated": int(trunc0),
                "episode_return_running": episode_return,
                "episode_len_running": episode_len,
                "vx_cmd": float(d.get("vx_cmd", 0.0)),
                "vx_meas": float(d.get("vx_meas", 0.0)),
                "wz_cmd": float(d.get("wz_cmd", 0.0)),
                "wz_meas": float(d.get("wz_meas", 0.0)),
                "step_h": float(d.get("step_h", 0.0)),
                "step_l": float(d.get("step_l", 0.0)),
                "clearance": float(d.get("clearance", 0.0)),
                "gait_mix": float(d.get("gait_mix", 0.0)),
                "freq_hz": float(d.get("freq_hz", 0.0)),
            }

            for j, a in enumerate(action_list):
                row[f"action_{j}"] = float(a)

            csv_logger.write_row(row)

            if done0:
                print("-" * 140)
                print(
                    f"[reset] ep={episode_idx} | ep_return={episode_return:+.4f} | ep_len={episode_len}",
                    flush=True,
                )
                print("-" * 140)

                obs, _ = env.reset()
                episode_idx += 1
                episode_return = 0.0
                episode_len = 0
                print_header()

    finally:
        csv_logger.close()
        env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()