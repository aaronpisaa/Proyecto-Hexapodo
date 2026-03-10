# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Replay low-level rich PPO")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=1000)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
SOURCE_ROOT = os.path.dirname(PROJECT_ROOT)

if SOURCE_ROOT not in sys.path:
    sys.path.insert(0, SOURCE_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch

from skrl.envs.wrappers.torch import wrap_env
from skrl.models.torch import GaussianMixin, Model

from fusion_hexapod.controller.hexapod_lowlevel_rich_env_cfg import HexapodLowLevelRichEnvCfg
from fusion_hexapod.controller.hexapod_lowlevel_rich_env import HexapodLowLevelRichEnv


class Policy(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False):
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(
            self,
            clip_actions=clip_actions,
            clip_log_std=True,
            min_log_std=-20.0,
            max_log_std=2.0,
        )

        obs_dim = self.num_observations
        act_dim = self.num_actions

        self.net = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, 256),
            torch.nn.ELU(),
            torch.nn.Linear(256, 256),
            torch.nn.ELU(),
            torch.nn.Linear(256, 128),
            torch.nn.ELU(),
        )
        self.mean_layer = torch.nn.Linear(128, act_dim)
        self.log_std = torch.nn.Parameter(torch.zeros(act_dim))

    def compute(self, inputs, role=""):
        x = self.net(inputs["states"])
        return self.mean_layer(x), self.log_std, {}


def make_env(num_envs: int, device: str):
    env_cfg = HexapodLowLevelRichEnvCfg()
    env_cfg.scene.num_envs = num_envs
    env_cfg.sim.device = device
    return HexapodLowLevelRichEnv(cfg=env_cfg)


def print_header():
    print(
        f"{'step':>5} | {'vx_cmd':>6} {'vx':>6} | {'wz_cmd':>7} {'wz':>7} | "
        f"{'sh':>5} {'sl':>5} {'clr':>5} {'gmix':>6} | "
        f"{'omg':>5} {'A1':>5} {'A2':>5} {'phi':>5} {'bal':>5} | "
        f"{'a0':>6} {'a1':>6} {'a2':>6} {'a3':>6} {'a4':>6}"
    )
    print("-" * 132)


def print_row(step_i: int, d: dict):
    print(
        f"{step_i:5d} | "
        f"{d.get('vx_cmd', 0.0):6.2f} {d.get('vx_meas', 0.0):6.2f} | "
        f"{d.get('wz_cmd', 0.0):7.2f} {d.get('wz_meas', 0.0):7.2f} | "
        f"{d.get('step_h', 0.0):5.2f} {d.get('step_l', 0.0):5.2f} {d.get('clearance', 0.0):5.2f} {d.get('gait_mix', 0.0):6.2f} | "
        f"{d.get('omega', 0.0):5.2f} {d.get('A1', 0.0):5.2f} {d.get('A2', 0.0):5.2f} {d.get('phi_skew', 0.0):5.2f} {d.get('tripod_balance', 0.0):5.2f} | "
        f"{d.get('low0', 0.0):6.2f} {d.get('low1', 0.0):6.2f} {d.get('low2', 0.0):6.2f} {d.get('low3', 0.0):6.2f} {d.get('low4', 0.0):6.2f}"
    )


def main():
    device = args_cli.device if args_cli.device else "cuda:0"

    env = make_env(args_cli.num_envs, device)
    wrapped = wrap_env(env)

    obs_space = wrapped.observation_space
    act_space = wrapped.action_space

    print(f"[INFO] obs_space: {obs_space}")
    print(f"[INFO] act_space: {act_space}")

    policy = Policy(obs_space, act_space, device)
    policy.load(args_cli.checkpoint)
    policy.eval()

    obs, _ = wrapped.reset()

    print_header()

    for i in range(args_cli.steps):
        with torch.no_grad():
            mean, _, _ = policy.compute({"states": obs}, role="policy")
            action = torch.tanh(mean)

        obs, reward, terminated, truncated, info = wrapped.step(action)

        d = wrapped.unwrapped.get_debug_row(0)
        print_row(i, d)

        done = torch.logical_or(terminated, truncated)
        if bool(done[0].item()):
            obs, _ = wrapped.reset()
            print("-" * 132)
            print("[reset]")
            print_header()

    wrapped.close()


if __name__ == "__main__":
    main()
    simulation_app.close()