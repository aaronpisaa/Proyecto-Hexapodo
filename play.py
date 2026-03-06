#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Play hexapod con politica entrenada.")
parser.add_argument("--checkpoint", type=str, default="logs/hexapod_ppo/checkpoints/best_agent.pt")
parser.add_argument("--scene", type=str, default="flat", choices=["flat", "house", "obstacles"])
parser.add_argument("--num_envs", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = False

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
from isaaclab.envs import ManagerBasedRLEnv
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.envs.wrappers.torch import wrap_env

sys.path.insert(0, os.path.dirname(__file__))
from envs import HexapodEnvCfg, get_scene_cfg


class Policy(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False):
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions=clip_actions, clip_log_std=True,
                               min_log_std=-20.0, max_log_std=2.0)
        obs_dim = self.num_observations
        act_dim = self.num_actions
        self.net = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, 256), torch.nn.ELU(),
            torch.nn.Linear(256, 256),     torch.nn.ELU(),
            torch.nn.Linear(256, 128),     torch.nn.ELU(),
        )
        self.mean_layer = torch.nn.Linear(128, act_dim)
        self.log_std    = torch.nn.Parameter(torch.zeros(act_dim))

    def compute(self, inputs, role=""):
        x = self.net(inputs["states"])
        return self.mean_layer(x), self.log_std, {}


class Value(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions=clip_actions)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(self.num_observations, 256), torch.nn.ELU(),
            torch.nn.Linear(256, 256), torch.nn.ELU(),
            torch.nn.Linear(256, 128), torch.nn.ELU(),
            torch.nn.Linear(128, 1),
        )

    def compute(self, inputs, role=""):
        return self.net(inputs["states"]), {}


def main():
    device = args_cli.device if args_cli.device else "cuda:0"

    checkpoint = args_cli.checkpoint
    if not os.path.isabs(checkpoint):
        checkpoint = os.path.join("/workspace/isaaclab/source/hexapod_dev", checkpoint)
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint no encontrado: {checkpoint}")

    print(f"\n[INFO] Checkpoint : {checkpoint}")
    print(f"[INFO] Escena     : {args_cli.scene}")

    env_spacing = 6.0 if args_cli.scene in ("house", "obstacles") else 2.5
    env_cfg = HexapodEnvCfg()
    env_cfg.scene = get_scene_cfg(args_cli.scene, args_cli.num_envs, env_spacing)
    env_cfg.sim.device = device

    env = ManagerBasedRLEnv(cfg=env_cfg)
    env = wrap_env(env)

    models = {
        "policy": Policy(env.observation_space, env.action_space, device),
        "value":  Value(env.observation_space, env.action_space, device),
    }

    for model in models.values():
        model.load(checkpoint)
        model.eval()

    print("[INFO] Checkpoint cargado. Corriendo politica...\n")

    obs, _ = env.reset()
    step = 0

    with torch.inference_mode():
        while simulation_app.is_running():
            actions, _, _ = models["policy"].act({"states": obs}, role="policy")
            obs, rewards, terminated, truncated, info = env.step(actions)

            done = terminated | truncated
            if step % 200 == 0:
                print(f"[step {step:06d}] reward_mean={rewards.mean().item():.3f}")

            step += 1

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
