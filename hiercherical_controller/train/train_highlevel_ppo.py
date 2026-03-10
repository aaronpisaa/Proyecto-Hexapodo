# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Entrena high-level PPO")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--max_iterations", type=int, default=3000)
parser.add_argument("--lowlevel_checkpoint", type=str, required=True)
parser.add_argument("--vae_checkpoint", type=str, default=None)
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--log_dir", type=str, default="/workspace/isaaclab/source/fusion_hexapod/logs/logs_highlevel")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(THIS_DIR)
PROJECT_ROOT = os.path.dirname(PKG_ROOT)

for p in [PROJECT_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from skrl.envs.wrappers.torch import wrap_env
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed

from hiercherical_controller.envs.hexapod_highlevel_env_cfg import HexapodHighLevelEnvCfg
from hiercherical_controller.envs.hexapod_highlevel_env import HexapodHighLevelEnv

set_seed(42)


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


class Value(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self, clip_actions=clip_actions)

        obs_dim = self.num_observations
        self.net = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, 256),
            torch.nn.ELU(),
            torch.nn.Linear(256, 256),
            torch.nn.ELU(),
            torch.nn.Linear(256, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, 1),
        )

    def compute(self, inputs, role=""):
        return self.net(inputs["states"]), {}


def make_env(num_envs: int, device: str):
    cfg = HexapodHighLevelEnvCfg()
    cfg.scene.num_envs = num_envs
    cfg.sim.device = device
    return HexapodHighLevelEnv(
        cfg=cfg,
        lowlevel_checkpoint=args_cli.lowlevel_checkpoint,
        vae_checkpoint=args_cli.vae_checkpoint,
    )


def build_ppo_config(log_dir: str):
    cfg = PPO_DEFAULT_CONFIG.copy()
    cfg["rollouts"] = 24
    cfg["learning_epochs"] = 5
    cfg["mini_batches"] = 4
    cfg["discount_factor"] = 0.99
    cfg["lambda"] = 0.95
    cfg["learning_rate"] = 3e-4
    cfg["learning_rate_scheduler"] = KLAdaptiveRL
    cfg["learning_rate_scheduler_kwargs"] = {"kl_threshold": 0.016}
    cfg["grad_norm_clip"] = 1.0
    cfg["ratio_clip"] = 0.2
    cfg["value_clip"] = 0.2
    cfg["clip_predicted_values"] = True
    cfg["entropy_loss_scale"] = 0.005
    cfg["value_loss_scale"] = 1.0
    cfg["kl_threshold"] = 0.0
    cfg["state_preprocessor"] = None
    cfg["value_preprocessor"] = None
    cfg["experiment"]["directory"] = log_dir
    cfg["experiment"]["experiment_name"] = "hexapod_highlevel_ppo"
    cfg["experiment"]["checkpoint_interval"] = 200
    cfg["experiment"]["write_interval"] = 100
    return cfg


def main():
    device = args_cli.device if args_cli.device else "cuda:0"
    os.makedirs(args_cli.log_dir, exist_ok=True)

    env = make_env(args_cli.num_envs, device)
    env = wrap_env(env)

    print(f"[INFO] obs_space: {env.observation_space}")
    print(f"[INFO] act_space: {env.action_space}")

    memory = RandomMemory(memory_size=24, num_envs=env.num_envs, device=device)

    models = {
        "policy": Policy(env.observation_space, env.action_space, device),
        "value": Value(env.observation_space, env.action_space, device),
    }

    if args_cli.checkpoint:
        models["policy"].load(args_cli.checkpoint)
        models["value"].load(args_cli.checkpoint)

    agent = PPO(
        models=models,
        memory=memory,
        cfg=build_ppo_config(args_cli.log_dir),
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=device,
    )

    trainer = SequentialTrainer(
        cfg={
            "timesteps": args_cli.max_iterations * 24 * args_cli.num_envs,
            "headless": args_cli.headless,
        },
        env=env,
        agents=agent,
    )

    trainer.train()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()