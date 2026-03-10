# -*- coding: utf-8 -*-
"""
Entrenamiento PPO low-level condicionado por comandos ricos
Uso:
  ./isaaclab.sh -p source/hexapod_dev/train_lowlevel_rich_ppo.py --num_envs 64 --device cuda:0
  ./isaaclab.sh -p source/hexapod_dev/train_lowlevel_rich_ppo.py --num_envs 64 --device cuda:0 --headless
"""
from __future__ import annotations

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Entrena low-level PPO con comandos ricos")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--max_iterations", type=int, default=3000)
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--log_dir", type=str, default="/workspace/isaaclab/source/hexapod_dev/logs_lowlevel_rich")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

from skrl.envs.wrappers.torch import wrap_env
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed

sys.path.insert(0, os.path.dirname(__file__))
from hexapod_lowlevel_rich_env_cfg import HexapodLowLevelRichEnvCfg
from hexapod_lowlevel_rich_env import HexapodLowLevelRichEnv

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
    env_cfg = HexapodLowLevelRichEnvCfg()
    env_cfg.scene.num_envs = num_envs
    env_cfg.sim.device = device

    print("[DEBUG cfg] action_space      =", env_cfg.action_space)
    print("[DEBUG cfg] observation_space =", env_cfg.observation_space)

    return HexapodLowLevelRichEnv(cfg=env_cfg)

def build_ppo_config(log_dir: str) -> dict:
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
    cfg["experiment"]["experiment_name"] = "hexapod_lowlevel_rich_ppo"
    cfg["experiment"]["checkpoint_interval"] = 200
    cfg["experiment"]["write_interval"] = 100

    return cfg


def main():
    device = args_cli.device if args_cli.device else "cuda:0"
    log_dir = args_cli.log_dir
    os.makedirs(log_dir, exist_ok=True)

    print(f"\n[INFO] Creando env low-level rich con {args_cli.num_envs} envs en {device}...")
    env = make_env(args_cli.num_envs, device)
    env = wrap_env(env)

    obs_space = env.observation_space
    act_space = env.action_space

    print(f"[INFO] obs_space: {obs_space}")
    print(f"[INFO] act_space: {act_space}")

    memory = RandomMemory(memory_size=24, num_envs=env.num_envs, device=device)

    models = {
        "policy": Policy(obs_space, act_space, device),
        "value": Value(obs_space, act_space, device),
    }

    if args_cli.checkpoint:
        print(f"[INFO] Cargando checkpoint: {args_cli.checkpoint}")
        models["policy"].load(args_cli.checkpoint)
        models["value"].load(args_cli.checkpoint)

    ppo_cfg = build_ppo_config(log_dir)

    agent = PPO(
        models=models,
        memory=memory,
        cfg=ppo_cfg,
        observation_space=obs_space,
        action_space=act_space,
        device=device,
    )

    trainer_cfg = {
        "timesteps": args_cli.max_iterations * 24 * args_cli.num_envs,
        "headless": args_cli.headless,
    }

    trainer = SequentialTrainer(cfg=trainer_cfg, env=env, agents=agent)

    print(f"\n[INFO] Iniciando entrenamiento PPO low-level rich")
    print(f"[INFO] Iteraciones    : {args_cli.max_iterations}")
    print(f"[INFO] Envs paralelos : {args_cli.num_envs}")
    print(f"[INFO] Logs           : {log_dir}\n")

    trainer.train()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()