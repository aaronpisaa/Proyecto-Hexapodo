#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Entrenamiento PPO para hexapodo con Isaac Lab + skrl
Uso:
    ./isaaclab.sh -p source/hexapod_dev/train_ppo.py --num_envs 64 --device cuda:0
    ./isaaclab.sh -p source/hexapod_dev/train_ppo.py --num_envs 64 --device cuda:0 --headless
"""

import argparse
import os
import sys

# ---------------------------------------------------------------------------
# 1. Parsear args ANTES de lanzar la app (Isaac Lab requirement)
# ---------------------------------------------------------------------------
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Entrena hexapodo con PPO.")
parser.add_argument("--num_envs", type=int, default=64, help="Numero de entornos paralelos.")
parser.add_argument("--max_iterations", type=int, default=3000, help="Iteraciones de entrenamiento.")
parser.add_argument("--checkpoint", type=str, default=None, help="Ruta a checkpoint para continuar.")
parser.add_argument(
    "--log_dir",
    type=str,
    default="/workspace/isaaclab/source/hexapod_dev/logs",
    help="Carpeta de logs y checkpoints.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ---------------------------------------------------------------------------
# 2. Imports post-launch
# ---------------------------------------------------------------------------
import torch
import gymnasium as gym

from isaaclab.envs import ManagerBasedRLEnv

# skrl
from skrl.envs.wrappers.torch import wrap_env
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.memories.torch import RandomMemory
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed

# Env config local
sys.path.insert(0, os.path.dirname(__file__))
from envs import HexapodEnvCfg

set_seed(42)

# ---------------------------------------------------------------------------
# 3. Modelos de red neuronal
# ---------------------------------------------------------------------------

class Policy(GaussianMixin, Model):
    """Actor: obs -> distribucion gaussiana sobre acciones."""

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
    """Critic: obs -> valor escalar."""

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


# ---------------------------------------------------------------------------
# 4. Crear entorno
# ---------------------------------------------------------------------------

def make_env(num_envs: int, device: str) -> ManagerBasedRLEnv:
    env_cfg = HexapodEnvCfg()
    env_cfg.scene.num_envs = num_envs
    env_cfg.sim.device = device
    return ManagerBasedRLEnv(cfg=env_cfg)


# ---------------------------------------------------------------------------
# 5. Configurar PPO
# ---------------------------------------------------------------------------

def build_ppo_config(env, device: str, log_dir: str) -> dict:
    cfg = PPO_DEFAULT_CONFIG.copy()

    # Hiperparametros
    cfg["rollouts"] = 24             # pasos por env antes de update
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

    # Normalizar obs y value
    cfg["state_preprocessor"] = None
    cfg["value_preprocessor"] = None

    # Logging
    cfg["experiment"]["directory"] = log_dir
    cfg["experiment"]["experiment_name"] = "hexapod_ppo"
    cfg["experiment"]["checkpoint_interval"] = 200
    cfg["experiment"]["write_interval"] = 100

    return cfg


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------

def main():
    device = args_cli.device if args_cli.device else "cuda:0"
    log_dir = args_cli.log_dir
    os.makedirs(log_dir, exist_ok=True)

    print(f"\n[INFO] Creando entorno con {args_cli.num_envs} envs en {device}...")
    env = make_env(args_cli.num_envs, device)
    env = wrap_env(env)

    obs_space = env.observation_space
    act_space = env.action_space

    print(f"[INFO] obs_space : {obs_space}")
    print(f"[INFO] act_space : {act_space}")

    # Memoria para PPO (on-policy)
    memory = RandomMemory(
        memory_size=24,
        num_envs=env.num_envs,
        device=device,
    )

    # Instanciar modelos
    models = {
        "policy": Policy(obs_space, act_space, device),
        "value": Value(obs_space, act_space, device),
    }

    # Cargar checkpoint si se pide
    if args_cli.checkpoint:
        print(f"[INFO] Cargando checkpoint: {args_cli.checkpoint}")
        for model in models.values():
            model.load(args_cli.checkpoint)

    # Config PPO
    ppo_cfg = build_ppo_config(env, device, log_dir)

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

    print(f"\n[INFO] Iniciando entrenamiento PPO...")
    print(f"[INFO] Iteraciones     : {args_cli.max_iterations}")
    print(f"[INFO] Envs paralelos  : {args_cli.num_envs}")
    print(f"[INFO] Logs            : {log_dir}\n")

    trainer.train()

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
