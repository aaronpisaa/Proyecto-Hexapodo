# -*- coding: utf-8 -*-
from __future__ import annotations

import os
from pathlib import Path

import torch

from mapper import Mapper, MapParams
from hierarchical_control import LowLevelCPGController
from ppo_models import (
    GaussianActorCritic,
    PPOConfig,
    RolloutBuffer,
    compute_gae,
    ppo_update,
)
from low_level_env import LowLevelEnv, LowLevelTrainConfig
from high_level_env import HighLevelEnv, HighLevelTrainConfig, DummyFrozenVAE


# ------------------------------------------------------------------
# Debes reemplazar esto por tu entorno real Isaac Lab
# ------------------------------------------------------------------
class DummyBaseEnv:
    def __init__(self, num_envs=32):
        self.num_envs = num_envs
        self._step = 0

    def reset(self):
        self._step = 0
        return None

    def step_simulation(self):
        self._step += 1

    def apply_joint_position_targets(self, q_des):
        pass

    def get_robot_state(self):
        import numpy as np
        N = self.num_envs
        return {
            "base_lin_vel": np.random.randn(N, 3).astype(np.float32) * 0.1,
            "base_ang_vel": np.random.randn(N, 3).astype(np.float32) * 0.1,
            "roll_pitch_yaw": np.random.randn(N, 3).astype(np.float32) * 0.05,
            "joint_pos": np.random.randn(N, 18).astype(np.float32) * 0.1,
            "joint_vel": np.random.randn(N, 18).astype(np.float32) * 0.1,
            "contacts": (np.random.rand(N, 6) > 0.5).astype(np.float32),
            "torque": np.abs(np.random.randn(N, 18).astype(np.float32) * 0.2),
            "body_collision": (np.random.rand(N) > 0.95).astype(np.float32),
            "swing_hit": (np.random.rand(N) > 0.96).astype(np.float32),
            "feet_slip": np.abs(np.random.randn(N).astype(np.float32) * 0.2),
            "fell": (np.random.rand(N) > 0.995).astype(np.float32),
        }

    def get_goal_metrics(self):
        import numpy as np
        N = self.num_envs
        goal_local_xy = np.random.randn(N, 2).astype(np.float32)
        goal_dist = np.linalg.norm(goal_local_xy, axis=1).astype(np.float32)
        goal_heading = np.arctan2(goal_local_xy[:, 1], goal_local_xy[:, 0]).astype(np.float32)
        reached_goal = (goal_dist < 0.2).astype(np.float32)
        return {
            "goal_local_xy": goal_local_xy,
            "goal_dist": goal_dist,
            "goal_heading": goal_heading,
            "reached_goal": reached_goal,
        }

    def get_terrain_patch(self):
        import numpy as np
        N = self.num_envs
        D = 64
        return np.random.randn(N, D).astype(np.float32)


# ------------------------------------------------------------------
# Utilidades
# ------------------------------------------------------------------
def collect_rollout(env, model, horizon, device):
    rollout = RolloutBuffer()
    obs = env.reset()

    for _ in range(horizon):
        with torch.no_grad():
            action, log_prob, value = model.act(obs)

        next_obs, reward, done, _ = env.step(action)

        rollout.add(
            obs=obs,
            actions=action,
            log_probs=log_prob,
            rewards=reward,
            dones=done,
            values=value,
        )

        obs = next_obs

    with torch.no_grad():
        _, _, last_value = model.act(obs)

    return rollout, last_value


def train_ppo(env, model, optimizer, cfg: PPOConfig, total_iters: int, horizon: int, save_path: str):
    device = next(model.parameters()).device

    for it in range(total_iters):
        rollout, last_value = collect_rollout(env, model, horizon=horizon, device=device)
        batch = rollout.stack()

        advantages, returns = compute_gae(
            rewards=batch["rewards"],
            dones=batch["dones"],
            values=batch["values"],
            last_value=last_value,
            gamma=cfg.gamma,
            gae_lambda=cfg.gae_lambda,
        )

        ppo_update(
            model=model,
            optimizer=optimizer,
            rollout=batch,
            advantages=advantages,
            returns=returns,
            cfg=cfg,
        )

        mean_reward = batch["rewards"].mean().item()
        print(f"[iter {it:05d}] mean reward = {mean_reward:.4f}")

        if (it + 1) % 50 == 0:
            os.makedirs(Path(save_path).parent, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"saved -> {save_path}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ------------------------------------------------------------------
    # Base env + mapper + controller
    # ------------------------------------------------------------------
    base_env = DummyBaseEnv(num_envs=32)

    mapper = Mapper(MapParams(), dt=1.0 / 240.0)
    low_controller = LowLevelCPGController(
        mapper=mapper,
        dt=1.0 / 240.0,
        base_freq_hz=1.2,
        turn_gain=0.35,
        gait_coupling_gain=2.5,
        default_tripod=True,
    )

    # ==========================
    # 1) TRAIN LOW-LEVEL PPO
    # ==========================
    low_env = LowLevelEnv(
        base_env=base_env,
        low_controller=low_controller,
        cfg=LowLevelTrainConfig(),
        device=device,
    )

    low_obs_dim = low_env.reset().shape[-1]
    low_act_dim = 3  # d_freq, d_k, d_phase_bias

    low_model = GaussianActorCritic(obs_dim=low_obs_dim, act_dim=low_act_dim, hidden=(256, 256)).to(device)
    low_optim = torch.optim.Adam(low_model.parameters(), lr=3e-4)
    low_cfg = PPOConfig(
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        lr=3e-4,
        epochs=5,
        minibatch_size=2048,
    )

    print("\n=== TRAIN LOW-LEVEL ===")
    train_ppo(
        env=low_env,
        model=low_model,
        optimizer=low_optim,
        cfg=low_cfg,
        total_iters=300,
        horizon=128,
        save_path="checkpoints/low_level_ppo.pt",
    )

    # ==========================
    # 2) TRAIN HIGH-LEVEL PPO
    # ==========================
    # Congelas low-level PPO si luego lo integras internamente;
    # aquí dejamos el controller fijo y el high-level decide commands.
    vae = DummyFrozenVAE(in_dim=64, z_dim=32).to(device)

    high_env = HighLevelEnv(
        base_env=base_env,
        vae_encoder=vae,
        low_controller=low_controller,
        cfg=HighLevelTrainConfig(high_decimation=10),
        device=device,
    )

    high_obs_dim = high_env.reset().shape[-1]
    high_act_dim = 6  # vx,wz,step_len,step_h,clearance,gait_mix

    high_model = GaussianActorCritic(obs_dim=high_obs_dim, act_dim=high_act_dim, hidden=(256, 256)).to(device)
    high_optim = torch.optim.Adam(high_model.parameters(), lr=3e-4)
    high_cfg = PPOConfig(
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        lr=3e-4,
        epochs=5,
        minibatch_size=2048,
    )

    print("\n=== TRAIN HIGH-LEVEL ===")
    train_ppo(
        env=high_env,
        model=high_model,
        optimizer=high_optim,
        cfg=high_cfg,
        total_iters=300,
        horizon=64,
        save_path="checkpoints/high_level_ppo.pt",
    )


if __name__ == "__main__":
    main()