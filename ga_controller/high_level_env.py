# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch

from hierarchical_control import HighLevelCmd, LowLevelCPGController


@dataclass
class HighLevelTrainConfig:
    high_decimation: int = 10
    max_episode_steps: int = 2000
    action_scales: tuple = (0.8, 1.2, 0.8, 0.7, 0.8, 1.0)  # vx, wz, step_len, step_h, clearance, gait_mix


class DummyFrozenVAE(torch.nn.Module):
    """
    Reemplaza con tu encoder real.
    """
    def __init__(self, in_dim: int, z_dim: int = 32):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(in_dim, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, z_dim),
        )
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, x):
        return self.encoder(x)


class HighLevelEnv:
    """
    Entrena high-level PPO:
      - ve z_vae + goal local + estado resumido
      - emite HighLevelCmd
      - el low-level ejecuta locomoción a cada step
    """

    def __init__(
        self,
        base_env,
        vae_encoder: torch.nn.Module,
        low_controller: LowLevelCPGController,
        cfg: HighLevelTrainConfig,
        device: str = "cuda",
    ):
        self.base_env = base_env
        self.vae_encoder = vae_encoder.eval()
        self.low_controller = low_controller
        self.cfg = cfg
        self.device = device

        self.num_envs = getattr(base_env, "num_envs", 1)
        self.step_count = np.zeros(self.num_envs, dtype=np.int32)
        self.high_cmds = [
            HighLevelCmd(vx_cmd=0.2, wz_cmd=0.0, step_length=0.45, step_height=0.25, clearance=0.0, gait_mix=-0.5)
            for _ in range(self.num_envs)
        ]
        self.prev_goal_dist = np.ones(self.num_envs, dtype=np.float32) * 10.0

    def reset(self):
        self.base_env.reset()
        self.step_count[:] = 0
        self.prev_goal_dist[:] = self._get_goal_metrics()["goal_dist"]
        return self._build_high_obs()

    def _get_robot_state(self) -> Dict[str, np.ndarray]:
        return self.base_env.get_robot_state()

    def _get_goal_metrics(self) -> Dict[str, np.ndarray]:
        """
        Debe devolver:
          goal_local_xy: (N,2)
          goal_dist: (N,)
          goal_heading: (N,)
          reached_goal: (N,)
        """
        return self.base_env.get_goal_metrics()

    def _get_terrain_patch(self) -> np.ndarray:
        """
        Puede ser heightmap ya flatten o depth patch ya flatten.
        Shape esperado: (N, D)
        """
        return self.base_env.get_terrain_patch()

    def _apply_joint_targets(self, q_des: np.ndarray):
        self.base_env.apply_joint_position_targets(q_des)

    @torch.no_grad()
    def _build_high_obs(self) -> torch.Tensor:
        state = self._get_robot_state()
        goal = self._get_goal_metrics()

        terrain = self._get_terrain_patch()
        terrain_t = torch.tensor(terrain, dtype=torch.float32, device=self.device)
        z_vae = self.vae_encoder(terrain_t).cpu().numpy()

        obs_list = []
        for env_id in range(self.num_envs):
            obs = np.concatenate([
                z_vae[env_id],                                   # z
                state["base_lin_vel"][env_id],                   # 3
                state["base_ang_vel"][env_id],                   # 3
                state["roll_pitch_yaw"][env_id][:2],             # 2
                state["contacts"][env_id],                       # 6
                goal["goal_local_xy"][env_id],                   # 2
                np.array([
                    goal["goal_dist"][env_id],
                    np.sin(goal["goal_heading"][env_id]),
                    np.cos(goal["goal_heading"][env_id]),
                ], dtype=np.float32),                            # 3
            ]).astype(np.float32)
            obs_list.append(obs)

        obs = np.stack(obs_list, axis=0)
        return torch.tensor(obs, dtype=torch.float32, device=self.device)

    def _action_to_cmd(self, action: np.ndarray) -> HighLevelCmd:
        s = self.cfg.action_scales
        vx = float(np.clip(action[0] * s[0], -0.1, 0.8))
        wz = float(np.clip(action[1] * s[1], -1.2, 1.2))
        step_len = float(np.clip(0.45 + action[2] * 0.25 * s[2], 0.1, 1.0))
        step_h = float(np.clip(0.25 + action[3] * 0.15 * s[3], 0.05, 0.8))
        clearance = float(np.clip(action[4] * 0.2 * s[4], 0.0, 0.4))
        gait_mix = float(np.clip(action[5] * s[5], -1.0, 1.0))

        return HighLevelCmd(
            vx_cmd=vx,
            wz_cmd=wz,
            step_length=step_len,
            step_height=step_h,
            clearance=clearance,
            gait_mix=gait_mix,
        )

    def step(self, high_actions: torch.Tensor):
        high_actions_np = high_actions.detach().cpu().numpy()

        for env_id in range(self.num_envs):
            self.high_cmds[env_id] = self._action_to_cmd(high_actions_np[env_id])

        # Ejecuta low-level varios steps
        for _ in range(self.cfg.high_decimation):
            q_des_batch = []
            for env_id in range(self.num_envs):
                out = self.low_controller.step(self.high_cmds[env_id], low_action=None)
                q_des_batch.append(out.q_des)

            q_des_batch = np.stack(q_des_batch, axis=0)
            self._apply_joint_targets(q_des_batch)
            self.base_env.step_simulation()
            self.step_count += 1

        obs = self._build_high_obs()
        reward = self._compute_reward()
        done = self._check_done()
        return obs, reward, done, {}

    def _check_done(self) -> torch.Tensor:
        state = self._get_robot_state()
        goal = self._get_goal_metrics()

        done = np.logical_or.reduce([
            state["fell"].astype(bool),
            goal["reached_goal"].astype(bool),
            self.step_count >= self.cfg.max_episode_steps,
        ])
        return torch.tensor(done.astype(np.float32), dtype=torch.float32, device=self.device)

    def _compute_reward(self) -> torch.Tensor:
        state = self._get_robot_state()
        goal = self._get_goal_metrics()

        rewards = []
        for env_id in range(self.num_envs):
            goal_dist = float(goal["goal_dist"][env_id])
            goal_heading = float(goal["goal_heading"][env_id])
            reached_goal = float(goal["reached_goal"][env_id])

            progress = float(self.prev_goal_dist[env_id] - goal_dist)
            self.prev_goal_dist[env_id] = goal_dist

            roll, pitch = state["roll_pitch_yaw"][env_id][0], state["roll_pitch_yaw"][env_id][1]
            fell = float(state["fell"][env_id])
            body_collision = float(state["body_collision"][env_id])
            swing_hit = float(state["swing_hit"][env_id])
            slip = float(state["feet_slip"][env_id])

            v = state["base_lin_vel"][env_id][:2]
            g = goal["goal_local_xy"][env_id]
            g_norm = np.linalg.norm(g) + 1e-6
            g_hat = g / g_norm
            vel_to_goal = float(np.dot(v, g_hat))

            reward = (
                4.0 * progress +
                0.5 * np.cos(goal_heading) +
                1.0 * vel_to_goal +
                20.0 * reached_goal -
                3.0 * body_collision -
                2.0 * swing_hit -
                10.0 * fell -
                1.0 * (roll ** 2 + pitch ** 2) -
                0.2 * slip
            )
            rewards.append(reward)

        rewards = np.asarray(rewards, dtype=np.float32)
        return torch.tensor(rewards, dtype=torch.float32, device=self.device)