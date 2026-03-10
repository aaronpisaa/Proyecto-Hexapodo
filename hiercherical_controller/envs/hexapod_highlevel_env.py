# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import sys
from collections.abc import Sequence
import torch

from isaaclab.utils.math import euler_xyz_from_quat

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from .hexapod_lowlevel_6phase_env import HexapodLowLevel6PhaseEnv
from .hexapod_highlevel_env_cfg import HexapodHighLevelEnvCfg
from ..models.vae_encoder import FrozenVAEEncoder
from ..controller.lowlevel_runtime import LowLevelRuntime


class HexapodHighLevelEnv(HexapodLowLevel6PhaseEnv):
    cfg: HexapodHighLevelEnvCfg

    def __init__(
        self,
        cfg: HexapodHighLevelEnvCfg,
        lowlevel_checkpoint: str,
        vae_checkpoint: str | None = None,
        render_mode: str | None = None,
        **kwargs,
    ):
        super().__init__(cfg, render_mode=render_mode, **kwargs)

        self._goal = torch.tensor(cfg.default_goal, dtype=torch.float32, device=self.device).repeat(self.num_envs, 1)
        self._prev_goal_dist = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        self._high_actions = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)

        # VAE frozen
        self._vae = FrozenVAEEncoder(cfg.terrain_patch_dim, cfg.vae_latent_dim).to(self.device)
        if vae_checkpoint is not None:
            self._vae.load_state_dict(torch.load(vae_checkpoint, map_location=self.device))
        self._vae.eval()

        # low-level frozen runtime
        self._low_runtime = LowLevelRuntime(self, lowlevel_checkpoint, self.device)

    # ---------------------------------------------------------
    # High-level action
    # ---------------------------------------------------------
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._high_actions = torch.clamp(actions.to(self.device, dtype=torch.float32), -1.0, 1.0)
        rich_cmds = self._high_action_to_rich_cmd(self._high_actions)
        self.set_rich_commands(rich_cmds)

        # Ejecuta low-level varios substeps por cada high step
        for _ in range(self.cfg.high_decimation):
            low_obs = super()._get_observations()["policy"]
            low_action = self._low_runtime.act(low_obs)
            self.actions = low_action
            self._compute_joint_targets_from_cpg(self._curr_cmd, self.actions)

    # ---------------------------------------------------------
    # Observation high-level
    # ---------------------------------------------------------
    def _get_observations(self) -> dict:
        state = self._get_high_state()
        return {"policy": state}

    def _get_high_state(self) -> torch.Tensor:
        root_lin_vel_b = self.robot.data.root_lin_vel_b
        root_ang_vel_b = self.robot.data.root_ang_vel_b

        roll, pitch, yaw = euler_xyz_from_quat(self.robot.data.root_quat_w)
        roll_pitch = torch.stack([roll, pitch], dim=-1)

        contacts = self._get_contacts()

        goal_local_xy, goal_dist, goal_heading = self._get_goal_features()

        terrain_patch = self._get_terrain_patch()
        z_vae = self._vae(terrain_patch)

        obs = torch.cat(
            [
                z_vae,                       # 32
                root_lin_vel_b,             # 3
                root_ang_vel_b,             # 3
                roll_pitch,                 # 2
                contacts,                   # 6
                goal_local_xy,              # 2
                goal_dist.unsqueeze(-1),    # 1
                torch.sin(goal_heading).unsqueeze(-1),  # 1
                torch.cos(goal_heading).unsqueeze(-1),  # 1
            ],
            dim=-1,
        )
        return obs

    def _get_contacts(self) -> torch.Tensor:
        # aproximación simple usando joint/contact state
        # puedes reemplazar por contactos reales por pie
        return torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)

    def _get_goal_features(self):
        pos_w = self.robot.data.root_pos_w - self.scene.env_origins
        goal_xy = self._goal[:, :2]
        delta = goal_xy - pos_w[:, :2]

        yaw = euler_xyz_from_quat(self.robot.data.root_quat_w)[2]
        cy = torch.cos(-yaw)
        sy = torch.sin(-yaw)

        gx = cy * delta[:, 0] - sy * delta[:, 1]
        gy = sy * delta[:, 0] + cy * delta[:, 1]

        goal_local_xy = torch.stack([gx, gy], dim=-1)
        goal_dist = torch.linalg.norm(goal_local_xy, dim=-1)
        goal_heading = torch.atan2(gy, gx)

        return goal_local_xy, goal_dist, goal_heading

    def _get_terrain_patch(self) -> torch.Tensor:
        # placeholder: reemplazar con heightmap/depth real
        return torch.zeros(
            (self.num_envs, self.cfg.terrain_patch_dim),
            dtype=torch.float32,
            device=self.device,
        )

    # ---------------------------------------------------------
    # High-level reward
    # ---------------------------------------------------------
    def _get_rewards(self) -> torch.Tensor:
        pos_w = self.robot.data.root_pos_w - self.scene.env_origins
        roll, pitch, _ = euler_xyz_from_quat(self.robot.data.root_quat_w)

        goal_local_xy, goal_dist, goal_heading = self._get_goal_features()

        progress = self._prev_goal_dist - goal_dist
        self._prev_goal_dist = goal_dist.clone()

        g_hat = goal_local_xy / (goal_dist.unsqueeze(-1) + 1e-6)
        vel_to_goal = torch.sum(self.robot.data.root_lin_vel_b[:, :2] * g_hat, dim=-1)

        reached_goal = (goal_dist < self.cfg.goal_radius).float()

        body_collision = self._compute_base_contact_mask().float()
        fell = self._compute_hard_fall_mask(pos_w[:, 2], roll, pitch).float()
        slip = torch.zeros_like(goal_dist)

        reward = (
            self.cfg.rew_goal_progress * progress
            + self.cfg.rew_goal_heading * torch.cos(goal_heading)
            + self.cfg.rew_vel_to_goal * vel_to_goal
            + self.cfg.rew_goal_reached * reached_goal
            - self.cfg.rew_body_collision * body_collision
            - self.cfg.rew_fall * fell
            - self.cfg.rew_slip * slip
        )

        return reward

    # ---------------------------------------------------------
    # Dones high-level
    # ---------------------------------------------------------
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated, time_out = super()._get_dones()

        _, goal_dist, _ = self._get_goal_features()
        reached_goal = goal_dist < self.cfg.goal_radius

        terminated = terminated | reached_goal
        return terminated, time_out

    # ---------------------------------------------------------
    # Reset
    # ---------------------------------------------------------
    def _reset_idx(self, env_ids: Sequence[int] | None):
        super()._reset_idx(env_ids)

        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        env_ids_t = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)

        self._goal[env_ids_t, 0] = 3.0 + torch.rand(len(env_ids_t), device=self.device) * 2.0
        self._goal[env_ids_t, 1] = (torch.rand(len(env_ids_t), device=self.device) * 2.0 - 1.0) * 2.0
        self._goal[env_ids_t, 2] = 0.0

        _, goal_dist, _ = self._get_goal_features()
        self._prev_goal_dist[env_ids_t] = goal_dist[env_ids_t]

    # ---------------------------------------------------------
    # Map high-level action -> rich locomotion command
    # ---------------------------------------------------------
    def _high_action_to_rich_cmd(self, actions: torch.Tensor) -> torch.Tensor:
        cmds = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)

        cmds[:, 0] = torch.clamp(0.45 + 0.35 * actions[:, 0], -0.1, 0.8)   # vx_cmd
        cmds[:, 1] = torch.clamp(1.0 * actions[:, 1], -1.2, 1.2)            # wz_cmd
        cmds[:, 2] = torch.clamp(0.30 + 0.20 * actions[:, 2], 0.05, 0.8)    # step_height
        cmds[:, 3] = torch.clamp(0.45 + 0.25 * actions[:, 3], 0.1, 1.0)     # step_length
        cmds[:, 4] = torch.clamp(0.20 * (actions[:, 4] + 1.0) / 2.0, 0.0, 0.4)  # clearance
        cmds[:, 5] = torch.clamp(actions[:, 5], -1.0, 1.0)                   # gait_mix

        return cmds