#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import euler_xyz_from_quat

from hexapod_low_level_env_cfg import HexapodLowLevelEnvCfg

from hierarchical_control import HighLevelCmd, LowLevelCPGController
from mapper import Mapper, MapParams


class HexapodLowLevelEnv(DirectRLEnv):
    cfg: HexapodLowLevelEnvCfg

    def __init__(self, cfg: HexapodLowLevelEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.robot = self.scene.articulations[self.cfg.robot_name]
        self.base_contact_sensor = self.scene.sensors["base_contact"]

        # -------------------------------------------------
        # Resolver joints igual que en tu env GA
        # -------------------------------------------------
        self.leg_joint_ids: dict[int, tuple[int, int, int]] = {}
        self.all_joint_ids = []
        for leg_id, names in self.cfg.leg_joint_names.items():
            ids = []
            for joint_name in names:
                joint_ids, _ = self.robot.find_joints(joint_name)
                if len(joint_ids) != 1:
                    raise RuntimeError(f"No se pudo resolver exactamente 1 joint para: {joint_name}")
                ids.append(int(joint_ids[0]))
            self.leg_joint_ids[leg_id] = tuple(ids)
            self.all_joint_ids.extend(ids)

        self.all_joint_ids = torch.tensor(self.all_joint_ids, dtype=torch.long, device=self.device)

        # Base body idx
        base_body_ids, _ = self.robot.find_bodies(self.cfg.base_body_name)
        if len(base_body_ids) != 1:
            raise RuntimeError(f"No se pudo resolver exactamente 1 body para: {self.cfg.base_body_name}")
        self.base_body_idx = int(base_body_ids[0])

        # Foot body ids opcionales para contactos por pata
        self.foot_body_ids = []
        for body_name in self.cfg.foot_body_names:
            ids, _ = self.robot.find_bodies(body_name)
            if len(ids) != 1:
                raise RuntimeError(f"No se pudo resolver exactamente 1 body para foot: {body_name}")
            self.foot_body_ids.append(int(ids[0]))
        self.foot_body_ids = torch.tensor(self.foot_body_ids, dtype=torch.long, device=self.device)

        # -------------------------------------------------
        # Buffers
        # -------------------------------------------------
        self.actions = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        # low action = [d_freq, d_k, d_phase_bias]
        self._joint_targets = torch.zeros_like(self.robot.data.joint_pos)
        self._prev_joint_targets = torch.zeros_like(self.robot.data.joint_pos)

        self._step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._episode_reward_sum = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        # comando actual por env: vx, wz, step_length, step_height, clearance, gait_mix
        self._cmd_tensor = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)
        self._set_default_commands()

        # controllers uno por env
        self._controllers: list[LowLevelCPGController | None] = [None for _ in range(self.num_envs)]

        self._ctrl_dt = self.cfg.sim.dt * self.cfg.decimation

        # cache para reward
        self._last_base_pos_xy = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        self._last_base_yaw = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

    # ------------------------------------------------------------------
    # Scene
    # ------------------------------------------------------------------
    def _setup_scene(self):
        self.robot = Articulation(self.cfg.scene.robot)

        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)

        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])

        self.scene.articulations[self.cfg.robot_name] = self.robot

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------
    def _set_default_commands(self):
        self._cmd_tensor[:] = torch.tensor(
            [
                0.25,   # vx_cmd
                0.00,   # wz_cmd
                0.55,   # step_length
                0.30,   # step_height
                0.00,   # clearance
                -1.00,  # gait_mix
            ],
            dtype=torch.float32,
            device=self.device,
        ).view(1, -1)

    def _resample_commands(self, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return

        n = env_ids.numel()

        vx = torch.rand(n, device=self.device) * (self.cfg.cmd_vx_max - self.cfg.cmd_vx_min) + self.cfg.cmd_vx_min
        wz = torch.rand(n, device=self.device) * (self.cfg.cmd_wz_max - self.cfg.cmd_wz_min) + self.cfg.cmd_wz_min
        gait_mix = torch.rand(n, device=self.device) * 2.0 - 1.0

        step_length = torch.clamp(0.35 + 0.45 * vx, 0.20, 0.90)
        step_height = torch.clamp(0.20 + 0.15 * torch.abs(wz), 0.15, 0.60)
        clearance = torch.zeros_like(vx)

        self._cmd_tensor[env_ids, 0] = vx
        self._cmd_tensor[env_ids, 1] = wz
        self._cmd_tensor[env_ids, 2] = step_length
        self._cmd_tensor[env_ids, 3] = step_height
        self._cmd_tensor[env_ids, 4] = clearance
        self._cmd_tensor[env_ids, 5] = gait_mix

    def _cmd_from_env(self, env_id: int) -> HighLevelCmd:
        c = self._cmd_tensor[env_id]
        return HighLevelCmd(
            vx_cmd=float(c[0].item()),
            wz_cmd=float(c[1].item()),
            step_length=float(c[2].item()),
            step_height=float(c[3].item()),
            clearance=float(c[4].item()),
            gait_mix=float(c[5].item()),
        )

    # ------------------------------------------------------------------
    # Controller build
    # ------------------------------------------------------------------
    def _build_controller(self, env_id: int):
        self._controllers[env_id] = LowLevelCPGController(
            mapper=Mapper(
                MapParams(
                    hip_max=self.cfg.hip_max,
                    knee_max=self.cfg.knee_max,
                    ankle_max=self.cfg.ankle_max,
                ),
                dt=self._ctrl_dt,
                hip0=self.cfg.hip0,
                knee0=self.cfg.knee0,
                ankle0=self.cfg.ankle0,
            ),
            dt=self._ctrl_dt,
            num_legs=6,
            base_freq_hz=self.cfg.base_freq_hz,
            turn_gain=self.cfg.turn_gain,
            gait_coupling_gain=self.cfg.gait_coupling_gain,
            default_tripod=True,
        )

    # ------------------------------------------------------------------
    # RL flow
    # ------------------------------------------------------------------
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        actions = actions.to(self.device, dtype=torch.float32)
        # low-level action = [d_freq, d_k, d_phase_bias]
        actions[:, 0] = torch.clamp(actions[:, 0], -1.0, 1.0)
        actions[:, 1] = torch.clamp(actions[:, 1], -1.0, 1.0)
        actions[:, 2] = torch.clamp(actions[:, 2], -1.0, 1.0)

        self.actions = actions
        self._compute_joint_targets_from_low_level(self.actions)

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target(self._joint_targets)

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------
    def _get_observations(self) -> dict:
        joint_pos = self.robot.data.joint_pos[:, self.all_joint_ids]
        joint_vel = self.robot.data.joint_vel[:, self.all_joint_ids]

        root_lin_vel_b = self.robot.data.root_lin_vel_b
        root_ang_vel_b = self.robot.data.root_ang_vel_b
        roll, pitch, yaw = euler_xyz_from_quat(self.robot.data.root_quat_w)

        contacts = self._get_feet_contacts()

        # phi por env
        phi_all = torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)
        for env_id in range(self.num_envs):
            ctrl = self._controllers[env_id]
            if ctrl is None:
                self._build_controller(env_id)
                ctrl = self._controllers[env_id]
            phi_np = ctrl.phi.astype(np.float32)
            phi_all[env_id] = torch.from_numpy(phi_np).to(self.device)

        obs = torch.cat(
            [
                root_lin_vel_b,                         # 3
                root_ang_vel_b,                         # 3
                torch.stack([roll, pitch], dim=-1),    # 2
                joint_pos,                              # 18
                joint_vel,                              # 18
                contacts,                               # 6
                torch.sin(phi_all),                     # 6
                torch.cos(phi_all),                     # 6
                self._cmd_tensor[:, :2],                # vx_cmd, wz_cmd
            ],
            dim=-1,
        )
        return {"policy": obs}

    # ------------------------------------------------------------------
    # Rewards
    # ------------------------------------------------------------------
    def _get_rewards(self) -> torch.Tensor:
        root_lin_vel_b = self.robot.data.root_lin_vel_b
        root_ang_vel_b = self.robot.data.root_ang_vel_b
        roll, pitch, _ = euler_xyz_from_quat(self.robot.data.root_quat_w)

        vx = root_lin_vel_b[:, 0]
        wz = root_ang_vel_b[:, 2]

        vx_cmd = self._cmd_tensor[:, 0]
        wz_cmd = self._cmd_tensor[:, 1]

        r_track_v = -torch.abs(vx - vx_cmd)
        r_track_w = -torch.abs(wz - wz_cmd)
        r_stability = -(roll ** 2 + pitch ** 2)

        slip = self._compute_feet_slip()
        r_slip = -0.2 * slip

        base_contact = self._compute_base_contact_mask()
        z = (self.robot.data.root_pos_w - self.scene.env_origins)[:, 2]
        too_low = z < self.cfg.base_height_min
        fell = base_contact | too_low
        r_fall = -10.0 * fell.float()

        reward = (
            2.0 * r_track_v +
            1.0 * r_track_w +
            1.0 * r_stability +
            r_slip +
            r_fall
        )

        self._episode_reward_sum += reward
        return reward

    # ------------------------------------------------------------------
    # Dones
    # ------------------------------------------------------------------
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos = self.robot.data.root_pos_w - self.scene.env_origins
        z = pos[:, 2]

        roll, pitch, _ = euler_xyz_from_quat(self.robot.data.root_quat_w)
        base_contact = self._compute_base_contact_mask()

        too_low = z < self.cfg.base_height_min
        bad_orientation = (torch.abs(roll) > self.cfg.roll_limit) | (torch.abs(pitch) > self.cfg.pitch_limit)

        terminated = base_contact | too_low | bad_orientation
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        return terminated, time_out

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES

        super()._reset_idx(env_ids)
        env_ids_t = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)

        default_root_state = self.robot.data.default_root_state[env_ids_t].clone()
        default_root_state[:, :3] += self.scene.env_origins[env_ids_t]

        default_root_state[:, 0] = self.scene.env_origins[env_ids_t, 0] + self.cfg.spawn_x
        default_root_state[:, 1] = self.scene.env_origins[env_ids_t, 1] + self.cfg.spawn_y
        default_root_state[:, 2] = self.cfg.spawn_z

        joint_pos = self.robot.data.default_joint_pos[env_ids_t].clone()
        joint_vel = self.robot.data.default_joint_vel[env_ids_t].clone()

        for local_i, env_id in enumerate(env_ids_t.tolist()):
            self._build_controller(env_id)
            ctrl = self._controllers[env_id]
            ctrl.reset(randomize_phase=self.cfg.randomize_phase_on_reset)

            # postura inicial desde offsets del mapper
            for leg_id in range(1, 7):
                hip_j, knee_j, ankle_j = self.leg_joint_ids[leg_id]

                joint_pos[local_i, hip_j] = self.cfg.hip0
                joint_pos[local_i, knee_j] = self.cfg.knee0
                joint_pos[local_i, ankle_j] = self.cfg.ankle0

                self._prev_joint_targets[env_id, hip_j] = self.cfg.hip0
                self._prev_joint_targets[env_id, knee_j] = self.cfg.knee0
                self._prev_joint_targets[env_id, ankle_j] = self.cfg.ankle0

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids_t)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids_t)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids_t)

        self._joint_targets[env_ids_t] = self._prev_joint_targets[env_ids_t]
        self._episode_reward_sum[env_ids_t] = 0.0
        self._step_count[env_ids_t] = 0

        self._resample_commands(env_ids_t)

    # ------------------------------------------------------------------
    # Joint target computation
    # ------------------------------------------------------------------
    def _compute_joint_targets_from_low_level(self, actions: torch.Tensor):
        beta = float(self.cfg.ema_beta)
        max_step = float(self.cfg.max_joint_step)

        self._joint_targets[:] = self._prev_joint_targets

        for env_id in range(self.num_envs):
            ctrl = self._controllers[env_id]
            if ctrl is None:
                self._build_controller(env_id)
                ctrl = self._controllers[env_id]

            cmd = self._cmd_from_env(env_id)

            low_action = np.asarray(
                [
                    float(actions[env_id, 0].item()) * self.cfg.action_scale_freq,
                    float(actions[env_id, 1].item()) * self.cfg.action_scale_k,
                    float(actions[env_id, 2].item()) * self.cfg.action_scale_phase,
                ],
                dtype=np.float32,
            )

            out = ctrl.step(cmd, low_action=low_action)

            # out.q_des: (18,) orden [leg0 h,k,a, leg1 h,k,a, ...]
            # tu env usa leg_id = 1..6
            q_des = out.q_des.reshape(6, 3)

            for i in range(6):
                leg_id = i + 1
                hip_des, knee_des, ankle_des = float(q_des[i, 0]), float(q_des[i, 1]), float(q_des[i, 2])

                hip_j, knee_j, ankle_j = self.leg_joint_ids[leg_id]

                hip_prev = float(self._prev_joint_targets[env_id, hip_j].item())
                knee_prev = float(self._prev_joint_targets[env_id, knee_j].item())
                ankle_prev = float(self._prev_joint_targets[env_id, ankle_j].item())

                hip_t = beta * hip_des + (1.0 - beta) * hip_prev
                knee_t = beta * knee_des + (1.0 - beta) * knee_prev
                ankle_t = beta * ankle_des + (1.0 - beta) * ankle_prev

                hip_t = hip_prev + max(-max_step, min(max_step, hip_t - hip_prev))
                knee_t = knee_prev + max(-max_step, min(max_step, knee_t - knee_prev))
                ankle_t = ankle_prev + max(-max_step, min(max_step, ankle_t - ankle_prev))

                self._joint_targets[env_id, hip_j] = hip_t
                self._joint_targets[env_id, knee_j] = knee_t
                self._joint_targets[env_id, ankle_j] = ankle_t

        self._prev_joint_targets[:] = self._joint_targets

        # resample periódico de comandos
        self._step_count += 1
        needs_resample = (self._step_count % self.cfg.cmd_resample_interval) == 0
        env_ids = torch.nonzero(needs_resample, as_tuple=False).squeeze(-1)
        if env_ids.numel() > 0:
            self._resample_commands(env_ids)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _compute_base_contact_mask(self) -> torch.Tensor:
        if not self.cfg.terminate_on_base_contact:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        forces = self.base_contact_sensor.data.net_forces_w
        force_norm = torch.linalg.norm(forces, dim=-1)

        if force_norm.ndim == 2:
            max_force = force_norm.max(dim=1).values
        else:
            max_force = force_norm.view(self.num_envs, -1).max(dim=1).values

        return max_force > self.cfg.base_contact_force_threshold

    def _get_feet_contacts(self) -> torch.Tensor:
        """
        Requiere sensor de contacto por cuerpos del robot o una aproximación desde body forces.
        Si no tienes aún sensor por pie, esto igual te deja andando con una aproximación básica.
        """
        if not hasattr(self.robot.data, "body_lin_vel_w"):
            return torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device)

        # Si tienes contacto neto por body, aquí puedes reemplazarlo.
        # Por ahora dejamos aproximación con altura relativa baja + velocidad z pequeña.
        body_pos_w = self.robot.data.body_pos_w[:, self.foot_body_ids]
        body_vel_w = self.robot.data.body_lin_vel_w[:, self.foot_body_ids]

        foot_z = body_pos_w[..., 2]
        foot_vz = torch.abs(body_vel_w[..., 2])

        contacts = ((foot_z < self.cfg.foot_contact_height_threshold) & (foot_vz < self.cfg.foot_contact_vz_threshold)).float()
        return contacts

    def _compute_feet_slip(self) -> torch.Tensor:
        if not hasattr(self.robot.data, "body_lin_vel_w"):
            return torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        body_vel_w = self.robot.data.body_lin_vel_w[:, self.foot_body_ids]
        foot_xy_speed = torch.linalg.norm(body_vel_w[..., :2], dim=-1)
        contacts = self._get_feet_contacts()

        slip = (foot_xy_speed * contacts).mean(dim=1)
        return slip