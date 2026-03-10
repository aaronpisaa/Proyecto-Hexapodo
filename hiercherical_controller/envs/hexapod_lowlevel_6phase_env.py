# -*- coding: utf-8 -*-
from __future__ import annotations

import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import euler_xyz_from_quat

from hiercherical_controller.envs.hexapod_lowlevel_6phase_env_cfg import HexapodLowLevel6PhaseEnvCfg
from hiercherical_controller.controller.cpg6 import CPG6, CPG6Config
from hiercherical_controller.controller.gait_adapter_6phase import GaitAdapter6Phase
from hiercherical_controller.controller.mapper import Mapper, MapParams


class HexapodLowLevel6PhaseEnv(DirectRLEnv):
    cfg: HexapodLowLevel6PhaseEnvCfg

    def __init__(self, cfg: HexapodLowLevel6PhaseEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.robot = self.scene.articulations[self.cfg.robot_name]
        self.base_contact_sensor = self.scene.sensors["base_contact"]

        self.leg_joint_ids = {}
        self.all_joint_ids = []
        for leg_id, names in self.cfg.leg_joint_names.items():
            ids = []
            for joint_name in names:
                joint_ids, _ = self.robot.find_joints(joint_name)
                ids.append(int(joint_ids[0]))
            self.leg_joint_ids[leg_id] = tuple(ids)
            self.all_joint_ids.extend(ids)
        self.all_joint_ids = torch.tensor(self.all_joint_ids, dtype=torch.long, device=self.device)

        self.actions = torch.zeros((self.num_envs, 10), dtype=torch.float32, device=self.device)
        self._prev_actions = torch.zeros_like(self.actions)

        self._joint_targets = torch.zeros_like(self.robot.data.joint_pos)
        self._prev_joint_targets = torch.zeros_like(self.robot.data.joint_pos)

        self._cmd_default = torch.tensor([0.35, 0.0, 0.35, 0.45, 0.0, -0.6], dtype=torch.float32, device=self.device)
        self._curr_cmd = self._cmd_default.repeat(self.num_envs, 1).clone()
        self._cmd_prev = self._curr_cmd.clone()
        self._max_d_cmd = torch.tensor(self.cfg.max_d_cmd_rich, dtype=torch.float32, device=self.device).view(1, 6)

        self._command_resample_steps = int(self.cfg.command_resample_s / (self.cfg.sim.dt * self.cfg.decimation))
        self._ctrl_dt = self.cfg.sim.dt * self.cfg.decimation

        self._cpg = CPG6(
            num_envs=self.num_envs,
            cfg=CPG6Config(dt=self._ctrl_dt, base_freq_hz=1.0, coupling_gain=3.0),
            device=self.device,
        )
        self._adapter = GaitAdapter6Phase()

        self._mappers = {
            leg: Mapper(
                MapParams(),
                dt=self._ctrl_dt,
                hip0=-0.075,
                knee0=-0.291,
                ankle0=-1.372,
            )
            for leg in range(1, 7)
        }

        self._prev_x = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._offband_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._h_band_tol_steps = int(self.cfg.base_height_band_timeout_s / (self.cfg.sim.dt * self.cfg.decimation))

        self._last_debug = [{} for _ in range(self.num_envs)]

    def set_rich_commands(self, cmds: torch.Tensor):
        if cmds.shape != (self.num_envs, 6):
            raise ValueError(f"Se esperaba {(self.num_envs, 6)} y llegó {tuple(cmds.shape)}")
        delta = torch.clamp(cmds - self._cmd_prev, -self._max_d_cmd, self._max_d_cmd)
        self._curr_cmd = self._cmd_prev + delta
        self._cmd_prev = self._curr_cmd.clone()

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.scene.robot)
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations[self.cfg.robot_name] = self.robot

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = torch.clamp(actions.to(self.device, dtype=torch.float32), -1.0, 1.0)
        self._resample_commands_if_needed()
        self._compute_joint_targets_from_cpg(self._curr_cmd, self.actions)

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target(self._joint_targets)

    def _get_observations(self) -> dict:
        joint_pos = self.robot.data.joint_pos[:, self.all_joint_ids]
        joint_vel = self.robot.data.joint_vel[:, self.all_joint_ids]
        root_lin_vel_b = self.robot.data.root_lin_vel_b
        root_ang_vel_b = self.robot.data.root_ang_vel_b
        proj_gravity = self.robot.data.projected_gravity_b
        roll, pitch, _ = euler_xyz_from_quat(self.robot.data.root_quat_w)
        roll_pitch = torch.stack([roll, pitch], dim=-1)
        body_z = (self.robot.data.root_pos_w - self.scene.env_origins)[:, 2:3]

        obs = torch.cat(
            [
                joint_pos,
                joint_vel,
                root_lin_vel_b,
                root_ang_vel_b,
                proj_gravity,
                body_z,
                roll_pitch,
                self._curr_cmd,
            ],
            dim=-1,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        pos = self.robot.data.root_pos_w - self.scene.env_origins
        roll, pitch, _ = euler_xyz_from_quat(self.robot.data.root_quat_w)

        z = pos[:, 2]

        lin_vel_b = self.robot.data.root_lin_vel_b
        ang_vel_b = self.robot.data.root_ang_vel_b

        vx_b = lin_vel_b[:, 0]
        vy_b = lin_vel_b[:, 1]
        wz_b = ang_vel_b[:, 2]
        wx_b = ang_vel_b[:, 0]
        wy_b = ang_vel_b[:, 1]

        vx_cmd = self._curr_cmd[:, 0]
        wz_cmd = self._curr_cmd[:, 1]

        err_vx = vx_b - vx_cmd
        err_wz = wz_b - wz_cmd

        # tracking
        r_track_vx = self.cfg.rew_track_vx * torch.exp(-2.0 * err_vx * err_vx)
        r_track_wz = self.cfg.rew_track_wz * torch.exp(-1.5 * err_wz * err_wz)

        # survival
        r_survival = torch.full_like(vx_b, self.cfg.rew_survival)

        # postura
        tilt_sq = roll * roll + pitch * pitch
        r_tilt = -self.cfg.rew_tilt * tilt_sq
        r_upright = self.cfg.rew_upright * torch.exp(-4.0 * tilt_sq)

        # lateral y estabilidad angular
        r_lat = -self.cfg.rew_lateral_vel * (vy_b * vy_b)
        r_yaw_err = -self.cfg.rew_yaw_rate_error * (err_wz * err_wz)

        roll_pitch_rate_sq = wx_b * wx_b + wy_b * wy_b
        r_ang_stab = -self.cfg.rew_roll_pitch_rate * roll_pitch_rate_sq

        # altura
        h_lo, h_hi = self.cfg.base_height_band
        under = torch.clamp(h_lo - z, min=0.0)
        over = torch.clamp(z - h_hi, min=0.0)

        r_z_penalty = -self.cfg.rew_height_band * (under + over)

        in_band = ((z >= h_lo) & (z <= h_hi)).float()
        r_z_bonus = self.cfg.rew_height_band_bonus * in_band

        h_mid = 0.5 * (h_lo + h_hi)
        h_half = max(0.5 * (h_hi - h_lo), 1e-6)
        z_centered = 1.0 - torch.clamp(torch.abs(z - h_mid) / h_half, 0.0, 1.0)
        r_z_center = self.cfg.rew_height_center * z_centered * in_band

        # caída dura
        hard_fall = self._compute_hard_fall_mask(z, roll, pitch)
        r_hard = -self.cfg.rew_hard_fall * hard_fall.float()

        # base contact, si tienes el flag
        if hasattr(self, "_base_contact_flag"):
            r_base_contact = -self.cfg.rew_base_contact * self._base_contact_flag.float()
        else:
            r_base_contact = torch.zeros_like(vx_b)

        # timeout fuera de banda, si tienes el flag
        if hasattr(self, "_height_band_timeout_flag"):
            r_oob_timeout = -self.cfg.rew_out_of_band_timeout * self._height_band_timeout_flag.float()
        else:
            r_oob_timeout = torch.zeros_like(vx_b)

        # suavidad acciones
        action_delta = self.actions - self._prev_actions
        action_rate = torch.sum(action_delta * action_delta, dim=-1)
        r_action = -self.cfg.rew_action_rate * action_rate

        # suavidad joints
        joint_delta = self._joint_targets - self._prev_joint_targets
        joint_smooth = torch.mean(joint_delta * joint_delta, dim=-1)
        r_joint = -self.cfg.rew_joint_smooth * joint_smooth

        reward = (
            r_track_vx
            + r_track_wz
            + r_survival
            + r_upright
            + r_z_bonus
            + r_z_center
            + r_tilt
            + r_lat
            + r_yaw_err
            + r_ang_stab
            + r_z_penalty
            + r_hard
            + r_base_contact
            + r_oob_timeout
            + r_action
            + r_joint
        )

        reward = torch.clamp(reward, min=-200.0, max=10.0)

        self._prev_actions[:] = self.actions
        self._prev_joint_targets[:] = self._joint_targets
        self._prev_x[:] = pos[:, 0]

        return reward
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos = self.robot.data.root_pos_w - self.scene.env_origins
        roll, pitch, _ = euler_xyz_from_quat(self.robot.data.root_quat_w)
        y = pos[:, 1]
        z = pos[:, 2]

        base_contact = self._compute_base_contact_mask()
        too_low = z < self.cfg.base_height_min
        bad_orientation = (torch.abs(roll) > self.cfg.roll_limit) | (torch.abs(pitch) > self.cfg.pitch_limit)
        too_lateral = torch.abs(y) > self.cfg.max_lateral

        h_lo, h_hi = self.cfg.base_height_band
        offband_now = (z < h_lo) | (z > h_hi)
        self._offband_count = torch.where(offband_now, self._offband_count + 1, torch.zeros_like(self._offband_count))
        offband_too_long = self._offband_count >= self._h_band_tol_steps

        terminated = base_contact | too_low | bad_orientation | too_lateral | offband_too_long
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out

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
            for leg_id in range(1, 7):
                hip_j, knee_j, ankle_j = self.leg_joint_ids[leg_id]
                joint_pos[local_i, hip_j] = -0.075
                joint_pos[local_i, knee_j] = -0.291
                joint_pos[local_i, ankle_j] = -1.372

                self._prev_joint_targets[env_id, hip_j] = joint_pos[local_i, hip_j]
                self._prev_joint_targets[env_id, knee_j] = joint_pos[local_i, knee_j]
                self._prev_joint_targets[env_id, ankle_j] = joint_pos[local_i, ankle_j]

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids_t)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids_t)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids_t)

        self._curr_cmd[env_ids_t] = self._cmd_default
        self._cmd_prev[env_ids_t] = self._cmd_default
        self._prev_actions[env_ids_t] = 0.0
        self._offband_count[env_ids_t] = 0
        self._cpg.reset(env_ids_t)

    def _resample_commands_if_needed(self):
        resample_mask = (self.episode_length_buf % self._command_resample_steps) == 0
        if not torch.any(resample_mask):
            return
        env_ids = torch.nonzero(resample_mask, as_tuple=False).squeeze(-1)

        new_cmd = torch.zeros((env_ids.numel(), 6), dtype=torch.float32, device=self.device)
        new_cmd[:, 0] = torch.rand(env_ids.numel(), device=self.device) * 0.85
        new_cmd[:, 1] = (torch.rand(env_ids.numel(), device=self.device) * 2.0 - 1.0) * 1.0
        new_cmd[:, 2] = 0.15 + torch.rand(env_ids.numel(), device=self.device) * 0.55
        new_cmd[:, 3] = 0.20 + torch.rand(env_ids.numel(), device=self.device) * 0.65
        new_cmd[:, 4] = torch.rand(env_ids.numel(), device=self.device) * 0.35
        new_cmd[:, 5] = -1.0 + torch.rand(env_ids.numel(), device=self.device) * 2.0

        delta = torch.clamp(new_cmd - self._cmd_prev[env_ids], -self._max_d_cmd, self._max_d_cmd)
        self._curr_cmd[env_ids] = self._cmd_prev[env_ids] + delta
        self._cmd_prev[env_ids] = self._curr_cmd[env_ids].clone()

    def _compute_joint_targets_from_cpg(self, rich_cmds: torch.Tensor, low_actions: torch.Tensor):
        self._joint_targets[:] = self._prev_joint_targets

        out = self._adapter.map(rich_cmds, low_actions)
        x, y = self._cpg.step(
            freq_hz=out["freq_hz"],
            gait_mix=out["gait_mix"],
            dphi_bias=out["dphi"],
            dk=out["dk"],
        )

        for env_id in range(self.num_envs):
            q_leg = []
            for leg_idx, leg_id in enumerate(range(1, 7)):
                hip, knee, ankle = self._mappers[leg_id].map(
                    x=float(x[env_id, leg_idx].item()),
                    y=float(y[env_id, leg_idx].item()),
                    A1=float(out["A1"][env_id, leg_idx].item()),
                    A2=float(out["A2"][env_id, leg_idx].item()),
                    A3=float(out["A3"][env_id, leg_idx].item()),
                )
                hip_j, knee_j, ankle_j = self.leg_joint_ids[leg_id]
                self._joint_targets[env_id, hip_j] = hip
                self._joint_targets[env_id, knee_j] = knee
                self._joint_targets[env_id, ankle_j] = ankle

            self._last_debug[env_id] = {
                "vx_cmd": float(rich_cmds[env_id, 0].item()),
                "wz_cmd": float(rich_cmds[env_id, 1].item()),
                "step_h": float(rich_cmds[env_id, 2].item()),
                "step_l": float(rich_cmds[env_id, 3].item()),
                "clearance": float(rich_cmds[env_id, 4].item()),
                "gait_mix": float(rich_cmds[env_id, 5].item()),
                "freq_hz": float(out["freq_hz"][env_id].item()),
                "vx_meas": float(self.robot.data.root_lin_vel_b[env_id, 0].item()),
                "wz_meas": float(self.robot.data.root_ang_vel_b[env_id, 2].item()),
                "a0": float(low_actions[env_id, 0].item()),
                "a1": float(low_actions[env_id, 1].item()),
                "a2": float(low_actions[env_id, 2].item()),
                "a3": float(low_actions[env_id, 3].item()),
            }

        self._prev_joint_targets[:] = self._joint_targets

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

    def _compute_hard_fall_mask(self, z: torch.Tensor, roll: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
        base_contact = self._compute_base_contact_mask()
        too_low = z < self.cfg.base_height_min
        bad_orientation = (torch.abs(roll) > self.cfg.roll_limit) | (torch.abs(pitch) > self.cfg.pitch_limit)
        return base_contact | too_low | bad_orientation

    def get_debug_row(self, env_id: int = 0) -> dict:
        return self._last_debug[env_id]