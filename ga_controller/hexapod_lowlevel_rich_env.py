# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import euler_xyz_from_quat

from hexapod_lowlevel_rich_env_cfg import HexapodLowLevelRichEnvCfg

from controller.oscillator import HopfParams, DualHopf
from controller.action_adapter import GaitGenome
from controller.mapper2 import MapParams, Mapper
from controller.cpg_skew import PhaseSkewer
from controller.polar_skew import leg_phase_offset
from controller.high_to_low_command_adapter import HighToLowCommandAdapter, RichCommand


class HexapodLowLevelRichEnv(DirectRLEnv):
    cfg: HexapodLowLevelRichEnvCfg

    def __init__(self, cfg: HexapodLowLevelRichEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.robot = self.scene.articulations[self.cfg.robot_name]
        self.base_contact_sensor = self.scene.sensors["base_contact"]

        self.leg_joint_ids = {}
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

        base_body_ids, _ = self.robot.find_bodies(self.cfg.base_body_name)
        if len(base_body_ids) != 1:
            raise RuntimeError(f"No se pudo resolver exactamente 1 body para: {self.cfg.base_body_name}")
        self.base_body_idx = int(base_body_ids[0])

        # ---------------------------------------------------------
        # Low-level PPO actions (residuals)
        # [d_omega, d_a1, d_a2, d_phi, d_balance]
        # ---------------------------------------------------------
        self.actions = torch.zeros((self.num_envs, 5), dtype=torch.float32, device=self.device)
        self._prev_actions = torch.zeros_like(self.actions)
        self._max_d_low_action = torch.tensor(
            self.cfg.max_d_low_action, dtype=torch.float32, device=self.device
        ).view(1, 5)

        self._joint_targets = torch.zeros_like(self.robot.data.joint_pos)
        self._prev_joint_targets = torch.zeros_like(self.robot.data.joint_pos)

        # ---------------------------------------------------------
        # Commands rich (lo que luego vendrá del high-level)
        # [vx_cmd, wz_cmd, step_height, step_length, clearance, gait_mix]
        # ---------------------------------------------------------
        self._cmd_default = torch.tensor(
            [0.35, 0.0, 0.35, 0.45, 0.0, -0.6],
            dtype=torch.float32,
            device=self.device,
        )
        self._curr_cmd = self._cmd_default.repeat(self.num_envs, 1).clone()
        self._cmd_prev = self._curr_cmd.clone()
        self._max_d_cmd = torch.tensor(
            self.cfg.max_d_cmd_rich, dtype=torch.float32, device=self.device
        ).view(1, 6)

        self._command_resample_steps = int(self.cfg.command_resample_s / (self.cfg.sim.dt * self.cfg.decimation))

        self._prev_x = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._offband_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._episode_reward_sum = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        self._h_band_tol_steps = int(self.cfg.base_height_band_timeout_s / (self.cfg.sim.dt * self.cfg.decimation))
        self._phase_skewer = PhaseSkewer()
        self._ctrl_dt = self.cfg.sim.dt * self.cfg.decimation

        # ---------------------------------------------------------
        # Genome base fijo para el locomotor
        # ---------------------------------------------------------
        self._genome = GaitGenome(
            alpha=30.0,
            mu=1.0,
            delta=0.5,
            theta=math.pi,
            A1_base=0.22,
            A2_base=0.55,
            A3_base=0.08,
            hip0=-0.075,
            knee0=-0.291,
            ankle0=-1.372,
            hip_spread=0.0,
            omega_min=2.4,
            omega_max=3.6,
            k_stride=0.10,
            k_turn=0.22,
            k_lift=0.22,
            phi_skew_max=0.20,
        )

        self._cmd_adapter = HighToLowCommandAdapter(self._genome, omega_cap=self.cfg.omega_cap)

        self._hopf = [None for _ in range(self.num_envs)]
        self._mapper_A = [None for _ in range(self.num_envs)]
        self._mapper_B = [None for _ in range(self.num_envs)]

        self._last_debug = [{} for _ in range(self.num_envs)]

    # ---------------------------------------------------------
    # Public helper for future hierarchical setup
    # ---------------------------------------------------------
    def set_rich_commands(self, cmds: torch.Tensor):
        """
        Futuro uso jerárquico: el high-level PPO llama esto.
        cmds shape: (num_envs, 6)
        """
        if cmds.shape != (self.num_envs, 6):
            raise ValueError(f"Se esperaba shape {(self.num_envs, 6)} y llegó {tuple(cmds.shape)}")
        cmds = cmds.to(self.device, dtype=torch.float32)
        delta = torch.clamp(cmds - self._cmd_prev, -self._max_d_cmd, self._max_d_cmd)
        self._curr_cmd = self._cmd_prev + delta
        self._cmd_prev = self._curr_cmd.clone()

    # ---------------------------------------------------------
    # Scene
    # ---------------------------------------------------------
    def _setup_scene(self):
        self.robot = Articulation(self.cfg.scene.robot)

        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)

        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])

        self.scene.articulations[self.cfg.robot_name] = self.robot

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    # ---------------------------------------------------------
    # PPO low-level actions
    # ---------------------------------------------------------
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        actions = actions.to(self.device, dtype=torch.float32)
        actions = torch.clamp(actions, -1.0, 1.0)

        delta = torch.clamp(actions - self._prev_actions, -self._max_d_low_action, self._max_d_low_action)
        actions = self._prev_actions + delta
        self._prev_actions = actions.clone()
        self.actions = actions

        # si no estás en jerárquico aún, muestrea comandos ricos aleatorios aquí
        self._resample_commands_if_needed()

        self._compute_joint_targets_from_cpg(self._curr_cmd, self.actions)

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target(self._joint_targets)

    # ---------------------------------------------------------
    # Observations
    # ---------------------------------------------------------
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
                joint_pos,           # 18
                joint_vel,           # 18
                root_lin_vel_b,      # 3
                root_ang_vel_b,      # 3
                proj_gravity,        # 3
                body_z,              # 1
                roll_pitch,          # 2
                self._curr_cmd,      # 6 rich commands
            ],
            dim=-1,
        )
        return {"policy": obs}

    # ---------------------------------------------------------
    # Rewards
    # ---------------------------------------------------------
    def _get_rewards(self) -> torch.Tensor:
        pos = self.robot.data.root_pos_w - self.scene.env_origins

        roll, pitch, _ = euler_xyz_from_quat(self.robot.data.root_quat_w)

        x = pos[:, 0]
        y = pos[:, 1]
        z = pos[:, 2]

        vx_b = self.robot.data.root_lin_vel_b[:, 0]
        wz_b = self.robot.data.root_ang_vel_b[:, 2]

        vx_cmd = self._curr_cmd[:, 0]
        wz_cmd = self._curr_cmd[:, 1]

        err_vx = vx_b - vx_cmd
        err_wz = wz_b - wz_cmd

        r_track_vx = self.cfg.rew_track_vx * torch.exp(-2.0 * err_vx * err_vx)
        r_track_wz = self.cfg.rew_track_wz * torch.exp(-1.5 * err_wz * err_wz)

        r_tilt = -self.cfg.rew_tilt * (torch.abs(roll) + torch.abs(pitch))
        r_lat = -self.cfg.rew_lateral * torch.abs(y)

        h_lo, h_hi = self.cfg.base_height_band
        under = torch.clamp(h_lo - z, min=0.0)
        over = torch.clamp(z - h_hi, min=0.0)
        r_zband = -self.cfg.rew_height_band * (under + over)

        hard_fall = self._compute_hard_fall_mask(z, roll, pitch)
        r_hard = -self.cfg.rew_hard_fall * hard_fall.float()

        action_rate = torch.sum((self.actions - self._prev_actions).abs(), dim=-1)
        r_action = -self.cfg.rew_action_rate * action_rate

        joint_smooth = torch.mean(torch.abs(self._joint_targets - self._prev_joint_targets), dim=-1)
        r_joint = -self.cfg.rew_joint_smooth * joint_smooth

        reward = r_track_vx + r_track_wz + r_tilt + r_lat + r_zband + r_hard + r_action + r_joint

        self._episode_reward_sum += reward
        self._prev_x = x.clone()

        if self.common_step_counter % 200 == 0:
            print(
                "[DBG]",
                "vx_cmd", float(vx_cmd[0].item()),
                "vx", float(vx_b[0].item()),
                "wz_cmd", float(wz_cmd[0].item()),
                "wz", float(wz_b[0].item()),
                "reward", float(reward[0].item()),
            )
        
        return reward

    # ---------------------------------------------------------
    # Dones
    # ---------------------------------------------------------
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
        self._offband_count = torch.where(
            offband_now,
            self._offband_count + 1,
            torch.zeros_like(self._offband_count),
        )
        offband_too_long = self._offband_count >= self._h_band_tol_steps

        terminated = base_contact | too_low | bad_orientation | too_lateral | offband_too_long
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out

    # ---------------------------------------------------------
    # Reset
    # ---------------------------------------------------------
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
            self._build_env_controllers(env_id)

            for leg_id in range(1, 7):
                hip_j, knee_j, ankle_j = self.leg_joint_ids[leg_id]
                joint_pos[local_i, hip_j] = self._genome.hip_spread + self._genome.hip0
                joint_pos[local_i, knee_j] = self._genome.knee0
                joint_pos[local_i, ankle_j] = self._genome.ankle0

                self._prev_joint_targets[env_id, hip_j] = joint_pos[local_i, hip_j]
                self._prev_joint_targets[env_id, knee_j] = joint_pos[local_i, knee_j]
                self._prev_joint_targets[env_id, ankle_j] = joint_pos[local_i, ankle_j]

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids_t)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids_t)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids_t)

        self._prev_x[env_ids_t] = self.cfg.spawn_x
        self._offband_count[env_ids_t] = 0
        self._episode_reward_sum[env_ids_t] = 0.0

        self._curr_cmd[env_ids_t] = self._cmd_default
        self._cmd_prev[env_ids_t] = self._cmd_default
        self._prev_actions[env_ids_t] = 0.0

    # ---------------------------------------------------------
    # Controllers
    # ---------------------------------------------------------
    def _build_env_controllers(self, env_id: int):
        self._hopf[env_id] = DualHopf(
            HopfParams(
                alpha=self._genome.alpha,
                mu=self._genome.mu,
                delta=self._genome.delta,
                theta=self._genome.theta,
            ),
            dt=self._ctrl_dt,
        )

        self._mapper_A[env_id] = {
            leg: Mapper(
                MapParams(),
                dt=self._ctrl_dt,
                hip0=self._genome.hip0,
                knee0=self._genome.knee0,
                ankle0=self._genome.ankle0,
            )
            for leg in self.cfg.tripod_A
        }

        self._mapper_B[env_id] = {
            leg: Mapper(
                MapParams(),
                dt=self._ctrl_dt,
                hip0=self._genome.hip0,
                knee0=self._genome.knee0,
                ankle0=self._genome.ankle0,
            )
            for leg in self.cfg.tripod_B
        }

    # ---------------------------------------------------------
    # Random command generator for training low-level
    # ---------------------------------------------------------
    def _resample_commands_if_needed(self):
        resample_mask = (self.episode_length_buf % self._command_resample_steps) == 0
        if not torch.any(resample_mask):
            return

        env_ids = torch.nonzero(resample_mask, as_tuple=False).squeeze(-1)

        new_cmd = torch.zeros((env_ids.numel(), 6), dtype=torch.float32, device=self.device)
        new_cmd[:, 0] = torch.rand(env_ids.numel(), device=self.device) * 0.85                    # vx_cmd
        new_cmd[:, 1] = (torch.rand(env_ids.numel(), device=self.device) * 2.0 - 1.0) * 1.0      # wz_cmd
        new_cmd[:, 2] = 0.15 + torch.rand(env_ids.numel(), device=self.device) * 0.55             # step_height
        new_cmd[:, 3] = 0.20 + torch.rand(env_ids.numel(), device=self.device) * 0.65             # step_length
        new_cmd[:, 4] = torch.rand(env_ids.numel(), device=self.device) * 0.35                     # clearance
        new_cmd[:, 5] = -1.0 + torch.rand(env_ids.numel(), device=self.device) * 2.0              # gait_mix

        delta = torch.clamp(new_cmd - self._cmd_prev[env_ids], -self._max_d_cmd, self._max_d_cmd)
        self._curr_cmd[env_ids] = self._cmd_prev[env_ids] + delta
        self._cmd_prev[env_ids] = self._curr_cmd[env_ids].clone()

    # ---------------------------------------------------------
    # Core locomotion
    # ---------------------------------------------------------
    def _compute_joint_targets_from_cpg(self, rich_cmds: torch.Tensor, low_actions: torch.Tensor):
        beta = float(self.cfg.ema_beta)
        max_step = float(self.cfg.max_joint_step)

        self._joint_targets[:] = self._prev_joint_targets

        scales = self.cfg.low_residual_scales

        for env_id in range(self.num_envs):
            if self._hopf[env_id] is None:
                self._build_env_controllers(env_id)

            hopf = self._hopf[env_id]
            mapper_A = self._mapper_A[env_id]
            mapper_B = self._mapper_B[env_id]

            cmd = RichCommand(
                vx_cmd=float(rich_cmds[env_id, 0].item()),
                wz_cmd=float(rich_cmds[env_id, 1].item()),
                step_height=float(rich_cmds[env_id, 2].item()),
                step_length=float(rich_cmds[env_id, 3].item()),
                clearance=float(rich_cmds[env_id, 4].item()),
                gait_mix=float(rich_cmds[env_id, 5].item()),
            )
            base = self._cmd_adapter.map_rich(cmd)

            low = low_actions[env_id]
            d_omega = float(low[0].item()) * scales["d_omega"]
            d_a1 = float(low[1].item()) * scales["d_a1"]
            d_a2 = float(low[2].item()) * scales["d_a2"]
            d_phi = float(low[3].item()) * scales["d_phi"]
            d_balance = float(low[4].item()) * scales["d_balance"]

            omega = float(min(max(base["omega"] + d_omega, self._genome.omega_min), min(self._genome.omega_max, self.cfg.omega_cap)))
            A1 = float(max(0.02, base["A1"] * (1.0 + d_a1)))
            A2 = float(max(0.02, base["A2"] * (1.0 + d_a2)))
            A3 = float(max(0.01, base["A3"]))
            phi_skew = float(base["phi_skew"] + self._genome.phi_skew_max * d_phi)
            tripod_balance = float(base["tripod_balance"] + d_balance)

            yA, yB = hopf.step(omega)
            xA = float(hopf.x[0])
            xB = float(hopf.x[1])

            cmd_wz = cmd.wz_cmd
            left_scale = float(base["left_stride_scale"])
            right_scale = float(base["right_stride_scale"])

            def leg_group_scale(leg_id: int) -> float:
                if leg_id in (1, 2, 3):
                    return left_scale
                return right_scale

            def leg_lift_boost(leg_id: int) -> float:
                if leg_id in (1, 4):
                    return float(base["lift_boost_front"])
                elif leg_id in (2, 5):
                    return float(base["lift_boost_mid"])
                else:
                    return float(base["lift_boost_rear"])

            def per_leg(leg_id: int, y_val: float, x_val: float, mapper_dict, group_name: str):
                dphi = leg_phase_offset(leg_id, phi_skew)
                y_eff = self._phase_skewer.apply(y_val, x_val, dphi) if dphi != 0.0 else y_val

                side_scale = leg_group_scale(leg_id)
                A1_leg = A1 * side_scale

                # balance entre tripod A/B
                if group_name == "A":
                    A2_group = A2 * (1.0 + tripod_balance)
                else:
                    A2_group = A2 * (1.0 - tripod_balance)

                A2_leg = max(0.02, A2_group + leg_lift_boost(leg_id))
                A3_leg = max(0.01, A3 + 0.25 * leg_lift_boost(leg_id))

                hip, knee, ankle = mapper_dict[leg_id].map(
                    x=x_val,
                    y=y_eff,
                    A1=A1_leg,
                    A2=A2_leg,
                    A3=A3_leg,
                )

                hip += self._genome.hip_spread

                hip_j, knee_j, ankle_j = self.leg_joint_ids[leg_id]

                hip_t = beta * hip + (1.0 - beta) * float(self._prev_joint_targets[env_id, hip_j].item())
                knee_t = beta * knee + (1.0 - beta) * float(self._prev_joint_targets[env_id, knee_j].item())
                ankle_t = beta * ankle + (1.0 - beta) * float(self._prev_joint_targets[env_id, ankle_j].item())

                hip_prev = float(self._prev_joint_targets[env_id, hip_j].item())
                knee_prev = float(self._prev_joint_targets[env_id, knee_j].item())
                ankle_prev = float(self._prev_joint_targets[env_id, ankle_j].item())

                hip_t = hip_prev + max(-max_step, min(max_step, hip_t - hip_prev))
                knee_t = knee_prev + max(-max_step, min(max_step, knee_t - knee_prev))
                ankle_t = ankle_prev + max(-max_step, min(max_step, ankle_t - ankle_prev))

                self._joint_targets[env_id, hip_j] = hip_t
                self._joint_targets[env_id, knee_j] = knee_t
                self._joint_targets[env_id, ankle_j] = ankle_t

            for leg_id in self.cfg.tripod_A:
                per_leg(leg_id, yA, xA, mapper_A, "A")

            for leg_id in self.cfg.tripod_B:
                per_leg(leg_id, yB, xB, mapper_B, "B")

            self._last_debug[env_id] = {
                "vx_cmd": float(cmd.vx_cmd),
                "wz_cmd": float(cmd.wz_cmd),
                "step_h": float(cmd.step_height),
                "step_l": float(cmd.step_length),
                "clearance": float(cmd.clearance),
                "gait_mix": float(cmd.gait_mix),
                "omega": omega,
                "A1": A1,
                "A2": A2,
                "A3": A3,
                "phi_skew": phi_skew,
                "tripod_balance": tripod_balance,
                "xA": xA,
                "yA": float(yA),
                "xB": xB,
                "yB": float(yB),
                "low0": float(low[0].item()),
                "low1": float(low[1].item()),
                "low2": float(low[2].item()),
                "low3": float(low[3].item()),
                "low4": float(low[4].item()),
                "vx_meas": float(self.robot.data.root_lin_vel_b[env_id, 0].item()),
                "wz_meas": float(self.robot.data.root_ang_vel_b[env_id, 2].item()),
            }

        self._prev_joint_targets[:] = self._joint_targets

    # ---------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------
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