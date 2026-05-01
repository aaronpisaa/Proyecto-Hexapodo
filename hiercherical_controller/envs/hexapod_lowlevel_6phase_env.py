#!/usr/bin/env python3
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
        self._prev_prev_joint_targets = torch.zeros_like(self.robot.data.joint_pos)

        # [vx_cmd, wz_cmd, step_h, step_l, clearance]
        self._cmd_default = torch.tensor(
            [0.20, 0.0, 0.28, 0.32, 0.06],
            dtype=torch.float32,
            device=self.device,
        )
        self._curr_cmd = self._cmd_default.repeat(self.num_envs, 1).clone()
        self._cmd_prev = self._curr_cmd.clone()
        self._max_d_cmd = torch.tensor(self.cfg.max_d_cmd_rich, dtype=torch.float32, device=self.device).view(1, 5)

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

        self._base_contact_flag = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._height_band_timeout_flag = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self._curriculum_progress = torch.full(
            (self.num_envs,),
            float(self.cfg.curriculum_initial_progress),
            dtype=torch.float32,
            device=self.device,
        )

        self._episode_return_buf = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._perf_history: list[float] = []

    # -------------------------------------------------------------------------
    # UTILIDADES
    # -------------------------------------------------------------------------
    def _lerp(self, a: float, b: float, t: torch.Tensor) -> torch.Tensor:
        return a + (b - a) * t

    def _curriculum_mean_progress(self) -> torch.Tensor:
        return torch.clamp(
            self._curriculum_progress.mean(),
            self.cfg.curriculum_min_progress,
            self.cfg.curriculum_max_progress,
        )

    def _curriculum_progress_per_env(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        if env_ids is None:
            return torch.clamp(
                self._curriculum_progress,
                self.cfg.curriculum_min_progress,
                self.cfg.curriculum_max_progress,
            )
        return torch.clamp(
            self._curriculum_progress[env_ids],
            self.cfg.curriculum_min_progress,
            self.cfg.curriculum_max_progress,
        )

    # -------------------------------------------------------------------------
    # CURRICULUM MIXTO
    # -------------------------------------------------------------------------
    def _curriculum_mix_weights(self, p: torch.Tensor):
        easy = self._lerp(self.cfg.curriculum_easy_weight_start, self.cfg.curriculum_easy_weight_end, p)

        medium_up = self._lerp(
            self.cfg.curriculum_medium_weight_start,
            self.cfg.curriculum_medium_weight_mid,
            torch.clamp(p * 2.0, 0.0, 1.0),
        )
        medium_down = self._lerp(
            self.cfg.curriculum_medium_weight_mid,
            self.cfg.curriculum_medium_weight_end,
            torch.clamp((p - 0.5) * 2.0, 0.0, 1.0),
        )
        medium = torch.where(p < 0.5, medium_up, medium_down)

        hard = self._lerp(self.cfg.curriculum_hard_weight_start, self.cfg.curriculum_hard_weight_end, p)

        total = easy + medium + hard + 1e-8
        easy = easy / total
        medium = medium / total
        hard = hard / total
        return easy, medium, hard

    def _sample_curriculum_bucket(self, env_ids: torch.Tensor) -> torch.Tensor:
        p = self._curriculum_progress_per_env(env_ids)
        easy_w, med_w, hard_w = self._curriculum_mix_weights(p)

        u = torch.rand(env_ids.numel(), device=self.device)
        bucket = torch.zeros(env_ids.numel(), dtype=torch.long, device=self.device)
        bucket = torch.where(u < easy_w, bucket, torch.ones_like(bucket))
        bucket = torch.where(u >= (easy_w + med_w), torch.full_like(bucket, 2), bucket)
        return bucket

    def _get_bucket_command_ranges(self, bucket: torch.Tensor):
        n = bucket.numel()
        device = self.device

        vx_max = torch.empty(n, dtype=torch.float32, device=device)
        wz_max = torch.empty(n, dtype=torch.float32, device=device)
        step_h_min = torch.empty(n, dtype=torch.float32, device=device)
        step_h_max = torch.empty(n, dtype=torch.float32, device=device)
        step_l_min = torch.empty(n, dtype=torch.float32, device=device)
        step_l_max = torch.empty(n, dtype=torch.float32, device=device)
        clr_min = torch.empty(n, dtype=torch.float32, device=device)
        clr_max = torch.empty(n, dtype=torch.float32, device=device)
        easy = bucket == 0
        medium = bucket == 1
        hard = bucket == 2

        vx_max[easy] = self.cfg.curriculum_vx_max_easy
        wz_max[easy] = self.cfg.curriculum_wz_max_easy
        step_h_min[easy] = self.cfg.curriculum_step_h_min_easy
        step_h_max[easy] = self.cfg.curriculum_step_h_max_easy
        step_l_min[easy] = self.cfg.curriculum_step_l_min_easy
        step_l_max[easy] = self.cfg.curriculum_step_l_max_easy
        clr_min[easy] = self.cfg.curriculum_clearance_min_easy
        clr_max[easy] = self.cfg.curriculum_clearance_max_easy

        vx_max[medium] = self.cfg.curriculum_vx_max_medium
        wz_max[medium] = self.cfg.curriculum_wz_max_medium
        step_h_min[medium] = self.cfg.curriculum_step_h_min_medium
        step_h_max[medium] = self.cfg.curriculum_step_h_max_medium
        step_l_min[medium] = self.cfg.curriculum_step_l_min_medium
        step_l_max[medium] = self.cfg.curriculum_step_l_max_medium
        clr_min[medium] = self.cfg.curriculum_clearance_min_medium
        clr_max[medium] = self.cfg.curriculum_clearance_max_medium

        vx_max[hard] = self.cfg.curriculum_vx_max_hard
        wz_max[hard] = self.cfg.curriculum_wz_max_hard
        step_h_min[hard] = self.cfg.curriculum_step_h_min_hard
        step_h_max[hard] = self.cfg.curriculum_step_h_max_hard
        step_l_min[hard] = self.cfg.curriculum_step_l_min_hard
        step_l_max[hard] = self.cfg.curriculum_step_l_max_hard
        clr_min[hard] = self.cfg.curriculum_clearance_min_hard
        clr_max[hard] = self.cfg.curriculum_clearance_max_hard

        return {
            "vx_max": vx_max,
            "wz_max": wz_max,
            "step_h_min": step_h_min,
            "step_h_max": step_h_max,
            "step_l_min": step_l_min,
            "step_l_max": step_l_max,
            "clr_min": clr_min,
            "clr_max": clr_max,
        }

    def _get_curriculum_runtime(self):
        if not self.cfg.use_curriculum:
            return {
                "height_lo": self.cfg.base_height_band[0],
                "height_hi": self.cfg.base_height_band[1],
                "max_lateral": self.cfg.max_lateral,
                "roll_limit": self.cfg.roll_limit,
                "pitch_limit": self.cfg.pitch_limit,
                "rew_track_vx": self.cfg.rew_track_vx,
                "rew_track_wz": self.cfg.rew_track_wz,
                "rew_action_rate": self.cfg.rew_action_rate,
                "rew_joint_smooth": self.cfg.rew_joint_smooth,
                "rew_joint_acc": self.cfg.rew_joint_acc,
                "rew_energy": self.cfg.rew_energy_proxy,
            }

        p = self._curriculum_mean_progress()

        height_lo = self._lerp(self.cfg.curriculum_height_band_easy[0], self.cfg.curriculum_height_band_hard[0], p)
        height_hi = self._lerp(self.cfg.curriculum_height_band_easy[1], self.cfg.curriculum_height_band_hard[1], p)

        max_lateral = self._lerp(self.cfg.curriculum_max_lateral_easy, self.cfg.curriculum_max_lateral_hard, p)
        roll_limit = self._lerp(self.cfg.curriculum_roll_limit_easy, self.cfg.curriculum_roll_limit_hard, p)
        pitch_limit = self._lerp(self.cfg.curriculum_pitch_limit_easy, self.cfg.curriculum_pitch_limit_hard, p)

        rew_track_vx = self._lerp(self.cfg.curriculum_rew_track_vx_easy, self.cfg.curriculum_rew_track_vx_hard, p)
        rew_track_wz = self._lerp(self.cfg.curriculum_rew_track_wz_easy, self.cfg.curriculum_rew_track_wz_hard, p)
        rew_action_rate = self._lerp(self.cfg.curriculum_rew_action_rate_easy, self.cfg.curriculum_rew_action_rate_hard, p)
        rew_joint_smooth = self._lerp(self.cfg.curriculum_rew_joint_smooth_easy, self.cfg.curriculum_rew_joint_smooth_hard, p)
        rew_joint_acc = self._lerp(self.cfg.curriculum_rew_joint_acc_easy, self.cfg.curriculum_rew_joint_acc_hard, p)
        rew_energy = self._lerp(self.cfg.curriculum_rew_energy_easy, self.cfg.curriculum_rew_energy_hard, p)

        return {
            "height_lo": float(height_lo.item()),
            "height_hi": float(height_hi.item()),
            "max_lateral": float(max_lateral.item()),
            "roll_limit": float(roll_limit.item()),
            "pitch_limit": float(pitch_limit.item()),
            "rew_track_vx": float(rew_track_vx.item()),
            "rew_track_wz": float(rew_track_wz.item()),
            "rew_action_rate": float(rew_action_rate.item()),
            "rew_joint_smooth": float(rew_joint_smooth.item()),
            "rew_joint_acc": float(rew_joint_acc.item()),
            "rew_energy": float(rew_energy.item()),
        }

    def _advance_curriculum_on_reset(self, env_ids_t: torch.Tensor):
        if not self.cfg.use_curriculum:
            return
        self._curriculum_progress[env_ids_t] += self.cfg.curriculum_delta_per_env_reset
        self._curriculum_progress[env_ids_t] = torch.clamp(
            self._curriculum_progress[env_ids_t],
            self.cfg.curriculum_min_progress,
            self.cfg.curriculum_max_progress,
        )

    def _maybe_advance_curriculum_from_performance(self):
        if not self.cfg.use_curriculum or not self.cfg.curriculum_use_perf_gate:
            return
        if len(self._perf_history) < self.cfg.curriculum_perf_window:
            return

        recent = self._perf_history[-self.cfg.curriculum_perf_window:]
        mean_perf = float(sum(recent) / len(recent))

        if mean_perf >= self.cfg.curriculum_perf_threshold:
            self._curriculum_progress += self.cfg.curriculum_perf_bonus_step
            self._curriculum_progress[:] = torch.clamp(
                self._curriculum_progress,
                self.cfg.curriculum_min_progress,
                self.cfg.curriculum_max_progress,
            )
            self._perf_history.clear()

    # -------------------------------------------------------------------------
    # INTERFAZ ENV
    # -------------------------------------------------------------------------
    def set_rich_commands(self, cmds: torch.Tensor):
        if cmds.shape != (self.num_envs, 5):
            raise ValueError(f"Se esperaba {(self.num_envs, 5)} y llegó {tuple(cmds.shape)}")

        cmds = cmds.clone()

        delta = torch.clamp(cmds - self._cmd_prev, -self._max_d_cmd, self._max_d_cmd)
        next_cmd = self._cmd_prev + delta

        self._curr_cmd = next_cmd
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
        root_lin_vel_b = self.robot.data.root_lin_vel_b
        root_ang_vel_b = self.robot.data.root_ang_vel_b
        proj_gravity = self.robot.data.projected_gravity_b
        body_z = (self.robot.data.root_pos_w - self.scene.env_origins)[:, 2:3]
        cpg_clock_sin = torch.sin(self._cpg.phi)
        cpg_clock_cos = torch.cos(self._cpg.phi)

        obs = torch.cat(
            [
                root_lin_vel_b,
                root_ang_vel_b,
                proj_gravity,
                body_z,
                cpg_clock_sin,
                cpg_clock_cos,
                self._curr_cmd,
                self._prev_actions,
            ],
            dim=-1,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        runtime = self._get_curriculum_runtime()

        pos = self.robot.data.root_pos_w - self.scene.env_origins
        roll, pitch, _ = euler_xyz_from_quat(self.robot.data.root_quat_w)

        z = pos[:, 2]

        lin_vel_b = self.robot.data.root_lin_vel_b
        ang_vel_b = self.robot.data.root_ang_vel_b

        vx_b = lin_vel_b[:, 0]
        wz_b = ang_vel_b[:, 2]

        vx_cmd = self._curr_cmd[:, 0]
        wz_cmd = self._curr_cmd[:, 1]

        err_vx = vx_b - vx_cmd
        err_wz = wz_b - wz_cmd

        # Base reward: tracking + posture + height + light regularization.
        # The sharper kernels and L1 terms make forward/yaw command errors
        # materially more expensive than merely staying upright.
        r_track_vx = runtime["rew_track_vx"] * torch.exp(-25.0 * err_vx * err_vx)
        r_track_wz = runtime["rew_track_wz"] * torch.exp(-12.0 * err_wz * err_wz)
        r_track_vx_l1 = -0.75 * torch.abs(err_vx)
        r_track_wz_l1 = -0.50 * torch.abs(err_wz)

        tracking_exp = r_track_vx + r_track_wz
        tracking_l1 = r_track_vx_l1 + r_track_wz_l1
        tracking_total = tracking_exp + tracking_l1

        r_survival = torch.full_like(vx_b, self.cfg.rew_survival)

        tilt_sq = roll * roll + pitch * pitch
        r_upright = self.cfg.rew_upright * torch.exp(-4.0 * tilt_sq)

        h_lo, h_hi = runtime["height_lo"], runtime["height_hi"]
        h_mid = 0.5 * (h_lo + h_hi)
        height_err = z - h_mid
        r_height = self.cfg.rew_height_center * torch.exp(-40.0 * height_err * height_err)

        hard_fall = self._compute_hard_fall_mask(z, roll, pitch)
        r_fall = -self.cfg.rew_hard_fall * hard_fall.float()

        self._base_contact_flag = self._compute_base_contact_mask()
        self._height_band_timeout_flag = self._offband_count >= self._h_band_tol_steps

        action_delta = self.actions - self._prev_actions
        action_rate = torch.sum(action_delta * action_delta, dim=-1)
        r_action = -runtime["rew_action_rate"] * action_rate

        joint_vel_all = self.robot.data.joint_vel[:, self.all_joint_ids]
        energy_proxy = torch.mean(torch.abs(joint_vel_all), dim=-1)
        r_energy = -runtime["rew_energy"] * energy_proxy

        reward = (
            r_track_vx
            + r_track_wz
            + r_track_vx_l1
            + r_track_wz_l1
            + r_survival
            + r_upright
            + r_height
            + r_fall
            + r_action
            + r_energy
        )

        reward = torch.clamp(reward, min=-200.0, max=12.0)

        self._episode_return_buf += reward
        self.extras["tracking_total"] = tracking_total.detach()
        self.extras["tracking_exp"] = tracking_exp.detach()
        self.extras["tracking_l1"] = tracking_l1.detach()
        self.extras["log"] = {
            "Reward/track_vx": r_track_vx.mean().detach(),
            "Reward/track_wz": r_track_wz.mean().detach(),
            "Reward/track_vx_l1": r_track_vx_l1.mean().detach(),
            "Reward/track_wz_l1": r_track_wz_l1.mean().detach(),
            "Reward/survival": r_survival.mean().detach(),
            "Reward/upright": r_upright.mean().detach(),
            "Reward/height": r_height.mean().detach(),
            "Reward/fall": r_fall.mean().detach(),
            "Reward/action_rate": r_action.mean().detach(),
            "Reward/energy": r_energy.mean().detach(),
            "Metrics/abs_err_vx": torch.abs(err_vx).mean().detach(),
            "Metrics/abs_err_wz": torch.abs(err_wz).mean().detach(),
            "Metrics/base_z": z.mean().detach(),
            "Metrics/action_rate": action_rate.mean().detach(),
            "Metrics/energy_proxy": energy_proxy.mean().detach(),
        }

        abs_err_vx = torch.abs(err_vx)
        abs_err_wz = torch.abs(err_wz)

        # ---- guardar métricas para train/replay ----
        for env_id in range(min(self.num_envs, max(0, int(self.cfg.debug_env_count)))):
            dbg = self._last_debug[env_id] if isinstance(self._last_debug[env_id], dict) else {}
            dbg.update({
                "reward_total": float(reward[env_id].item()),

                "tracking_exp": float(tracking_exp[env_id].item()),
                "tracking_l1": float(tracking_l1[env_id].item()),
                "tracking_total": float(tracking_total[env_id].item()),

                "r_track_vx": float(r_track_vx[env_id].item()),
                "r_track_wz": float(r_track_wz[env_id].item()),

                "err_vx": float(err_vx[env_id].item()),
                "err_wz": float(err_wz[env_id].item()),
                "abs_err_vx": float(abs_err_vx[env_id].item()),
                "abs_err_wz": float(abs_err_wz[env_id].item()),

                "base_z": float(z[env_id].item()),
                "roll": float(roll[env_id].item()),
                "pitch": float(pitch[env_id].item()),
            })
            self._last_debug[env_id] = dbg

        self._prev_actions[:] = self.actions
        self._prev_prev_joint_targets[:] = self._prev_joint_targets
        self._prev_joint_targets[:] = self._joint_targets
        self._prev_x[:] = pos[:, 0]

        return reward
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        runtime = self._get_curriculum_runtime()

        pos = self.robot.data.root_pos_w - self.scene.env_origins
        roll, pitch, _ = euler_xyz_from_quat(self.robot.data.root_quat_w)
        y = pos[:, 1]
        z = pos[:, 2]

        base_contact = self._compute_base_contact_mask()
        too_low = z < self.cfg.base_height_min
        bad_orientation = (torch.abs(roll) > runtime["roll_limit"]) | (torch.abs(pitch) > runtime["pitch_limit"])
        too_lateral = torch.abs(y) > runtime["max_lateral"]

        h_lo, h_hi = runtime["height_lo"], runtime["height_hi"]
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

                self._prev_prev_joint_targets[env_id, hip_j] = joint_pos[local_i, hip_j]
                self._prev_prev_joint_targets[env_id, knee_j] = joint_pos[local_i, knee_j]
                self._prev_prev_joint_targets[env_id, ankle_j] = joint_pos[local_i, ankle_j]

        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids_t)
        self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids_t)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids_t)

        finished_returns = self._episode_return_buf[env_ids_t].detach().cpu().tolist()
        self._perf_history.extend(float(x) for x in finished_returns)
        self._episode_return_buf[env_ids_t] = 0.0

        self._advance_curriculum_on_reset(env_ids_t)
        self._maybe_advance_curriculum_from_performance()

        self._curr_cmd[env_ids_t] = self._cmd_default
        self._cmd_prev[env_ids_t] = self._cmd_default
        self._prev_actions[env_ids_t] = 0.0
        self._offband_count[env_ids_t] = 0
        self._base_contact_flag[env_ids_t] = False
        self._height_band_timeout_flag[env_ids_t] = False
        self._cpg.reset(env_ids_t)

    def _resample_commands_if_needed(self):
        resample_mask = (self.episode_length_buf % self._command_resample_steps) == 0
        if not torch.any(resample_mask):
            return

        env_ids = torch.nonzero(resample_mask, as_tuple=False).squeeze(-1)
        n = env_ids.numel()

        if self.cfg.use_curriculum:
            bucket = self._sample_curriculum_bucket(env_ids)
            ranges = self._get_bucket_command_ranges(bucket)
        else:
            bucket = torch.full((n,), 2, dtype=torch.long, device=self.device)
            ranges = {
                "vx_max": torch.full((n,), 0.60, device=self.device),
                "wz_max": torch.full((n,), 0.60, device=self.device),
                "step_h_min": torch.full((n,), 0.22, device=self.device),
                "step_h_max": torch.full((n,), 0.34, device=self.device),
                "step_l_min": torch.full((n,), 0.24, device=self.device),
                "step_l_max": torch.full((n,), 0.38, device=self.device),
                "clr_min": torch.full((n,), 0.04, device=self.device),
                "clr_max": torch.full((n,), 0.10, device=self.device),
            }

        vx_max = ranges["vx_max"]
        wz_max = ranges["wz_max"]
        step_h_min = ranges["step_h_min"]
        step_h_max = ranges["step_h_max"]
        step_l_min = ranges["step_l_min"]
        step_l_max = ranges["step_l_max"]
        clr_min = ranges["clr_min"]
        clr_max = ranges["clr_max"]

        new_cmd = torch.zeros((n, 5), dtype=torch.float32, device=self.device)
        new_cmd[:, 0] = torch.rand(n, device=self.device) * vx_max
        new_cmd[:, 1] = (torch.rand(n, device=self.device) * 2.0 - 1.0) * wz_max
        new_cmd[:, 2] = step_h_min + torch.rand(n, device=self.device) * (step_h_max - step_h_min)
        new_cmd[:, 3] = step_l_min + torch.rand(n, device=self.device) * (step_l_max - step_l_min)
        new_cmd[:, 4] = clr_min + torch.rand(n, device=self.device) * (clr_max - clr_min)

        delta = torch.clamp(new_cmd - self._cmd_prev[env_ids], -self._max_d_cmd, self._max_d_cmd)
        next_cmd = self._cmd_prev[env_ids] + delta

        self._curr_cmd[env_ids] = next_cmd
        self._cmd_prev[env_ids] = self._curr_cmd[env_ids].clone()

        bucket_name = {0: "easy", 1: "medium", 2: "hard"}
        for local_i, env_id in enumerate(env_ids.tolist()):
            if env_id < max(0, int(self.cfg.debug_env_count)):
                self._last_debug[env_id]["curriculum_bucket"] = bucket_name[int(bucket[local_i].item())]

    def _compute_joint_targets_from_cpg(self, rich_cmds: torch.Tensor, low_actions: torch.Tensor):
        self._joint_targets[:] = self._prev_joint_targets

        out = self._adapter.map(rich_cmds, low_actions)
        x, y = self._cpg.step(
            freq_hz=out["freq_hz"],
            dphi_bias=out["dphi"],
            dk=out["dk"],
        )

        for env_id in range(self.num_envs):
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

            if env_id < max(0, int(self.cfg.debug_env_count)):
                debug_prev = self._last_debug[env_id] if isinstance(self._last_debug[env_id], dict) else {}
                self._last_debug[env_id] = {
                    "vx_cmd": float(rich_cmds[env_id, 0].item()),
                    "wz_cmd": float(rich_cmds[env_id, 1].item()),
                    "step_h": float(rich_cmds[env_id, 2].item()),
                    "step_l": float(rich_cmds[env_id, 3].item()),
                    "clearance": float(rich_cmds[env_id, 4].item()),
                    "freq_hz": float(out["freq_hz"][env_id].item()),
                    "vx_meas": float(self.robot.data.root_lin_vel_b[env_id, 0].item()),
                    "wz_meas": float(self.robot.data.root_ang_vel_b[env_id, 2].item()),
                    "curriculum": float(self._curriculum_progress[env_id].item()),
                    "curriculum_bucket": debug_prev.get("curriculum_bucket", "n/a"),
                    "a0": float(low_actions[env_id, 0].item()),
                    "a1": float(low_actions[env_id, 1].item()),
                    "a2": float(low_actions[env_id, 2].item()),
                    "a3": float(low_actions[env_id, 3].item()),
                }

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
        runtime = self._get_curriculum_runtime()
        base_contact = self._compute_base_contact_mask()
        too_low = z < self.cfg.base_height_min
        bad_orientation = (torch.abs(roll) > runtime["roll_limit"]) | (torch.abs(pitch) > runtime["pitch_limit"])
        return base_contact | too_low | bad_orientation

    def get_debug_row(self, env_id: int = 0) -> dict:
        return self._last_debug[env_id]
