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

        # [vx_cmd, wz_cmd, step_h, step_l, clearance, gait_id, gait_mix]
        self._cmd_default = torch.tensor(
            [0.20, 0.0, 0.28, 0.32, 0.06, 1.0, 0.0],
            dtype=torch.float32,
            device=self.device,
        )
        self._curr_cmd = self._cmd_default.repeat(self.num_envs, 1).clone()
        self._cmd_prev = self._curr_cmd.clone()
        self._max_d_cmd = torch.tensor(self.cfg.max_d_cmd_rich, dtype=torch.float32, device=self.device).view(1, 7)

        self._prev_gait_id = torch.round(self._curr_cmd[:, 5]).clone()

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
        gait_mix_abs = torch.empty(n, dtype=torch.float32, device=device)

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
        gait_mix_abs[easy] = self.cfg.curriculum_gait_mix_abs_easy

        vx_max[medium] = self.cfg.curriculum_vx_max_medium
        wz_max[medium] = self.cfg.curriculum_wz_max_medium
        step_h_min[medium] = self.cfg.curriculum_step_h_min_medium
        step_h_max[medium] = self.cfg.curriculum_step_h_max_medium
        step_l_min[medium] = self.cfg.curriculum_step_l_min_medium
        step_l_max[medium] = self.cfg.curriculum_step_l_max_medium
        clr_min[medium] = self.cfg.curriculum_clearance_min_medium
        clr_max[medium] = self.cfg.curriculum_clearance_max_medium
        gait_mix_abs[medium] = self.cfg.curriculum_gait_mix_abs_medium

        vx_max[hard] = self.cfg.curriculum_vx_max_hard
        wz_max[hard] = self.cfg.curriculum_wz_max_hard
        step_h_min[hard] = self.cfg.curriculum_step_h_min_hard
        step_h_max[hard] = self.cfg.curriculum_step_h_max_hard
        step_l_min[hard] = self.cfg.curriculum_step_l_min_hard
        step_l_max[hard] = self.cfg.curriculum_step_l_max_hard
        clr_min[hard] = self.cfg.curriculum_clearance_min_hard
        clr_max[hard] = self.cfg.curriculum_clearance_max_hard
        gait_mix_abs[hard] = self.cfg.curriculum_gait_mix_abs_hard

        return {
            "vx_max": vx_max,
            "wz_max": wz_max,
            "step_h_min": step_h_min,
            "step_h_max": step_h_max,
            "step_l_min": step_l_min,
            "step_l_max": step_l_max,
            "clr_min": clr_min,
            "clr_max": clr_max,
            "gait_mix_abs": gait_mix_abs,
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

    def _sample_gait_id_with_curriculum(self, env_ids: torch.Tensor, bucket: torch.Tensor) -> torch.Tensor:
        p = self._curriculum_progress_per_env(env_ids)
        n = env_ids.numel()

        gait_id = torch.ones(n, dtype=torch.float32, device=self.device)  # ripple default

        easy = bucket == 0
        medium = bucket == 1
        hard = bucket == 2

        if torch.any(easy):
            idx = torch.where(easy)[0]
            gait_id[idx] = 1.0

        if torch.any(medium):
            idx = torch.where(medium)[0]
            allow_tripod = p[idx] >= self.cfg.curriculum_tripod_enable_at
            gait_id[idx] = 1.0
            if torch.any(allow_tripod):
                idx2 = idx[allow_tripod]
                pick = torch.randint(low=0, high=2, size=(idx2.numel(),), device=self.device)
                gait_id[idx2] = pick.float()

        if torch.any(hard):
            idx = torch.where(hard)[0]
            allow_wave = p[idx] >= self.cfg.curriculum_wave_enable_at
            gait_id[idx] = 1.0
            if torch.any(allow_wave):
                idx2 = idx[allow_wave]
                gait_id[idx2] = torch.randint(low=0, high=3, size=(idx2.numel(),), device=self.device).float()
            if torch.any(~allow_wave):
                idx2 = idx[~allow_wave]
                pick = torch.randint(low=0, high=2, size=(idx2.numel(),), device=self.device)
                gait_id[idx2] = pick.float()

        return gait_id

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
        if cmds.shape != (self.num_envs, 7):
            raise ValueError(f"Se esperaba {(self.num_envs, 7)} y llegó {tuple(cmds.shape)}")

        cmds = cmds.clone()
        cmds[:, 5] = torch.clamp(torch.round(cmds[:, 5]), 0.0, 2.0)

        delta = torch.clamp(cmds - self._cmd_prev, -self._max_d_cmd, self._max_d_cmd)
        next_cmd = self._cmd_prev + delta
        next_cmd[:, 5] = cmds[:, 5]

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
        joint_pos = self.robot.data.joint_pos[:, self.all_joint_ids]
        joint_vel = self.robot.data.joint_vel[:, self.all_joint_ids]
        root_lin_vel_b = self.robot.data.root_lin_vel_b
        root_ang_vel_b = self.robot.data.root_ang_vel_b
        proj_gravity = self.robot.data.projected_gravity_b
        roll, pitch, _ = euler_xyz_from_quat(self.robot.data.root_quat_w)
        roll_pitch = torch.stack([roll, pitch], dim=-1)
        body_z = (self.robot.data.root_pos_w - self.scene.env_origins)[:, 2:3]

        vx_err = (self._curr_cmd[:, 0] - root_lin_vel_b[:, 0]).unsqueeze(-1)
        wz_err = (self._curr_cmd[:, 1] - root_ang_vel_b[:, 2]).unsqueeze(-1)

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
                self._prev_actions,
                vx_err,
                wz_err,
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
        vy_b = lin_vel_b[:, 1]
        wz_b = ang_vel_b[:, 2]
        wx_b = ang_vel_b[:, 0]
        wy_b = ang_vel_b[:, 1]

        vx_cmd = self._curr_cmd[:, 0]
        wz_cmd = self._curr_cmd[:, 1]
        gait_id = torch.clamp(torch.round(self._curr_cmd[:, 5]), 0.0, 2.0)

        err_vx = vx_b - vx_cmd
        err_wz = wz_b - wz_cmd

        # tracking puro y más agresivo
        r_track_vx = runtime["rew_track_vx"] * torch.exp(-8.0 * err_vx * err_vx)
        r_track_wz = runtime["rew_track_wz"] * torch.exp(-6.0 * err_wz * err_wz)

        # castigo explícito de error
        r_track_vx_l1 = -0.75 * torch.abs(err_vx)
        r_track_wz_l1 = -0.50 * torch.abs(err_wz)

        # tracking agregados
        tracking_exp = r_track_vx + r_track_wz
        tracking_l1 = r_track_vx_l1 + r_track_wz_l1
        tracking_total = tracking_exp + tracking_l1

        r_survival = torch.full_like(vx_b, self.cfg.rew_survival)

        tilt_sq = roll * roll + pitch * pitch
        r_tilt = -self.cfg.rew_tilt * tilt_sq
        r_upright = self.cfg.rew_upright * torch.exp(-4.0 * tilt_sq)

        r_lat = -self.cfg.rew_lateral_vel * (vy_b * vy_b)
        r_yaw_err = -self.cfg.rew_yaw_rate_error * (err_wz * err_wz)

        roll_pitch_rate_sq = wx_b * wx_b + wy_b * wy_b
        r_ang_stab = -self.cfg.rew_roll_pitch_rate * roll_pitch_rate_sq

        body_slip = vy_b * vy_b + 0.25 * roll_pitch_rate_sq
        r_body_slip = -self.cfg.rew_body_slip * body_slip

        h_lo, h_hi = runtime["height_lo"], runtime["height_hi"]
        under = torch.clamp(h_lo - z, min=0.0)
        over = torch.clamp(z - h_hi, min=0.0)

        r_z_penalty = -self.cfg.rew_height_band * (under + over)

        in_band = ((z >= h_lo) & (z <= h_hi)).float()
        r_z_bonus = self.cfg.rew_height_band_bonus * in_band

        h_mid = 0.5 * (h_lo + h_hi)
        h_half = max(0.5 * (h_hi - h_lo), 1e-6)
        z_centered = 1.0 - torch.clamp(torch.abs(z - h_mid) / h_half, 0.0, 1.0)
        r_z_center = self.cfg.rew_height_center * z_centered * in_band

        hard_fall = self._compute_hard_fall_mask(z, roll, pitch)
        r_hard = -self.cfg.rew_hard_fall * hard_fall.float()

        self._base_contact_flag = self._compute_base_contact_mask()
        r_base_contact = -self.cfg.rew_base_contact * self._base_contact_flag.float()

        self._height_band_timeout_flag = self._offband_count >= self._h_band_tol_steps
        r_oob_timeout = -self.cfg.rew_out_of_band_timeout * self._height_band_timeout_flag.float()

        action_delta = self.actions - self._prev_actions
        action_rate = torch.sum(action_delta * action_delta, dim=-1)
        r_action = -runtime["rew_action_rate"] * action_rate

        joint_delta = self._joint_targets - self._prev_joint_targets
        joint_smooth = torch.mean(joint_delta * joint_delta, dim=-1)
        r_joint = -runtime["rew_joint_smooth"] * joint_smooth

        joint_acc = self._joint_targets - 2.0 * self._prev_joint_targets + self._prev_prev_joint_targets
        joint_acc_pen = torch.mean(joint_acc * joint_acc, dim=-1)
        r_joint_acc = -runtime["rew_joint_acc"] * joint_acc_pen

        joint_vel_all = self.robot.data.joint_vel[:, self.all_joint_ids]
        joint_targets_all = self._joint_targets[:, self.all_joint_ids]
        energy_proxy = torch.mean(torch.abs(joint_vel_all) * torch.abs(joint_targets_all), dim=-1)
        r_energy = -runtime["rew_energy"] * energy_proxy

        gait_switch = torch.abs(gait_id - self._prev_gait_id)
        r_gait_switch = -self.cfg.rew_gait_switch_penalty * (gait_switch > 0.5).float()

        tripod = (gait_id == 0.0).float()
        ripple = (gait_id == 1.0).float()
        wave = (gait_id == 2.0).float()

        tripod_bonus = tripod * self.cfg.rew_tripod_speed_bonus * torch.clamp(vx_b, min=0.0)
        ripple_bonus = ripple * self.cfg.rew_ripple_smooth_bonus * torch.exp(-3.0 * action_rate)
        wave_bonus = wave * self.cfg.rew_wave_stability_bonus * torch.exp(-4.0 * tilt_sq)

        reward = (
            r_track_vx
            + r_track_wz
            + r_track_vx_l1
            + r_track_wz_l1
            + r_survival
            + r_upright
            + r_z_bonus
            + r_z_center
            + r_tilt
            + r_lat
            + r_yaw_err
            + r_ang_stab
            + r_body_slip
            + r_z_penalty
            + r_hard
            + r_base_contact
            + r_oob_timeout
            + r_action
            + r_joint
            + r_joint_acc
            + r_energy
            + r_gait_switch
            + tripod_bonus
            + ripple_bonus
            + wave_bonus
        )

        reward = torch.clamp(reward, min=-200.0, max=12.0)

        self._episode_return_buf += reward

        abs_err_vx = torch.abs(err_vx)
        abs_err_wz = torch.abs(err_wz)

        # ---- guardar métricas para train/replay ----
        for env_id in range(self.num_envs):
            dbg = self._last_debug[env_id] if isinstance(self._last_debug[env_id], dict) else {}
            dbg.update({
                "reward_total": float(reward[env_id].item()),

                "tracking_exp": float(tracking_exp[env_id].item()),
                "tracking_l1": float(tracking_l1[env_id].item()),
                "tracking_total": float(tracking_total[env_id].item()),

                "r_track_vx": float(r_track_vx[env_id].item()),
                "r_track_wz": float(r_track_wz[env_id].item()),
                "r_track_vx_l1": float(r_track_vx_l1[env_id].item()),
                "r_track_wz_l1": float(r_track_wz_l1[env_id].item()),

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
        self._prev_gait_id[:] = gait_id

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
        self._prev_gait_id[env_ids_t] = torch.round(self._cmd_default[5])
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
                "gait_mix_abs": torch.full((n,), 0.20, device=self.device),
            }

        vx_max = ranges["vx_max"]
        wz_max = ranges["wz_max"]
        step_h_min = ranges["step_h_min"]
        step_h_max = ranges["step_h_max"]
        step_l_min = ranges["step_l_min"]
        step_l_max = ranges["step_l_max"]
        clr_min = ranges["clr_min"]
        clr_max = ranges["clr_max"]
        gait_mix_abs = ranges["gait_mix_abs"]

        new_cmd = torch.zeros((n, 7), dtype=torch.float32, device=self.device)
        new_cmd[:, 0] = torch.rand(n, device=self.device) * vx_max
        new_cmd[:, 1] = (torch.rand(n, device=self.device) * 2.0 - 1.0) * wz_max
        new_cmd[:, 2] = step_h_min + torch.rand(n, device=self.device) * (step_h_max - step_h_min)
        new_cmd[:, 3] = step_l_min + torch.rand(n, device=self.device) * (step_l_max - step_l_min)
        new_cmd[:, 4] = clr_min + torch.rand(n, device=self.device) * (clr_max - clr_min)

        new_cmd[:, 5] = self._sample_gait_id_with_curriculum(env_ids, bucket)
        new_cmd[:, 6] = (torch.rand(n, device=self.device) * 2.0 - 1.0) * gait_mix_abs

        delta = torch.clamp(new_cmd - self._cmd_prev[env_ids], -self._max_d_cmd, self._max_d_cmd)
        next_cmd = self._cmd_prev[env_ids] + delta
        next_cmd[:, 5] = new_cmd[:, 5]

        self._curr_cmd[env_ids] = next_cmd
        self._cmd_prev[env_ids] = self._curr_cmd[env_ids].clone()

        bucket_name = {0: "easy", 1: "medium", 2: "hard"}
        for local_i, env_id in enumerate(env_ids.tolist()):
            self._last_debug[env_id]["curriculum_bucket"] = bucket_name[int(bucket[local_i].item())]

    def _compute_joint_targets_from_cpg(self, rich_cmds: torch.Tensor, low_actions: torch.Tensor):
        self._joint_targets[:] = self._prev_joint_targets

        out = self._adapter.map(rich_cmds, low_actions)
        x, y = self._cpg.step(
            freq_hz=out["freq_hz"],
            gait_id=out["gait_id"],
            gait_mix=out["gait_mix"],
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

            debug_prev = self._last_debug[env_id] if isinstance(self._last_debug[env_id], dict) else {}
            self._last_debug[env_id] = {
                "vx_cmd": float(rich_cmds[env_id, 0].item()),
                "wz_cmd": float(rich_cmds[env_id, 1].item()),
                "step_h": float(rich_cmds[env_id, 2].item()),
                "step_l": float(rich_cmds[env_id, 3].item()),
                "clearance": float(rich_cmds[env_id, 4].item()),
                "gait_id": int(torch.round(rich_cmds[env_id, 5]).item()),
                "gait_mix": float(rich_cmds[env_id, 6].item()),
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