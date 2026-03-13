#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import math
import os
import sys

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hexapod_cfg import HEXAPOD_CFG


@configclass
class HexapodLowLevel6PhaseSceneCfg(InteractiveSceneCfg):
    num_envs: int = 32
    env_spacing: float = 6.0
    replicate_physics: bool = True

    robot: ArticulationCfg = HEXAPOD_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
    )

    base_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/m6/base_link",
        update_period=0.0,
        history_length=6,
        debug_vis=False,
    )


@configclass
class HexapodLowLevel6PhaseEnvCfg(DirectRLEnvCfg):
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 240.0,
        render_interval=4,
        gravity=(0.0, 0.0, -9.81),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )

    scene: HexapodLowLevel6PhaseSceneCfg = HexapodLowLevel6PhaseSceneCfg(
        num_envs=32,
        env_spacing=5.0,
    )

    decimation: int = 4
    episode_length_s: float = 20.0

    # PPO low-level residual actions:
    # [d_freq, d_step_len, d_step_h, d_k, dphi_1, dphi_2, dphi_3, dphi_4, dphi_5, dphi_6]
    action_space: int = 10

    # 18 pos + 18 vel + 3 lin vel b + 3 ang vel b + 3 gravity proj +
    # 1 body_z + 2 roll_pitch + 7 rich command + 10 prev_actions + 2 tracking errors = 67
    observation_space: int = 67
    state_space: int = 0

    robot_name: str = "robot"
    base_body_name: str = "base_link"

    leg_joint_names: dict = {
        1: ("base1", "shoulder1", "elbow1"),
        2: ("base2", "shoulder2", "elbow2"),
        3: ("base3", "shoulder3", "elbow3"),
        4: ("base4", "shoulder4", "elbow4"),
        5: ("base5", "shoulder5", "elbow5"),
        6: ("base6", "shoulder6", "elbow6"),
    }

    leg_order = (1, 2, 3, 4, 5, 6)

    # rich command:
    # [vx_cmd, wz_cmd, step_height, step_length, clearance, gait_id, gait_mix]
    command_resample_s: float = 4.0
    max_d_cmd_rich = (0.10, 0.15, 0.08, 0.08, 0.04, 1.00, 0.10)

    max_lateral: float = 1.50
    roll_limit: float = math.pi / 3.0
    pitch_limit: float = math.pi / 3.0
    base_height_min: float = 0.08

    terminate_on_base_contact: bool = True
    base_contact_force_threshold: float = 5.0

    base_height_band = (0.11, 0.30)
    base_height_band_timeout_s: float = 1.0

    # -------------------------------------------------------------------------
    # REWARD
    # -------------------------------------------------------------------------



    rew_track_vx: float = 5.5
    rew_track_wz: float = 3.0
    rew_forward_progress: float = 0.0

    rew_survival: float = 0.10
    rew_upright: float = 1.10
    rew_tilt: float = 1.60
    rew_lateral_vel: float = 0.40
    rew_yaw_rate_error: float = 0.60
    rew_roll_pitch_rate: float = 0.30
    rew_body_slip: float = 0.20

    rew_height_band: float = 0.80
    rew_height_band_bonus: float = 0.60
    rew_height_center: float = 0.25

    rew_action_rate: float = 0.06
    rew_joint_smooth: float = 0.05
    rew_joint_acc: float = 0.02
    rew_energy_proxy: float = 0.02
    rew_gait_switch_penalty: float = 0.30

    rew_tripod_speed_bonus: float = 0.00
    rew_ripple_smooth_bonus: float = 0.10
    rew_wave_stability_bonus: float = 0.00

    rew_base_contact: float = 20.0
    rew_out_of_band_timeout: float = 10.0
    rew_hard_fall: float = 150.0

    max_joint_step: float = 0.5
    omega_cap: float = 10.0

    kp: float = 0.3
    kd: float = 0.6
    max_force: float = 20.0

    ema_beta: float = 1.0

    spawn_x: float = 0.0
    spawn_y: float = 0.0
    spawn_z: float = 0.15

    warm_hip0: float = 0.0
    warm_knee0: float = -0.45
    warm_ankle0: float = -1.7
    warm_hip_spread: float = 0.0

    # default rich command
    default_rich_command = (0.20, 0.0, 0.28, 0.32, 0.06, 1.0, 0.0)

    # -------------------------------------------------------------------------
    # CURRICULUM
    # -------------------------------------------------------------------------



    use_curriculum: bool = True
    curriculum_initial_progress: float = 0.0
    curriculum_delta_per_env_reset: float = 0.00035
    curriculum_min_progress: float = 0.0
    curriculum_max_progress: float = 1.0

    curriculum_use_perf_gate: bool = True
    curriculum_perf_window: int = 200
    curriculum_perf_threshold: float = 7200.0
    curriculum_perf_bonus_step: float = 0.02

    curriculum_easy_weight_start: float = 0.85
    curriculum_easy_weight_end: float = 0.20

    curriculum_medium_weight_start: float = 0.15
    curriculum_medium_weight_mid: float = 0.55
    curriculum_medium_weight_end: float = 0.30

    curriculum_hard_weight_start: float = 0.00
    curriculum_hard_weight_end: float = 0.50

    # ---------------- EASY ----------------
    curriculum_vx_max_easy: float = 0.20
    curriculum_wz_max_easy: float = 0.08
    curriculum_step_h_min_easy: float = 0.26
    curriculum_step_h_max_easy: float = 0.30
    curriculum_step_l_min_easy: float = 0.28
    curriculum_step_l_max_easy: float = 0.34
    curriculum_clearance_min_easy: float = 0.05
    curriculum_clearance_max_easy: float = 0.08
    curriculum_gait_mix_abs_easy: float = 0.00

    # ---------------- MEDIUM ----------------
    curriculum_vx_max_medium: float = 0.40
    curriculum_wz_max_medium: float = 0.25
    curriculum_step_h_min_medium: float = 0.24
    curriculum_step_h_max_medium: float = 0.34
    curriculum_step_l_min_medium: float = 0.26
    curriculum_step_l_max_medium: float = 0.38
    curriculum_clearance_min_medium: float = 0.04
    curriculum_clearance_max_medium: float = 0.10
    curriculum_gait_mix_abs_medium: float = 0.15

    # ---------------- HARD ----------------
    curriculum_vx_max_hard: float = 0.70
    curriculum_wz_max_hard: float = 0.70
    curriculum_step_h_min_hard: float = 0.20
    curriculum_step_h_max_hard: float = 0.45
    curriculum_step_l_min_hard: float = 0.22
    curriculum_step_l_max_hard: float = 0.55
    curriculum_clearance_min_hard: float = 0.03
    curriculum_clearance_max_hard: float = 0.16
    curriculum_gait_mix_abs_hard: float = 0.40

    curriculum_tripod_enable_at: float = 0.70
    curriculum_wave_enable_at: float = 0.95

    curriculum_height_band_easy = (0.10, 0.34)
    curriculum_height_band_hard = (0.11, 0.30)

    curriculum_max_lateral_easy: float = 2.0
    curriculum_max_lateral_hard: float = 1.5

    curriculum_roll_limit_easy: float = math.pi / 2.6
    curriculum_roll_limit_hard: float = math.pi / 3.0

    curriculum_pitch_limit_easy: float = math.pi / 2.6
    curriculum_pitch_limit_hard: float = math.pi / 3.0

    curriculum_rew_track_vx_easy: float = 6.0
    curriculum_rew_track_vx_hard: float = 5.5

    curriculum_rew_track_wz_easy: float = 1.2
    curriculum_rew_track_wz_hard: float = 2.2

    curriculum_rew_action_rate_easy: float = 0.03
    curriculum_rew_action_rate_hard: float = 0.06

    curriculum_rew_joint_smooth_easy: float = 0.03
    curriculum_rew_joint_smooth_hard: float = 0.05

    curriculum_rew_joint_acc_easy: float = 0.01
    curriculum_rew_joint_acc_hard: float = 0.02

    curriculum_rew_energy_easy: float = 0.01
    curriculum_rew_energy_hard: float = 0.02