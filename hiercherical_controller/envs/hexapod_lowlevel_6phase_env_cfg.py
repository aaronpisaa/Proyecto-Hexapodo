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
    env_spacing: float = 3.0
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

    # low-level PPO actions:
    # [d_freq, d_step_len, d_step_h, d_k, dphi_1, dphi_2, dphi_3, dphi_4, dphi_5, dphi_6]
    action_space: int = 10

    # 18 pos + 18 vel + 3 lin vel b + 3 ang vel b + 3 gravity proj +
    # 1 body_z + 2 roll_pitch + 6 rich command = 54
    observation_space: int = 54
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

    # orden de patas del CPG6:
    # 0 LF -> leg 1
    # 1 LM -> leg 2
    # 2 LH -> leg 3
    # 3 RF -> leg 4
    # 4 RM -> leg 5
    # 5 RH -> leg 6
    leg_order = (1, 2, 3, 4, 5, 6)

    # comandos ricos del high-level
    # [vx_cmd, wz_cmd, step_height, step_length, clearance, gait_mix]
    command_resample_s: float = 2.0
    max_d_cmd_rich = (0.10, 0.15, 0.12, 0.12, 0.12, 0.12)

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

    # tracking principal
    rew_track_vx: float = 3.5
    rew_track_wz: float = 1.0

    # vivir / postura
    rew_survival: float = 0.30
    rew_upright: float = 1.00
    rew_tilt: float = 1.40

    # altura
    rew_height_band: float = 0.60          # castigo por salir de la banda
    rew_height_band_bonus: float = 0.50    # bonus por estar dentro
    rew_height_center: float = 0.20        # bonus extra por estar cerca del centro

    # estabilidad
    rew_lateral_vel: float = 0.30
    rew_yaw_rate_error: float = 0.20
    rew_roll_pitch_rate: float = 0.20

    # suavidad
    rew_action_rate: float = 0.05
    rew_joint_smooth: float = 0.04
    rew_joint_acc: float = 0.02

    # eventos duros
    rew_base_contact: float = 20.0
    rew_out_of_band_timeout: float = 10.0
    rew_hard_fall: float = 150.0

    # control / limits
    max_joint_step: float = 0.5
    omega_cap: float = 10.0

    kp: float = 0.3
    kd: float = 0.6
    max_force: float = 20.0

    ema_beta: float = 1.0

    # spawn pose
    spawn_x: float = 0.0
    spawn_y: float = 0.0
    spawn_z: float = 0.15

    # warm pose
    warm_hip0: float = 0.0
    warm_knee0: float = -0.45
    warm_ankle0: float = -1.7
    warm_hip_spread: float = 0.0

    # rich command default
    default_rich_command = (0.35, 0.0, 0.35, 0.45, 0.0, -0.5)