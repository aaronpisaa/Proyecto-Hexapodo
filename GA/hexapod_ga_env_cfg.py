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
class HexapodGASceneCfg(InteractiveSceneCfg):
    num_envs: int = 32
    env_spacing: float = 3.0
    replicate_physics: bool = True

    # Idealmente HEXAPOD_CFG debe tener activate_contact_sensors=True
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
class HexapodGAEnvCfg(DirectRLEnvCfg):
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

    scene: HexapodGASceneCfg = HexapodGASceneCfg(num_envs=32, env_spacing=3.0)

    decimation = 4
    episode_length_s = 20.0

    # acción externa: [g, tau, lift]
    action_space = 3

    # 18 pos + 18 vel + 3 lin vel b + 3 ang vel b + 3 gravity proj +
    # 13 genome + 1 body_z + 2 roll_pitch = 61
    observation_space = 61
    state_space = 0

    robot_name: str = "robot"
    base_body_name: str = "base_link"

    # REEMPLAZAR por los nombres reales de tus joints
    leg_joint_names: dict = {
        1: ("base1", "shoulder1", "elbow1"),
        2: ("base2", "shoulder2", "elbow2"),
        3: ("base3", "shoulder3", "elbow3"),
        4: ("base4", "shoulder4", "elbow4"),
        5: ("base5", "shoulder5", "elbow5"),
        6: ("base6", "shoulder6", "elbow6"),
    }

    # Trípodes corregidos para geometría radial
    tripod_A = (1, 4, 5)
    tripod_B = (2, 6, 3)

    success_radius: float = 0.50
    max_lateral: float = 1.50

    roll_limit: float = math.pi / 3.0
    pitch_limit: float = math.pi / 3.0

    # respaldo por altura
    base_height_min: float = 0.08 # 0.08

    # contacto torso-suelo
    terminate_on_base_contact: bool = True
    base_contact_force_threshold: float = 5.0

    # banda saludable
    base_height_band = (0.11, 0.30)
    base_height_band_timeout_s: float = 1.0

    # reward
    rew_forward: float = 10.0
    rew_tilt: float = 0.5
    rew_lateral: float = 0.10
    rew_height_band: float = 1.5
    rew_hard_fall: float = 100.0

    # goal / cmd
    default_goal = (5.0, 0.0, 0.0)
    default_command = (0.5, 0.0, 0.25)

    # control
    max_joint_step: float = 0.5
    omega_cap: float = 4.0

    kp: float = 0.3
    kd: float = 0.6
    max_force: float = 20.0

    ema_beta: float = 1
    max_d_cmd = (0.03, 0.05, 0.04)
    
    # spawn pose
    spawn_x: float = 0.0
    spawn_y: float = 0.0
    spawn_z: float = 0.15

    # warm pose
    warm_hip0: float = 0.0
    warm_knee0: float = -0.45
    warm_ankle0: float = -1.7
    warm_hip_spread: float = 0.0