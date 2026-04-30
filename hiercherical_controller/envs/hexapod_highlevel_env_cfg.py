# -*- coding: utf-8 -*-
from __future__ import annotations

from isaaclab.utils import configclass

from .hexapod_lowlevel_6phase_env_cfg import HexapodLowLevel6PhaseEnvCfg


@configclass
class HexapodHighLevelEnvCfg(HexapodLowLevel6PhaseEnvCfg):
    # high-level action:
    # [vx_cmd, wz_cmd, step_height, step_length, clearance]
    action_space: int = 5

    # frozen low-level policy interface
    lowlevel_observation_space: int = 37
    lowlevel_action_space: int = 10

    # z_vae(32) + base_lin_vel(3) + base_ang_vel(3) + roll_pitch(2)
    # + contacts(6) + goal_local_xy(2) + goal_dist,sin_h,cos_h(3)
    observation_space: int = 51

    # high-level timing
    high_decimation: int = 10

    # success
    goal_radius: float = 0.25

    # reward high-level
    rew_goal_progress: float = 4.0
    rew_goal_heading: float = 0.5
    rew_vel_to_goal: float = 1.0
    rew_goal_reached: float = 20.0
    rew_body_collision: float = 3.0
    rew_fall: float = 10.0
    rew_slip: float = 0.2

    # terrain patch
    terrain_patch_dim: int = 64
    vae_latent_dim: int = 32

    # default goal
    default_goal = (4.0, 0.0, 0.0)
