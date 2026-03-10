# -*- coding: utf-8 -*-
from __future__ import annotations

from hexapod_ga_env_cfg import HexapodGAEnvCfg


class HexapodLowLevelRichEnvCfg(HexapodGAEnvCfg):
    action_space = 5
    observation_space = 54
    state_space = 0

    episode_length_s = 20.0
    command_resample_s = 2.0

    max_d_cmd_rich = [0.10, 0.15, 0.12, 0.12, 0.12, 0.12]
    max_d_low_action = [0.12, 0.12, 0.12, 0.12, 0.12]

    low_residual_scales = {
        "d_omega": 0.50,
        "d_a1": 0.22,
        "d_a2": 0.22,
        "d_phi": 0.35,
        "d_balance": 0.25,
    }

    rew_track_vx = 2.5
    rew_track_wz = 1.5
    rew_tilt = 0.6
    rew_lateral = 0.3
    rew_height_band = 0.5
    rew_hard_fall = 10.0
    rew_action_rate = 0.02
    rew_joint_smooth = 0.01

    debug_print_env = 0