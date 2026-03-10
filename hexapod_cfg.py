#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg

from pathlib import Path

PROJECT_ROOT = next(
    p for p in [Path(__file__).resolve(), *Path(__file__).resolve().parents]
    if p.name == "fusion_hexapod"
)

HEXAPOD_USD_PATH = PROJECT_ROOT / "CustomHexapod" / "hexapod_camera.usd"
HEXAPOD_CFG = ArticulationCfg(
    prim_path="/World/Hexapod",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(HEXAPOD_USD_PATH),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,   # debug pose
            max_depenetration_velocity=0.5,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=12,
            solver_velocity_iteration_count=2,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.4),
        joint_pos={
            "base1": -0.075,
            "base2": -0.075,
            "base3": -0.075,
            "base4": -0.075,
            "base5": -0.075,
            "base6": -0.075,

            "shoulder1": -0.291,
            "shoulder2": -0.291,
            "shoulder3": -0.291,
            "shoulder4": -0.291,
            "shoulder5": -0.291,
            "shoulder6": -0.291,

            "elbow1": -1.372,
            "elbow2": -1.372,
            "elbow3": -1.372,
            "elbow4": -1.372,
            "elbow5": -1.372,
            "elbow6": -1.372,
        },
    ),
    actuators = {
        "legs": ImplicitActuatorCfg(
            joint_names_expr=["base.*", "shoulder.*", "elbow.*"],
            stiffness=220.0,
            damping=20.0,
            effort_limit=180.0,
            velocity_limit=12.0,
        )
    }
)
