#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FIX CAMARA:
  - convention="ros"  (antes era "world" → la rotacion no seguia al robot)
  - pos/rot son ahora LOCALES al camera_mount del robot
"""

import argparse
import os
import numpy as np

from isaaclab.app import AppLauncher

# -----------------------------------------------------------------------------
# Args + launch app
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Spawn hexapod with RGB-D camera.")
parser.add_argument("--out_dir", type=str, default="/workspace/isaaclab/source/output_rgbd", help="Output folder.")
parser.add_argument("--save_every", type=int, default=30, help="Save every N simulation steps.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -----------------------------------------------------------------------------
# Imports after app launch
# -----------------------------------------------------------------------------
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext
from isaaclab.assets import Articulation
from isaaclab.sensors.camera import Camera, CameraCfg

from hexapod_cfg import HEXAPOD_CFG

# -----------------------------------------------------------------------------
# Camera config
# CAMARA ANCLADA AL ROBOT:
#   prim_path bajo el prim del robot → hereda transform del robot automaticamente
#   convention="ros" → offset interpretado en frame LOCAL del padre (camera_mount)
#   pos/rot = offset LOCAL desde camera_mount
# -----------------------------------------------------------------------------
CAMERA_PARENT_PATH = "/World/m6/base_link/camera_mount"
CAMERA_PRIM_PATH   = f"{CAMERA_PARENT_PATH}/rgbd_cam"

# Offset local desde camera_mount (sin cambios de posicion, solo corrige convencion)
CAMERA_POS_LOCAL = (-0.00037, 0.18515, -0.05054)

# Rotacion corregida: camara mirando hacia adelante en frame del robot
# ROS convention: x=adelante, y=izquierda, z=arriba
# Esta rotacion apunta la camara ~25 grados hacia abajo (util para ver el suelo)
# quat (w, x, y, z) → ~25 deg pitch hacia abajo en frame local
CAMERA_ROT_LOCAL = (0.97237, -0.23345, 0.00000, 0.00000)  # roll=0, pitch=-27deg, yaw=0


def design_scene():
    """Crea la escena con piso, luz, robot y camara RGB-D anclada."""

    # Piso plano
    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/defaultGroundPlane", ground_cfg)

    # Luz
    light_cfg = sim_utils.DomeLightCfg(intensity=500.0, color=(0.85, 0.85, 0.85))
    light_cfg.func("/World/Light", light_cfg)

    # Robot
    robot_cfg = HEXAPOD_CFG.copy()
    robot_cfg.prim_path = "/World/m6"
    robot = Articulation(cfg=robot_cfg)

    # Camara RGB-D — anclada al camera_mount del robot
    # convention="ros" hace que pos/rot sean LOCALES al prim padre
    camera_cfg = CameraCfg(
        prim_path=CAMERA_PRIM_PATH,
        update_period=0.0,
        width=640,
        height=480,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.05, 1.0e5),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=CAMERA_POS_LOCAL,
            rot=CAMERA_ROT_LOCAL,
            convention="ros",           # ← FIX: antes "world", ahora local al robot
        ),
    )
    camera = Camera(cfg=camera_cfg)

    return robot, camera


def initialize_robot(robot: Articulation):
    """Escribe estado inicial del robot al simulador."""
    default_root_state = robot.data.default_root_state.clone()
    robot.write_root_pose_to_sim(default_root_state[:, :7])
    robot.write_root_velocity_to_sim(default_root_state[:, 7:])
    default_joint_pos = robot.data.default_joint_pos.clone()
    default_joint_vel = robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim(default_joint_pos, default_joint_vel)
    robot.reset()


def save_frame(camera: Camera, frame_idx: int, out_dir: str):
    """Guarda RGB y depth como .npy."""
    os.makedirs(out_dir, exist_ok=True)
    rgb   = camera.data.output["rgb"][0].detach().cpu().numpy()
    depth = camera.data.output["distance_to_image_plane"][0].detach().cpu().numpy()
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    np.save(os.path.join(out_dir, f"rgb_{frame_idx:06d}.npy"),   rgb)
    np.save(os.path.join(out_dir, f"depth_{frame_idx:06d}.npy"), depth)


def main():
    sim_cfg = sim_utils.SimulationCfg(
        dt=1.0 / 120.0,
        gravity=(0.0, 0.0, -9.81),
        device=args_cli.device,
    )
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[2.0, 2.0, 1.2], target=[0.0, 0.0, 0.15])

    robot, camera = design_scene()
    sim.reset()
    initialize_robot(robot)

    print("[INFO] Hexapod + camara RGB-D lista (convention=ros, anclada al robot).")
    print(f"[INFO] Camera prim: {CAMERA_PRIM_PATH}")

    sim_dt          = sim.get_physics_dt()
    joint_pos_target = robot.data.default_joint_pos.clone()
    frame_idx       = 0

    while simulation_app.is_running():
        robot.set_joint_position_target(joint_pos_target)
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim_dt)
        camera.update(sim_dt)

        rgb   = camera.data.output["rgb"][0]
        depth = camera.data.output["distance_to_image_plane"][0]

        if frame_idx % args_cli.save_every == 0:
            print(
                f"[{frame_idx:06d}] rgb={tuple(rgb.shape)}  depth={tuple(depth.shape)}"
            )
            save_frame(camera, frame_idx, args_cli.out_dir)

        frame_idx += 1


if __name__ == "__main__":
    main()
    simulation_app.close()
