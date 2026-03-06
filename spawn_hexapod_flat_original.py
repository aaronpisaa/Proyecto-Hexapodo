#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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
# Camera local transform:
#   pos = (-0.00037, 0.18515, -0.05054)
#   euler approx = (-25 deg, 1 deg, 180 deg)
# -----------------------------------------------------------------------------
CAMERA_PARENT_PATH = "/World/m6/base_link/camera_mount"
CAMERA_PRIM_PATH = f"{CAMERA_PARENT_PATH}/rgbd_cam"

CAMERA_POS = (-0.00037, 0.18515, -0.05054)
CAMERA_ROT = (0.00189, 0.00852, 0.21643, 0.97626)  # approx (w, x, y, z)


def design_scene():
    """Create scene with ground, light, robot and RGB-D camera."""
    # Piso plano
    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/defaultGroundPlane", ground_cfg)

    # Luz
    light_cfg = sim_utils.DomeLightCfg(
        intensity=500.0,
        color=(0.85, 0.85, 0.85),
    )
    light_cfg.func("/World/Light", light_cfg)

    # Robot
    robot_cfg = HEXAPOD_CFG.copy()
    robot_cfg.prim_path = "/World/m6"
    robot = Articulation(cfg=robot_cfg)

    # Camara RGB-D creada desde script, montada en camera_mount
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
            pos=CAMERA_POS,
            rot=CAMERA_ROT,
            convention="world",  # aqui parece es el error, hay que dejarlo en "ros"
        ),
    )
    camera = Camera(cfg=camera_cfg)

    return robot, camera


def initialize_robot(robot: Articulation):
    """Write initial root and joint state to simulator."""
    default_root_state = robot.data.default_root_state.clone()
    robot.write_root_pose_to_sim(default_root_state[:, :7])
    robot.write_root_velocity_to_sim(default_root_state[:, 7:])

    default_joint_pos = robot.data.default_joint_pos.clone()
    default_joint_vel = robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim(default_joint_pos, default_joint_vel)

    robot.reset()


def save_frame(camera: Camera, frame_idx: int, out_dir: str):
    """Save RGB and depth as .npy."""
    os.makedirs(out_dir, exist_ok=True)

    rgb = camera.data.output["rgb"][0].detach().cpu().numpy()
    depth = camera.data.output["distance_to_image_plane"][0].detach().cpu().numpy()

    # depth often comes as (H, W, 1)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]

    np.save(os.path.join(out_dir, f"rgb_{frame_idx:06d}.npy"), rgb)
    np.save(os.path.join(out_dir, f"depth_{frame_idx:06d}.npy"), depth)


def main():
    # Configuracion fisica global
    sim_cfg = sim_utils.SimulationCfg(
        dt=1.0 / 120.0,
        gravity=(0.0, 0.0, -9.81),
        device=args_cli.device,
    )
    sim = SimulationContext(sim_cfg)

    # Camara del viewport para mirar la escena
    sim.set_camera_view(
        eye=[2.0, 2.0, 1.2],
        target=[0.0, 0.0, 0.15],
    )

    # Crear escena
    robot, camera = design_scene()

    # Reset del simulador para materializar escena y sensor
    sim.reset()

    # Inicializacion del robot
    initialize_robot(robot)

    print("[INFO] Hexapod + RGB-D camera ready.")
    print(f"[INFO] Camera parent   : {CAMERA_PARENT_PATH}")
    print(f"[INFO] Camera prim path: {CAMERA_PRIM_PATH}")

    sim_dt = sim.get_physics_dt()
    joint_pos_target = robot.data.default_joint_pos.clone()
    frame_idx = 0

    while simulation_app.is_running():
        # Mantener pose nominal
        robot.set_joint_position_target(joint_pos_target)
        robot.write_data_to_sim()

        # Step simulacion
        sim.step()

        # Update buffers
        robot.update(sim_dt)
        camera.update(sim_dt)

        rgb = camera.data.output["rgb"][0]
        depth = camera.data.output["distance_to_image_plane"][0]

        if frame_idx % args_cli.save_every == 0:
            print(
                f"[{frame_idx:06d}] "
                f"rgb_shape={tuple(rgb.shape)} "
                f"depth_shape={tuple(depth.shape)}"
            )
            save_frame(camera, frame_idx, args_cli.out_dir)

        frame_idx += 1


if __name__ == "__main__":
    main()
    simulation_app.close()