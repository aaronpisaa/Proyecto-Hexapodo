#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher


def _extract_rgb_frame(render_output):
    """
    Intenta extraer un frame RGB uint8 desde distintos formatos de salida.
    """
    import numpy as np

    if render_output is None:
        return None

    if isinstance(render_output, np.ndarray):
        frame = render_output
    elif isinstance(render_output, dict):
        # casos comunes
        for key in ("rgb", "image", "render", "color"):
            if key in render_output and render_output[key] is not None:
                frame = render_output[key]
                break
        else:
            return None
    else:
        return None

    if frame is None:
        return None

    frame = np.asarray(frame)

    # quitar batch si viene [1,H,W,C]
    if frame.ndim == 4 and frame.shape[0] == 1:
        frame = frame[0]

    # convertir float [0,1] a uint8
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0.0, 255.0)
        if frame.max() <= 1.0:
            frame = (frame * 255.0).astype(np.uint8)
        else:
            frame = frame.astype(np.uint8)

    # si viene RGBA, dejar RGB
    if frame.ndim == 3 and frame.shape[-1] == 4:
        frame = frame[..., :3]

    return frame


def load_genome_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def genome_dict_to_tensor_row(genome: dict, device: str):
    import torch

    row = [
        float(genome["A1_base"]),
        float(genome["A2_base"]),
        float(genome["A3_base"]),
        float(genome["hip0"]),
        float(genome["knee0"]),
        float(genome["ankle0"]),
        float(genome["hip_spread"]),
        float(genome["omega_min"]),
        float(genome["omega_max"]),
        float(genome["k_stride"]),
        float(genome["k_turn"]),
        float(genome["k_lift"]),
        float(genome["phi_skew_max"]),
    ]
    return torch.tensor(row, dtype=torch.float32, device=device).view(1, -1)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--genome",
        type=str,
        required=True,
        help="Ruta a best_genome.json o gen_XXX.json",
    )
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--g", type=float, default=0.5, help="gear command")
    parser.add_argument("--tau", type=float, default=0.0, help="turn command")
    parser.add_argument("--lift", type=float, default=0.25, help="lift command")

    parser.add_argument(
        "--record",
        action="store_true",
        help="Graba video mp4 usando render rgb_array",
    )
    parser.add_argument(
        "--video_path",
        type=str,
        default="./ga_replay.mp4",
        help="Ruta de salida del video mp4",
    )
    parser.add_argument("--fps", type=int, default=30)

    # Args estándar Isaac Lab
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    # Si se va a grabar, conviene habilitar cámaras
    if args.record and hasattr(args, "enable_cameras"):
        args.enable_cameras = True

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    import time
    import numpy as np
    import torch
    import imageio.v2 as imageio

    from hexapod_ga_env_cfg import HexapodGAEnvCfg
    from hexapod_ga_env import HexapodGAEnv

    render_mode = "rgb_array" if args.record else None

    cfg = HexapodGAEnvCfg()
    cfg.scene.num_envs = 1
    cfg.scene.env_spacing = 3.0

    print("[INFO] Cargando genome:", args.genome)
    genome = load_genome_json(args.genome)

    env = None
    writer = None

    try:
        env = HexapodGAEnv(cfg, render_mode=render_mode)

        # setear genome en el único env
        genome_row = genome_dict_to_tensor_row(genome, env.device)
        env.set_genomes(genome_row)

        # reset
        obs, info = env.reset()
        print("[INFO] Reset OK")
        print(f"[INFO] device = {env.device}")
        print(f"[INFO] steps = {args.steps}")
        print(f"[INFO] cmd = g={args.g}, tau={args.tau}, lift={args.lift}")

        cmd = torch.tensor(
            [[args.g, args.tau, args.lift]],
            dtype=torch.float32,
            device=env.device,
        )

        if args.record:
            video_path = Path(args.video_path)
            video_path.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(str(video_path), fps=args.fps)
            print(f"[INFO] Grabando video en: {video_path}")

            # frame inicial
            frame0 = _extract_rgb_frame(env.render())
            if frame0 is not None:
                writer.append_data(frame0)
            else:
                print("[WARN] No se pudo capturar frame inicial. Continuo igual.")

        for step_idx in range(args.steps):
            obs, reward, terminated, truncated, info = env.step(cmd)

            done = bool(terminated[0].item() or truncated[0].item())

            if args.record:
                frame = _extract_rgb_frame(env.render())
                if frame is not None:
                    writer.append_data(frame)

            # impresión liviana de estado
            if step_idx % 50 == 0 or done:
                root_pos = env.robot.data.root_pos_w[0].detach().cpu().numpy()
                print(
                    f"[STEP {step_idx:04d}] "
                    f"reward={float(reward[0]): .4f} "
                    f"pos=({root_pos[0]:.3f}, {root_pos[1]:.3f}, {root_pos[2]:.3f}) "
                    f"done={done}"
                )

            if done:
                print(f"[INFO] Episodio terminado en step {step_idx}")
                break

            # si está con GUI y no en headless, esto ayuda a que se vea fluido
            if not args.headless and not args.record:
                time.sleep(0.0)

        if args.record:
            print("[INFO] Video finalizado:", args.video_path)

    finally:
        if writer is not None:
            writer.close()
        if env is not None:
            env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()

#./isaaclab.sh -p source/hexapod_dev/GA/replay_ga.py --record --video_path source/hexapod_dev/GA/ga_results_isaaclab/replay.mp4 --genome source/hexapod_dev/GA/ga_results_isaaclab/best_genome.json --steps 1500 --g 0.65 --tau 0.0 --lift 0.40  --device cuda:0
