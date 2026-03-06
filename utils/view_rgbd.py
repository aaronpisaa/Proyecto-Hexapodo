#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


DEFAULT_INPUT_DIR = "/workspace/isaaclab/source/output_rgbd"


def find_latest_pair(folder: str):
    rgb_files = sorted(glob.glob(os.path.join(folder, "rgb_*.npy")))
    depth_files = sorted(glob.glob(os.path.join(folder, "depth_*.npy")))

    if not rgb_files:
        raise FileNotFoundError(f"No se encontraron archivos rgb_*.npy en: {folder}")
    if not depth_files:
        raise FileNotFoundError(f"No se encontraron archivos depth_*.npy en: {folder}")

    rgb_ids = {Path(f).stem.replace("rgb_", "") for f in rgb_files}
    depth_ids = {Path(f).stem.replace("depth_", "") for f in depth_files}
    common_ids = sorted(rgb_ids & depth_ids)

    if not common_ids:
        raise FileNotFoundError(f"No hay pares RGB/Depth coincidentes en: {folder}")

    frame_id = common_ids[-1]
    rgb_path = os.path.join(folder, f"rgb_{frame_id}.npy")
    depth_path = os.path.join(folder, f"depth_{frame_id}.npy")
    return rgb_path, depth_path, frame_id


def normalize_depth_for_display(depth: np.ndarray, max_depth: float | None = None):
    d = depth.astype(np.float32).copy()

    if d.ndim == 3 and d.shape[-1] == 1:
        d = d[..., 0]

    valid = np.isfinite(d) & (d > 0)
    if not np.any(valid):
        return np.zeros_like(d, dtype=np.float32)

    if max_depth is None:
        vmax = np.percentile(d[valid], 99.0)
    else:
        vmax = float(max_depth)

    vmin = np.percentile(d[valid], 1.0)
    if vmax <= vmin:
        vmax = float(d[valid].max())

    out = np.zeros_like(d, dtype=np.float32)
    out[valid] = np.clip((d[valid] - vmin) / (vmax - vmin + 1e-8), 0.0, 1.0)
    return out


def prepare_rgb_for_display(rgb: np.ndarray):
    x = rgb
    if x.ndim == 3 and x.shape[-1] == 4:
        x = x[..., :3]

    if x.dtype == np.uint8:
        return x

    x = x.astype(np.float32)
    if x.max() <= 1.0:
        x = (x * 255.0).clip(0, 255).astype(np.uint8)
    else:
        x = x.clip(0, 255).astype(np.uint8)
    return x


def has_display():
    return bool(os.environ.get("DISPLAY"))


def main():
    parser = argparse.ArgumentParser(description="Ver RGB y depth guardados en .npy")
    parser.add_argument(
        "--input_dir",
        type=str,
        default=DEFAULT_INPUT_DIR,
        help=f"Carpeta con rgb_*.npy y depth_*.npy (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument("--frame", type=str, default=None, help="ID del frame, ej: 000450")
    parser.add_argument("--max_depth", type=float, default=None, help="Profundidad máxima para visualización")
    parser.add_argument("--save_png", action="store_true", help="Guardar preview PNG")
    parser.add_argument("--output_png", type=str, default=None, help="Ruta del PNG de salida")
    args = parser.parse_args()

    if args.frame is None:
        rgb_path, depth_path, frame_id = find_latest_pair(args.input_dir)
    else:
        frame_id = args.frame
        rgb_path = os.path.join(args.input_dir, f"rgb_{frame_id}.npy")
        depth_path = os.path.join(args.input_dir, f"depth_{frame_id}.npy")

        if not os.path.exists(rgb_path):
            raise FileNotFoundError(f"No existe: {rgb_path}")
        if not os.path.exists(depth_path):
            raise FileNotFoundError(f"No existe: {depth_path}")

    rgb = np.load(rgb_path)
    depth = np.load(depth_path)

    rgb_disp = prepare_rgb_for_display(rgb)
    depth_disp = normalize_depth_for_display(depth, args.max_depth)

    print(f"[INFO] Frame: {frame_id}")
    print(f"[INFO] RGB  shape: {rgb.shape}, dtype: {rgb.dtype}")
    print(f"[INFO] Depth shape: {depth.shape}, dtype: {depth.dtype}")
    print(f"[INFO] RGB path  : {rgb_path}")
    print(f"[INFO] Depth path: {depth_path}")

    fig = plt.figure(figsize=(12, 5))

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(rgb_disp)
    ax1.set_title(f"RGB - frame {frame_id}")
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(depth_disp, cmap="viridis")
    ax2.set_title(f"Depth - frame {frame_id}")
    ax2.axis("off")

    plt.tight_layout()

    should_save = args.save_png or not has_display()
    if should_save:
        if args.output_png is None:
            out_png = os.path.join(args.input_dir, f"preview_{frame_id}.png")
        else:
            out_png = args.output_png
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        print(f"[INFO] Preview guardado en: {out_png}")

    if has_display():
        plt.show()
    else:
        print("[INFO] No hay DISPLAY activo; no se puede abrir ventana interactiva.")
        plt.close(fig)


if __name__ == "__main__":
    main()