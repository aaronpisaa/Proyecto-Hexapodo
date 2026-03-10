#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from hiercherical_controller.data.depth_dataset import DepthMapDataset
from hiercherical_controller.models.vae_depth import DepthVAE, DepthVAEConfig


def find_depth_files(root: Path) -> list[Path]:
    files = sorted(root.rglob("*.npy"))
    return [f for f in files if "depth" in f.name.lower()]


def main():
    parser = argparse.ArgumentParser("Train depth VAE")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--input_h", type=int, default=64)
    parser.add_argument("--input_w", type=int, default=64)
    parser.add_argument("--clip_min", type=float, default=0.0)
    parser.add_argument("--clip_max", type=float, default=5.0)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = find_depth_files(Path(args.data_root))
    if len(files) == 0:
        raise RuntimeError(f"No se encontraron .npy depth en {args.data_root}")

    ds = DepthMapDataset(files, clip_min=args.clip_min, clip_max=args.clip_max)

    n_val = max(1, int(len(ds) * args.val_ratio))
    n_train = len(ds) - n_val

    train_ds, val_ds = random_split(
        ds,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    cfg = DepthVAEConfig(
        in_channels=1,
        input_h=args.input_h,
        input_w=args.input_w,
        latent_dim=args.latent_dim,
        base_channels=32,
        beta=args.beta,
    )
    model = DepthVAE(cfg).to(args.device)

    optim = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_rec = 0.0
        tr_kl = 0.0
        n_tr = 0

        for x in train_loader:
            x = x.to(args.device)

            out = model(x)
            losses = model.loss(x, out["recon"], out["mu"], out["logvar"])

            optim.zero_grad(set_to_none=True)
            losses["loss"].backward()
            optim.step()

            bs = x.shape[0]
            tr_loss += losses["loss"].item() * bs
            tr_rec += losses["recon_loss"].item() * bs
            tr_kl += losses["kl_loss"].item() * bs
            n_tr += bs

        model.eval()
        va_loss = 0.0
        va_rec = 0.0
        va_kl = 0.0
        n_va = 0

        with torch.no_grad():
            for x in val_loader:
                x = x.to(args.device)
                out = model(x)
                losses = model.loss(x, out["recon"], out["mu"], out["logvar"])

                bs = x.shape[0]
                va_loss += losses["loss"].item() * bs
                va_rec += losses["recon_loss"].item() * bs
                va_kl += losses["kl_loss"].item() * bs
                n_va += bs

        tr_loss /= max(n_tr, 1)
        tr_rec /= max(n_tr, 1)
        tr_kl /= max(n_tr, 1)

        va_loss /= max(n_va, 1)
        va_rec /= max(n_va, 1)
        va_kl /= max(n_va, 1)

        row = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_recon": tr_rec,
            "train_kl": tr_kl,
            "val_loss": va_loss,
            "val_recon": va_rec,
            "val_kl": va_kl,
        }
        history.append(row)

        print(
            f"[VAE] epoch={epoch:03d} | "
            f"train={tr_loss:.6f} (rec={tr_rec:.6f}, kl={tr_kl:.6f}) | "
            f"val={va_loss:.6f} (rec={va_rec:.6f}, kl={va_kl:.6f})",
            flush=True,
        )

        ckpt_last = out_dir / "depth_vae_last.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": cfg.__dict__,
                "epoch": epoch,
                "history": history,
            },
            ckpt_last,
        )

        if va_loss < best_val:
            best_val = va_loss
            ckpt_best = out_dir / "depth_vae_best.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg.__dict__,
                    "epoch": epoch,
                    "history": history,
                },
                ckpt_best,
            )

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()