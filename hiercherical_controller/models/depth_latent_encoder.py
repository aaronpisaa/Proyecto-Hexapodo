# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from hiercherical_controller.models.vae_depth import DepthVAE, DepthVAEConfig


class FrozenDepthLatentEncoder(nn.Module):
    def __init__(self, checkpoint_path: str, device: str = "cuda:0", deterministic: bool = True):
        super().__init__()
        ckpt = torch.load(checkpoint_path, map_location=device)

        cfg = DepthVAEConfig(**ckpt["config"])
        self.model = DepthVAE(cfg).to(device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        for p in self.model.parameters():
            p.requires_grad = False

        self.latent_dim = cfg.latent_dim
        self.device = device
        self.deterministic = deterministic

    @torch.no_grad()
    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        depth = depth.to(self.device)
        z = self.model.latent(depth, deterministic=self.deterministic)
        return z