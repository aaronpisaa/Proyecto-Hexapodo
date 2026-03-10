# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DepthVAEConfig:
    in_channels: int = 1
    input_h: int = 64
    input_w: int = 64
    latent_dim: int = 32
    base_channels: int = 32

    # beta-VAE real
    beta: float = 2.0


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 2, p: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ELU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DeconvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 4, s: int = 2, p: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ELU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DepthEncoder(nn.Module):
    def __init__(self, cfg: DepthVAEConfig):
        super().__init__()
        c = cfg.base_channels

        self.conv = nn.Sequential(
            ConvBlock(cfg.in_channels, c),        # 64 -> 32
            ConvBlock(c, c * 2),                  # 32 -> 16
            ConvBlock(c * 2, c * 4),              # 16 -> 8
            ConvBlock(c * 4, c * 4),              # 8 -> 4
        )

        feat_dim = (c * 4) * (cfg.input_h // 16) * (cfg.input_w // 16)
        self.feat_dim = feat_dim

        self.fc_mu = nn.Linear(feat_dim, cfg.latent_dim)
        self.fc_logvar = nn.Linear(feat_dim, cfg.latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(x)
        h = h.flatten(start_dim=1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class DepthDecoder(nn.Module):
    def __init__(self, cfg: DepthVAEConfig):
        super().__init__()
        c = cfg.base_channels
        h4 = cfg.input_h // 16
        w4 = cfg.input_w // 16
        feat_dim = (c * 4) * h4 * w4

        self.h4 = h4
        self.w4 = w4
        self.c4 = c * 4

        self.fc = nn.Sequential(
            nn.Linear(cfg.latent_dim, feat_dim),
            nn.ELU(inplace=True),
        )

        self.deconv = nn.Sequential(
            DeconvBlock(c * 4, c * 4),   # 4 -> 8
            DeconvBlock(c * 4, c * 2),   # 8 -> 16
            DeconvBlock(c * 2, c),       # 16 -> 32
            nn.ConvTranspose2d(c, cfg.in_channels, kernel_size=4, stride=2, padding=1),  # 32 -> 64
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z)
        h = h.view(z.shape[0], self.c4, self.h4, self.w4)
        x_rec = self.deconv(h)
        return x_rec


class DepthVAE(nn.Module):
    def __init__(self, cfg: DepthVAEConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = DepthEncoder(cfg)
        self.decoder = DepthDecoder(cfg)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> dict:
        z, mu, logvar = self.encode(x)
        x_rec = self.decode(z)
        return {
            "z": z,
            "mu": mu,
            "logvar": logvar,
            "recon": x_rec,
        }

    def latent(self, x: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        mu, logvar = self.encoder(x)
        if deterministic:
            return mu
        return self.reparameterize(mu, logvar)

    def loss(
        self,
        x: torch.Tensor,
        recon: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        beta: float | None = None,
        recon_type: str = "l1",
    ) -> dict:
        if beta is None:
            beta = self.cfg.beta

        if recon_type == "l2":
            recon_loss = F.mse_loss(recon, x, reduction="mean")
        else:
            recon_loss = F.l1_loss(recon, x, reduction="mean")

        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        total = recon_loss + beta * kl

        return {
            "loss": total,
            "recon_loss": recon_loss,
            "kl_loss": kl,
            "beta": float(beta),
        }