#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from dataclasses import dataclass
import math
import torch


@dataclass
class CPG6Config:
    dt: float
    base_freq_hz: float = 1.0
    coupling_gain: float = 3.0


class CPG6:
    """
    CPG de 6 fases con patrón base ripple.

    El low-level no recibe gait_id/gait_mix: aprende ajustes residuales de fase
    sobre un patrón base estable para caminar y girar.

    Orden patas:
        0 -> LF
        1 -> LM
        2 -> LH
        3 -> RF
        4 -> RM
        5 -> RH
    """

    def __init__(self, num_envs: int, cfg: CPG6Config, device: str):
        self.num_envs = int(num_envs)
        self.cfg = cfg
        self.device = device

        self.phi = torch.zeros((num_envs, 6), dtype=torch.float32, device=device)

        self.edges = [
            (0, 1, "chain"),
            (1, 2, "chain"),
            (3, 4, "chain"),
            (4, 5, "chain"),
            (0, 3, "mirror"),
            (1, 4, "mirror"),
            (2, 5, "mirror"),
        ]

        self._ripple_offsets = torch.tensor(
            [0.0, 0.45 * math.pi, 0.90 * math.pi, 0.75 * math.pi, 1.20 * math.pi, 1.65 * math.pi],
            dtype=torch.float32,
            device=device,
        )

    def reset(self, env_ids: torch.Tensor | None = None):
        phase0 = torch.rand((self.num_envs if env_ids is None else len(env_ids), 1), device=self.device) * (2.0 * math.pi)
        phi = torch.remainder(self._ripple_offsets.view(1, 6) + phase0, 2.0 * math.pi)
        if env_ids is None:
            self.phi[:] = phi
        else:
            self.phi[env_ids] = phi

    def step(
        self,
        freq_hz: torch.Tensor,
        dphi_bias: torch.Tensor,
        dk: torch.Tensor,
    ):
        freq_hz = freq_hz.view(-1)
        dk = dk.view(-1)

        if dphi_bias.ndim != 2 or dphi_bias.shape[1] != 6:
            raise ValueError(f"dphi_bias debe tener shape (N, 6), llegó {tuple(dphi_bias.shape)}")

        omega = 2.0 * math.pi * freq_hz.unsqueeze(-1).repeat(1, 6)
        phi_dot = omega.clone()

        psi_mirror = torch.full_like(freq_hz, 0.75 * math.pi)
        psi_chain = torch.full_like(freq_hz, 0.45 * math.pi)

        k = torch.clamp(self.cfg.coupling_gain + dk, 0.0, 8.0)

        for i, j, typ in self.edges:
            psij = psi_mirror if typ == "mirror" else psi_chain
            phi_dot[:, i] += k * torch.sin(self.phi[:, j] - self.phi[:, i] - psij)
            phi_dot[:, j] += k * torch.sin(self.phi[:, i] - self.phi[:, j] + psij)

        phi_dot += dphi_bias
        self.phi = torch.remainder(self.phi + self.cfg.dt * phi_dot, 2.0 * math.pi)

        x = torch.cos(self.phi)
        y = torch.sin(self.phi)

        return x, y
