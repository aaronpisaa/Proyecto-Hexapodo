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
    CPG de 6 fases independientes.

    Orden de patas:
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

    def reset(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            self.phi[:] = torch.rand_like(self.phi) * (2.0 * math.pi)
        else:
            self.phi[env_ids] = torch.rand((len(env_ids), 6), device=self.device) * (2.0 * math.pi)

    @staticmethod
    def gait_targets(gait_mix: torch.Tensor):
        """
        gait_mix:
          -1.0 -> tripod
           0.0 -> ripple
          +1.0 -> wave
        """
        gait_mix = torch.clamp(gait_mix, -1.0, 1.0)

        tripod_mirror = math.pi
        ripple_mirror = 0.75 * math.pi
        wave_mirror = 0.50 * math.pi

        tripod_chain = 0.0
        ripple_chain = 0.45 * math.pi
        wave_chain = 0.66 * math.pi

        psi_mirror = torch.where(
            gait_mix < 0.0,
            tripod_mirror + (gait_mix + 1.0) * (ripple_mirror - tripod_mirror),
            ripple_mirror + gait_mix * (wave_mirror - ripple_mirror),
        )

        psi_chain = torch.where(
            gait_mix < 0.0,
            tripod_chain + (gait_mix + 1.0) * (ripple_chain - tripod_chain),
            ripple_chain + gait_mix * (wave_chain - ripple_chain),
        )

        return psi_mirror, psi_chain

    def step(
        self,
        freq_hz: torch.Tensor,   # (N,)
        gait_mix: torch.Tensor,  # (N,)
        dphi_bias: torch.Tensor, # (N, 6)
        dk: torch.Tensor,        # (N,)
    ):
        # ---------------------------------------------------------
        # Base frequency per leg
        # ---------------------------------------------------------
        freq_hz = freq_hz.view(-1)                 # (N,)
        gait_mix = gait_mix.view(-1)               # (N,)
        dk = dk.view(-1)                           # (N,)

        if dphi_bias.ndim != 2 or dphi_bias.shape[1] != 6:
            raise ValueError(f"dphi_bias debe tener shape (N, 6), llegó {tuple(dphi_bias.shape)}")

        omega = 2.0 * math.pi * freq_hz.unsqueeze(-1).repeat(1, 6)   # (N, 6)
        phi_dot = omega.clone()

        psi_mirror, psi_chain = self.gait_targets(gait_mix)          # (N,), (N,)
        k = torch.clamp(self.cfg.coupling_gain + dk, 0.0, 8.0)       # (N,)

        # ---------------------------------------------------------
        # Coupling
        # ---------------------------------------------------------
        for i, j, typ in self.edges:
            psij = psi_mirror if typ == "mirror" else psi_chain      # (N,)

            phi_dot[:, i] += k * torch.sin(self.phi[:, j] - self.phi[:, i] - psij)
            phi_dot[:, j] += k * torch.sin(self.phi[:, i] - self.phi[:, j] + psij)

        # ---------------------------------------------------------
        # Residual phase bias
        # ---------------------------------------------------------
        phi_dot += dphi_bias

        # ---------------------------------------------------------
        # Integrate
        # ---------------------------------------------------------
        self.phi = torch.remainder(self.phi + self.cfg.dt * phi_dot, 2.0 * math.pi)

        x = torch.cos(self.phi)
        y = torch.sin(self.phi)

        return x, y