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
    CPG de 6 fases con soporte de:
      - gait_id discreto:
          0 -> tripod
          1 -> ripple
          2 -> wave
      - gait_mix continuo:
          ajuste fino alrededor del gait base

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

    def reset(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            self.phi[:] = torch.rand_like(self.phi) * (2.0 * math.pi)
        else:
            self.phi[env_ids] = torch.rand((len(env_ids), 6), device=self.device) * (2.0 * math.pi)

    @staticmethod
    def _gait_base_targets(gait_id: torch.Tensor):
        """
        gait_id:
          0 tripod
          1 ripple
          2 wave
        """
        gait_id = torch.clamp(torch.round(gait_id), 0.0, 2.0)

        tripod_mirror = math.pi
        tripod_chain = 0.0

        ripple_mirror = 0.75 * math.pi
        ripple_chain = 0.45 * math.pi

        wave_mirror = 0.50 * math.pi
        wave_chain = 0.66 * math.pi

        psi_mirror = torch.where(
            gait_id < 0.5,
            torch.full_like(gait_id, tripod_mirror),
            torch.where(
                gait_id < 1.5,
                torch.full_like(gait_id, ripple_mirror),
                torch.full_like(gait_id, wave_mirror),
            ),
        )

        psi_chain = torch.where(
            gait_id < 0.5,
            torch.full_like(gait_id, tripod_chain),
            torch.where(
                gait_id < 1.5,
                torch.full_like(gait_id, ripple_chain),
                torch.full_like(gait_id, wave_chain),
            ),
        )

        return psi_mirror, psi_chain

    @staticmethod
    def _apply_gait_mix(base_mirror: torch.Tensor, base_chain: torch.Tensor, gait_mix: torch.Tensor, gait_id: torch.Tensor):
        """
        gait_mix en [-1, 1] ajusta fino alrededor del gait base.

        Para cada gait:
          tripod: puede acercarse hacia ripple
          ripple: puede acercarse hacia tripod o wave
          wave  : puede acercarse hacia ripple
        """
        gait_mix = torch.clamp(gait_mix, -1.0, 1.0)
        gait_id = torch.clamp(torch.round(gait_id), 0.0, 2.0)

        tripod_mirror = math.pi
        tripod_chain = 0.0

        ripple_mirror = 0.75 * math.pi
        ripple_chain = 0.45 * math.pi

        wave_mirror = 0.50 * math.pi
        wave_chain = 0.66 * math.pi

        psi_mirror = base_mirror.clone()
        psi_chain = base_chain.clone()

        tripod_mask = gait_id < 0.5
        ripple_mask = (gait_id >= 0.5) & (gait_id < 1.5)
        wave_mask = gait_id >= 1.5

        if torch.any(tripod_mask):
            gm = gait_mix[tripod_mask]
            alpha = 0.5 * (gm + 1.0)  # -1..1 -> 0..1
            psi_mirror[tripod_mask] = tripod_mirror + alpha * (ripple_mirror - tripod_mirror)
            psi_chain[tripod_mask] = tripod_chain + alpha * (ripple_chain - tripod_chain)

        if torch.any(ripple_mask):
            gm = gait_mix[ripple_mask]
            neg = gm < 0.0
            pos = ~neg

            if torch.any(neg):
                alpha = gm[neg] + 1.0  # -1..0 -> 0..1
                psi_mirror[ripple_mask][neg] = tripod_mirror + alpha * (ripple_mirror - tripod_mirror)
                psi_chain[ripple_mask][neg] = tripod_chain + alpha * (ripple_chain - tripod_chain)

            if torch.any(pos):
                alpha = gm[pos]  # 0..1
                psi_mirror[ripple_mask][pos] = ripple_mirror + alpha * (wave_mirror - ripple_mirror)
                psi_chain[ripple_mask][pos] = ripple_chain + alpha * (wave_chain - ripple_chain)

        if torch.any(wave_mask):
            gm = gait_mix[wave_mask]
            alpha = 0.5 * (gm + 1.0)  # 0..1
            psi_mirror[wave_mask] = ripple_mirror + alpha * (wave_mirror - ripple_mirror)
            psi_chain[wave_mask] = ripple_chain + alpha * (wave_chain - ripple_chain)

        return psi_mirror, psi_chain

    def step(
        self,
        freq_hz: torch.Tensor,
        gait_id: torch.Tensor,
        gait_mix: torch.Tensor,
        dphi_bias: torch.Tensor,
        dk: torch.Tensor,
    ):
        freq_hz = freq_hz.view(-1)
        gait_id = gait_id.view(-1)
        gait_mix = gait_mix.view(-1)
        dk = dk.view(-1)

        if dphi_bias.ndim != 2 or dphi_bias.shape[1] != 6:
            raise ValueError(f"dphi_bias debe tener shape (N, 6), llegó {tuple(dphi_bias.shape)}")

        omega = 2.0 * math.pi * freq_hz.unsqueeze(-1).repeat(1, 6)
        phi_dot = omega.clone()

        base_mirror, base_chain = self._gait_base_targets(gait_id)
        psi_mirror, psi_chain = self._apply_gait_mix(base_mirror, base_chain, gait_mix, gait_id)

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