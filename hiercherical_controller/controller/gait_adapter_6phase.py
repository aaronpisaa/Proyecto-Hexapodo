#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import torch


class GaitAdapter6Phase:
    @staticmethod
    def _clip(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        return torch.clamp(x, lo, hi)

    def map(self, rich_cmds: torch.Tensor, low_actions: torch.Tensor):
        """
        rich_cmds:
          [vx_cmd, wz_cmd, step_height, step_length, clearance, gait_id, gait_mix]

        low_actions:
          [d_freq, d_step_len, d_step_h, d_k, dphi_1 ... dphi_6]
        """
        vx = self._clip(rich_cmds[:, 0], -0.2, 1.2)
        wz = self._clip(rich_cmds[:, 1], -1.5, 1.5)
        step_h = self._clip(rich_cmds[:, 2], 0.05, 1.0)
        step_l = self._clip(rich_cmds[:, 3], 0.05, 1.0)
        clearance = self._clip(rich_cmds[:, 4], 0.0, 1.0)
        gait_id = self._clip(torch.round(rich_cmds[:, 5]), 0.0, 2.0)
        gait_mix = self._clip(rich_cmds[:, 6], -1.0, 1.0)

        d_freq = 0.35 * low_actions[:, 0]
        d_step_len = 0.25 * low_actions[:, 1]
        d_step_h = 0.25 * low_actions[:, 2]
        d_k = 1.0 * low_actions[:, 3]
        dphi = 0.30 * low_actions[:, 4:10]

        # ------------------------------------------------------------------
        # frecuencia
        # ------------------------------------------------------------------
        freq_hz = 0.7 + 1.2 * step_l + 0.4 * vx + d_freq
        freq_hz = self._clip(freq_hz, 0.4, 3.5)

        # ------------------------------------------------------------------
        # amplitudes base
        # A1: avance
        # A2: elevación principal
        # A3: componente secundaria / extensión / curvatura
        # ------------------------------------------------------------------
        A1_base = self._clip(step_l * (1.0 + d_step_len), 0.05, 1.0)
        A2_base = self._clip((step_h + 0.6 * clearance) * (1.0 + d_step_h), 0.05, 1.10)

        # ahora A3_base sí queda como variable real independiente
        A3_base = self._clip(
            (0.18 + 0.22 * clearance + 0.10 * step_h) * (1.0 + 0.5 * d_step_h),
            0.02,
            0.50,
        )

        # ------------------------------------------------------------------
        # asimetría por giro
        # ------------------------------------------------------------------
        turn_scale = 0.30 * wz
        left_A1 = self._clip(A1_base * (1.0 - turn_scale), 0.05, 1.0)
        right_A1 = self._clip(A1_base * (1.0 + turn_scale), 0.05, 1.0)

        A1 = torch.stack(
            [left_A1, left_A1, left_A1, right_A1, right_A1, right_A1],
            dim=-1,
        )

        # ------------------------------------------------------------------
        # boosts por posición de pata
        # front / mid / rear
        # ------------------------------------------------------------------
        front_boost = 0.20 * clearance + 0.08 * torch.abs(wz)
        mid_boost = 0.12 * clearance
        rear_boost = 0.08 * clearance

        A2 = torch.stack(
            [
                A2_base + front_boost,
                A2_base + mid_boost,
                A2_base + rear_boost,
                A2_base + front_boost,
                A2_base + mid_boost,
                A2_base + rear_boost,
            ],
            dim=-1,
        )
        A2 = self._clip(A2, 0.05, 1.10)

        # ------------------------------------------------------------------
        # A3 con identidad propia
        # ------------------------------------------------------------------
        front_a3_boost = 0.06 * clearance + 0.03 * torch.abs(wz)
        mid_a3_boost = 0.03 * clearance
        rear_a3_boost = 0.01 * clearance

        A3 = torch.stack(
            [
                A3_base + front_a3_boost,
                A3_base + mid_a3_boost,
                A3_base + rear_a3_boost,
                A3_base + front_a3_boost,
                A3_base + mid_a3_boost,
                A3_base + rear_a3_boost,
            ],
            dim=-1,
        )
        A3 = self._clip(A3, 0.02, 0.50)

        return {
            "freq_hz": freq_hz,
            "gait_id": gait_id,
            "gait_mix": gait_mix,
            "A1": A1,
            "A2": A2,
            "A3": A3,
            "dk": d_k,
            "dphi": dphi,
        }