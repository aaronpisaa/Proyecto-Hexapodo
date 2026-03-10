# -*- coding: utf-8 -*-
from __future__ import annotations

import torch


class GaitAdapter6Phase:
    @staticmethod
    def _clip(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        return torch.clamp(x, lo, hi)

    def map(self, rich_cmds: torch.Tensor, low_actions: torch.Tensor):
        vx = self._clip(rich_cmds[:, 0], -0.2, 1.2)
        wz = self._clip(rich_cmds[:, 1], -1.5, 1.5)
        step_h = self._clip(rich_cmds[:, 2], 0.05, 1.0)
        step_l = self._clip(rich_cmds[:, 3], 0.05, 1.0)
        clearance = self._clip(rich_cmds[:, 4], 0.0, 1.0)
        gait_mix = self._clip(rich_cmds[:, 5], -1.0, 1.0)

        d_freq = 0.35 * low_actions[:, 0]
        d_step_len = 0.25 * low_actions[:, 1]
        d_step_h = 0.25 * low_actions[:, 2]
        d_k = 1.0 * low_actions[:, 3]
        dphi = 0.30 * low_actions[:, 4:10]

        freq_hz = 0.7 + 1.2 * step_l + 0.4 * vx + d_freq
        freq_hz = self._clip(freq_hz, 0.4, 3.5)

        A1_base = self._clip(step_l * (1.0 + d_step_len), 0.05, 1.0)
        A2_base = self._clip((step_h + 0.6 * clearance) * (1.0 + d_step_h), 0.05, 1.0)
        A3_base = self._clip(0.30 * A2_base, 0.02, 0.5)

        turn_scale = 0.30 * wz
        left_A1 = self._clip(A1_base * (1.0 - turn_scale), 0.05, 1.0)
        right_A1 = self._clip(A1_base * (1.0 + turn_scale), 0.05, 1.0)

        A1 = torch.stack([left_A1, left_A1, left_A1, right_A1, right_A1, right_A1], dim=-1)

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
        A3 = self._clip(0.30 * A2, 0.02, 0.50)

        return {
            "freq_hz": freq_hz,
            "gait_mix": gait_mix,
            "A1": A1,
            "A2": A2,
            "A3": A3,
            "dk": d_k,
            "dphi": dphi,
        }