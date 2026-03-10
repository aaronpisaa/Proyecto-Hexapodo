# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class RichCommand:
    vx_cmd: float
    wz_cmd: float
    step_height: float
    step_length: float
    clearance: float
    gait_mix: float


class HighToLowCommandAdapter:
    """
    Traduce comandos ricos del high-level a parámetros locomotores base
    para el low-level CPG + Mapper.

    gait_mix:
        -1.0 -> tripod-ish
         0.0 -> ripple-ish
        +1.0 -> semi-wave-ish (limitado por DualHopf)
    """

    def __init__(self, genome, omega_cap: float = 5.0):
        self.g = genome
        self.omega_cap = float(omega_cap)

    @staticmethod
    def _clip(x: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, x))

    def map_rich(self, cmd: RichCommand) -> dict:
        vx = self._clip(float(cmd.vx_cmd), -0.20, 1.20)
        wz = self._clip(float(cmd.wz_cmd), -1.50, 1.50)
        step_h = self._clip(float(cmd.step_height), 0.00, 1.00)
        step_l = self._clip(float(cmd.step_length), 0.00, 1.00)
        clearance = self._clip(float(cmd.clearance), 0.00, 1.00)
        gait_mix = self._clip(float(cmd.gait_mix), -1.00, 1.00)

        # ---------------------------------------------------------
        # Frecuencia base: depende sobre todo de vx y algo de giro
        # ---------------------------------------------------------
        vx01 = self._clip((vx + 0.20) / 1.40, 0.0, 1.0)
        omega = self.g.omega_min + vx01 * (self.g.omega_max - self.g.omega_min)
        omega += 0.20 * abs(wz)
        omega = self._clip(omega, self.g.omega_min, min(self.g.omega_max, self.omega_cap))

        # ---------------------------------------------------------
        # A1 ~ longitud de paso
        # A2 ~ altura de paso
        # A3 ~ acompañamiento pequeño
        # ---------------------------------------------------------
        A1 = self.g.A1_base * (0.45 + 1.05 * step_l)
        A2 = self.g.A2_base * (0.35 + 0.95 * step_h + 0.55 * clearance)
        A3 = self.g.A3_base * (0.60 + 0.70 * step_h + 0.20 * clearance)

        # ---------------------------------------------------------
        # Giro: diferencia izquierda/derecha
        # > 1 a un lado, < 1 al otro
        # ---------------------------------------------------------
        turn_mag = self._clip(self.g.k_turn * wz, -0.45, 0.45)
        left_stride_scale = self._clip(1.0 - turn_mag, 0.55, 1.45)
        right_stride_scale = self._clip(1.0 + turn_mag, 0.55, 1.45)

        # ---------------------------------------------------------
        # Altura adicional contextual del giro/obstáculo
        # ---------------------------------------------------------
        lift_boost_front = self._clip(0.20 * clearance + 0.10 * abs(wz), 0.0, 0.35)
        lift_boost_mid = self._clip(0.12 * clearance, 0.0, 0.20)
        lift_boost_rear = self._clip(0.08 * clearance, 0.0, 0.15)

        # ---------------------------------------------------------
        # gait_mix -> sesgo de fase / skew
        # Con DualHopf esto NO crea un wave puro, pero sí desplaza
        # el patrón entre tripod-ish y ripple-ish.
        # ---------------------------------------------------------
        phi_skew = self.g.phi_skew_max * (0.20 * wz + 0.75 * gait_mix)

        # balance de amplitud entre grupos A/B
        # útil para estabilizar o romper simetría de tripod
        tripod_balance = self._clip(-0.35 * gait_mix, -0.35, 0.35)

        return {
            "omega": omega,
            "A1": A1,
            "A2": A2,
            "A3": A3,
            "phi_skew": phi_skew,
            "left_stride_scale": left_stride_scale,
            "right_stride_scale": right_stride_scale,
            "lift_boost_front": lift_boost_front,
            "lift_boost_mid": lift_boost_mid,
            "lift_boost_rear": lift_boost_rear,
            "tripod_balance": tripod_balance,
        }