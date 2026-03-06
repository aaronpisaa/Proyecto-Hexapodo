# -*- coding: utf-8 -*-
from dataclasses import dataclass
import math
import numpy as np


@dataclass
class MapParams:
    hip_max: float = 1.08
    knee_max: float = 1.50
    ankle_max: float = 2.00


def _smoothstep(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def _phase_window(phase: float, start: float, end: float) -> float:
    """
    Mapea phase en [start,end] a [0,1] con clipping.
    phase, start, end en [0,1].
    """
    if end <= start:
        return 0.0
    return float(np.clip((phase - start) / (end - start), 0.0, 1.0))


class Mapper:
    """
    Mapper por fases reales usando phase = atan2(y, x).

    Orden deseado para la pata en swing:
        1) lift
        2) move forward
        3) lower / touchdown
        4) stance push

    A1 -> hip/base
    A2 -> knee/shoulder (dominante)
    A3 -> ankle/elbow (acompañamiento pequeño)
    """

    def __init__(
        self,
        mp: MapParams,
        dt: float = 1.0 / 240.0,
        hip0: float = 0.0,
        knee0: float = -0.45,
        ankle0: float = -1.7,
    ):
        self.mp = mp
        self.dt = float(dt)
        self.hip0 = float(hip0)
        self.knee0 = float(knee0)
        self.ankle0 = float(ankle0)

    @staticmethod
    def phase_from_xy(x: float, y: float) -> float:
        """
        Convierte el estado del Hopf a fase normalizada [0,1).
        """
        phase = (math.atan2(y, x) + math.pi) / (2.0 * math.pi)
        if phase >= 1.0:
            phase -= 1.0
        return phase

    def map(self, x: float, y: float, A1: float, A2: float, A3: float):
        """
        x, y: estado del oscilador Hopf
        """

        phase = self.phase_from_xy(x, y)

        # -------------------------------------------------
        # Ventanas de fase
        # 0.00 - 0.20 : lift
        # 0.20 - 0.55 : forward swing
        # 0.55 - 0.72 : touchdown / lower
        # 0.72 - 1.00 : stance push
        # -------------------------------------------------

        # -------- Knee profile (dominante) --------
        if phase < 0.20:
            # sube
            u = _smoothstep(_phase_window(phase, 0.00, 0.20))
            knee_lift = u
        elif phase < 0.55:
            # se mantiene alto mientras avanza
            knee_lift = 1.0
        elif phase < 0.72:
            # baja
            u = _smoothstep(_phase_window(phase, 0.55, 0.72))
            knee_lift = 1.0 - u
        else:
            # apoyo
            knee_lift = 0.0

        # -------- Hip profile --------
        # La cadera no debería barrer mucho antes de levantar.
        if phase < 0.20:
            # durante lift, se queda algo atrás
            hip_sweep = -0.25
        elif phase < 0.55:
            # ahora sí avanza
            u = _smoothstep(_phase_window(phase, 0.20, 0.55))
            hip_sweep = -0.25 + 1.25 * u   # de -0.25 a +1.0
        elif phase < 0.72:
            # touchdown con la pata adelante
            hip_sweep = 1.0
        else:
            # stance: empuja hacia atrás
            u = _smoothstep(_phase_window(phase, 0.72, 1.00))
            hip_sweep = 1.0 - 2.0 * u      # de +1.0 a -1.0

        # -------- Ankle profile (acompaña poco) --------
        # Ankle casi fijo, solo un apoyo menor al lift.
        ankle_aux = 0.20 * knee_lift

        # -------- Joint commands --------
        hip = self.hip0 + A1 * hip_sweep

        # knee/shoulder dominante
        knee = self.knee0 + 1.45 * A2 * knee_lift

        # ankle/elbow pequeño
        ankle = self.ankle0 - 0.15 * A3 * ankle_aux

        # Saturación
        hip = float(np.clip(hip, -self.mp.hip_max, self.mp.hip_max))
        knee = float(np.clip(knee, -self.mp.knee_max, 0.0))
        ankle = float(np.clip(ankle, -self.mp.ankle_max, 0.0))

        return hip, knee, ankle