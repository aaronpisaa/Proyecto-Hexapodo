# -*- coding: utf-8 -*-
from dataclasses import dataclass
import numpy as np


@dataclass
class MapParams:
    hip_max: float = 1.08
    knee_max: float = 1.50
    ankle_max: float = 2.00


class Mapper:
    """
    Movimiento deseado:
    1) lift desde knee/shoulder
    2) barrido desde hip/base
    3) descenso controlado

    y está en [-1, 1]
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

    def map(self, y: float, A1: float, A2: float, A3: float):
        # Fase swing en [0,1]
        swing = 0.5 * (1.0 + y)

        # Elevar rápido al inicio del swing
        lift = swing ** 0.65

        # Descenso más suave al final
        lower = swing ** 1.4

        # Cadera: barrido horizontal
        phi1 = A1 * y

        # Joint medio: protagonista del lift
        phi2 = 1.35 * A2 * lift

        # Joint distal: acompaña, más controlado
        phi3 = 0.85 * A3 * lower

        hip = self.hip0 + phi1
        knee = self.knee0 + phi2
        ankle = self.ankle0 - phi3

        hip = float(np.clip(hip, -self.mp.hip_max, self.mp.hip_max))
        knee = float(np.clip(knee, -self.mp.knee_max, 0.0))
        ankle = float(np.clip(ankle, -self.mp.ankle_max, 0.0))

        return hip, knee, ankle