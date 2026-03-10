# -*- coding: utf-8 -*-
import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class HopfParams:
    alpha: float = 30.0
    mu: float = 1.0
    delta: float = 0.5
    theta: float = math.pi


class DualHopf:
    """
    Dos osciladores Hopf acoplados para trípodes alternados.
    """

    def __init__(self, params: HopfParams, dt: float):
        self.p = params
        self.dt = float(dt)
        self.x = np.array([0.1, -0.1], dtype=np.float64)
        self.y = np.array([0.0, 0.0], dtype=np.float64)

    def step(self, omega: float) -> Tuple[float, float]:
        x1, x2 = float(self.x[0]), float(self.x[1])
        y1, y2 = float(self.y[0]), float(self.y[1])

        r1sq = x1 * x1 + y1 * y1
        r2sq = x2 * x2 + y2 * y2

        d1 = y2 * math.cos(self.p.theta) - x2 * math.sin(self.p.theta)
        d2 = y1 * math.cos(self.p.theta) - x1 * math.sin(self.p.theta)

        x1_dot = self.p.alpha * (self.p.mu - r1sq) * x1 - omega * y1
        y1_dot = omega * x1 + self.p.alpha * (self.p.mu - r1sq) * y1 + self.p.delta * d1

        x2_dot = self.p.alpha * (self.p.mu - r2sq) * x2 - omega * y2
        y2_dot = omega * x2 + self.p.alpha * (self.p.mu - r2sq) * y2 + self.p.delta * d2

        self.x[0] += self.dt * x1_dot
        self.y[0] += self.dt * y1_dot
        self.x[1] += self.dt * x2_dot
        self.y[1] += self.dt * y2_dot

        return float(self.y[0]), float(self.y[1])