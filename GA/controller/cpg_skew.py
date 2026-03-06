# -*- coding: utf-8 -*-
import math


class PhaseSkewer:
    """
    Aproxima y(t + Δφ/ω) ≈ y*cos(Δφ) + x*sin(Δφ)
    usando (x,y) del Hopf.
    """

    @staticmethod
    def apply(y: float, x: float, dphi: float) -> float:
        if dphi == 0.0:
            return y
        c, s = math.cos(dphi), math.sin(dphi)
        return y * c + x * s