# -*- coding: utf-8 -*-
from dataclasses import dataclass
import numpy as np


@dataclass
class GaitGenome:
    # Hopf
    alpha: float
    mu: float
    delta: float
    theta: float

    # Marcha base
    A1_base: float
    A2_base: float
    A3_base: float

    # Postura base
    hip0: float
    knee0: float
    ankle0: float
    hip_spread: float

    # omega
    omega_min: float
    omega_max: float

    # knobs
    k_stride: float
    k_turn: float
    k_lift: float

    # giro por skew
    phi_skew_max: float = 0.0


class ActionAdapter:
    """
    Convierte [g, tau, lift] -> parámetros globales de marcha.
    Robot radial: no se usa separación left/right.
    """

    def __init__(self, genome: GaitGenome):
        self.g = genome

    def map_highlevel(self, g: float, tau: float, lift: float):
        g = float(np.clip(g, 0.0, 1.0))
        tau = float(np.clip(tau, -1.0, 1.0))
        lift = float(np.clip(lift, 0.0, 1.0))

        omega = self.g.omega_min + g * (self.g.omega_max - self.g.omega_min)

        # zancada global
        A1 = self.g.A1_base * (1.0 + self.g.k_stride * (g - 0.5))

        # lift global
        lift_scale = 1.0 + self.g.k_lift * lift
        A2 = self.g.A2_base * lift_scale
        A3 = self.g.A3_base * lift_scale

        # giro por skew de fase
        phi_skew = self.g.phi_skew_max * tau

        return {
            "omega": float(omega),
            "A1": float(A1),
            "A2": float(A2),
            "A3": float(A3),
            "phi_skew": float(phi_skew),
        }