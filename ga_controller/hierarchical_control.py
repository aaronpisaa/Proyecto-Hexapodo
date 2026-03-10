# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from mapper import Mapper


LEG_NAMES = ["LF", "LM", "LH", "RF", "RM", "RH"]
LEFT_LEGS = [0, 1, 2]
RIGHT_LEGS = [3, 4, 5]


@dataclass
class HighLevelCmd:
    vx_cmd: float
    wz_cmd: float
    step_length: float
    step_height: float
    clearance: float
    gait_mix: float


@dataclass
class LowLevelOutput:
    q_des: np.ndarray         # (18,)
    phi: np.ndarray           # (6,)
    xy: np.ndarray            # (6,2)
    amps: np.ndarray          # (6,3) -> A1,A2,A3


class LowLevelCPGController:
    """
    Low-level locomotion controller:
      - integra fases phi_i
      - aplica coupling entre patas
      - traduce HighLevelCmd a amplitudes A1/A2/A3
      - usa Mapper para obtener q_des articular

    Diseñado para:
      - entrenar PPO low-level con comandos vx_cmd, wz_cmd
      - luego reutilizarse bajo un high-level policy
    """

    def __init__(
        self,
        mapper: Mapper,
        dt: float = 1.0 / 240.0,
        num_legs: int = 6,
        base_freq_hz: float = 1.2,
        turn_gain: float = 0.35,
        gait_coupling_gain: float = 2.5,
        default_tripod: bool = True,
    ):
        self.mapper = mapper
        self.dt = float(dt)
        self.num_legs = int(num_legs)
        self.base_freq_hz = float(base_freq_hz)
        self.turn_gain = float(turn_gain)
        self.gait_coupling_gain = float(gait_coupling_gain)
        self.default_tripod = bool(default_tripod)

        self.phi = np.zeros(self.num_legs, dtype=np.float32)
        self.omega = np.ones(self.num_legs, dtype=np.float32) * (2.0 * math.pi * self.base_freq_hz)

        if self.default_tripod:
            # LF, RM, LH  en fase 0
            # RF, LM, RH  en fase pi
            tripod_offsets = np.array([0.0, math.pi, 0.0, math.pi, 0.0, math.pi], dtype=np.float32)
            self.phi[:] = tripod_offsets

        # edges reducidas: vecinos izquierda/derecha + pares espejo
        self.edges = [
            (0, 1, "chain"), (1, 2, "chain"),
            (3, 4, "chain"), (4, 5, "chain"),
            (0, 3, "mirror"), (1, 4, "mirror"), (2, 5, "mirror"),
        ]

    def reset(self, randomize_phase: bool = True):
        if randomize_phase:
            self.phi = np.random.uniform(0.0, 2.0 * math.pi, size=(self.num_legs,)).astype(np.float32)
        else:
            self.phi.fill(0.0)

    @staticmethod
    def _wrap_angle(x: np.ndarray) -> np.ndarray:
        return np.mod(x, 2.0 * math.pi)

    @staticmethod
    def _gait_targets_from_mix(gait_mix: float) -> Dict[str, float]:
        """
        gait_mix in [-1, 1]:
          -1 -> tripod-ish
           0 -> ripple-ish
          +1 -> wave-ish
        """
        gait_mix = float(np.clip(gait_mix, -1.0, 1.0))

        # Mirror:
        # tripod ≈ pi
        # ripple ≈ 0.75*pi
        # wave   ≈ 0.5*pi
        if gait_mix < 0.0:
            alpha = gait_mix + 1.0  # [-1,0] -> [0,1]
            psi_mirror = (1.0 - alpha) * math.pi + alpha * (0.75 * math.pi)
            psi_chain = (1.0 - alpha) * 0.0 + alpha * (0.45 * math.pi)
        else:
            alpha = gait_mix        # [0,1]
            psi_mirror = (1.0 - alpha) * (0.75 * math.pi) + alpha * (0.5 * math.pi)
            psi_chain = (1.0 - alpha) * (0.45 * math.pi) + alpha * (0.65 * math.pi)

        return {
            "psi_mirror": psi_mirror,
            "psi_chain": psi_chain,
        }

    def _compute_leg_amplitudes(self, cmd: HighLevelCmd) -> np.ndarray:
        """
        Devuelve amps (6,3): A1,A2,A3 por pata.
        """
        amps = np.zeros((self.num_legs, 3), dtype=np.float32)

        step_length = float(np.clip(cmd.step_length, 0.05, 1.0))
        step_height = float(np.clip(cmd.step_height, 0.02, 1.0))
        clearance = float(np.clip(cmd.clearance, 0.0, 0.8))
        wz = float(np.clip(cmd.wz_cmd, -1.5, 1.5))

        for leg_id in range(self.num_legs):
            is_left = leg_id in LEFT_LEGS

            # gira modulando A1 por lado
            turn_scale = self.turn_gain * wz
            if is_left:
                a1 = step_length * (1.0 - turn_scale)
            else:
                a1 = step_length * (1.0 + turn_scale)

            a1 = float(np.clip(a1, 0.02, 1.0))
            a2 = float(np.clip(step_height + clearance, 0.02, 1.0))
            a3 = float(np.clip(0.35 * a2, 0.01, 0.5))

            amps[leg_id, 0] = a1
            amps[leg_id, 1] = a2
            amps[leg_id, 2] = a3

        return amps

    def _update_phases(
        self,
        cmd: HighLevelCmd,
        low_action: Optional[np.ndarray] = None,
    ):
        """
        low_action opcional puede modular:
          [d_freq, d_k, d_phase_bias]
        """
        d_freq = 0.0
        d_k = 0.0
        d_phase_bias = 0.0
        if low_action is not None:
            if len(low_action) >= 1:
                d_freq = float(low_action[0])
            if len(low_action) >= 2:
                d_k = float(low_action[1])
            if len(low_action) >= 3:
                d_phase_bias = float(low_action[2])

        gait_targets = self._gait_targets_from_mix(cmd.gait_mix)
        psi_mirror = gait_targets["psi_mirror"]
        psi_chain = gait_targets["psi_chain"]

        vx = float(np.clip(cmd.vx_cmd, -0.2, 1.0))
        freq_hz = self.base_freq_hz + 0.8 * vx + 0.25 * d_freq
        freq_hz = float(np.clip(freq_hz, 0.4, 3.0))

        omega = 2.0 * math.pi * freq_hz
        k = self.gait_coupling_gain + 1.0 * d_k
        k = float(np.clip(k, 0.0, 6.0))

        phi_dot = np.ones(self.num_legs, dtype=np.float32) * omega

        for (i, j, edge_type) in self.edges:
            psij = psi_mirror if edge_type == "mirror" else psi_chain

            coupling_ij = k * math.sin(float(self.phi[j] - self.phi[i] - psij))
            coupling_ji = k * math.sin(float(self.phi[i] - self.phi[j] + psij))

            phi_dot[i] += coupling_ij
            phi_dot[j] += coupling_ji

        # bias simple adicional para que PPO low-level pueda desplazar fases
        if abs(d_phase_bias) > 1e-6:
            phi_dot[LEFT_LEGS] += d_phase_bias
            phi_dot[RIGHT_LEGS] -= d_phase_bias

        self.phi = self._wrap_angle(self.phi + self.dt * phi_dot)

    def step(
        self,
        cmd: HighLevelCmd,
        low_action: Optional[np.ndarray] = None,
    ) -> LowLevelOutput:
        self._update_phases(cmd, low_action=low_action)
        amps = self._compute_leg_amplitudes(cmd)

        q_des_all = []
        xy = np.zeros((self.num_legs, 2), dtype=np.float32)

        for leg_id in range(self.num_legs):
            x = math.cos(float(self.phi[leg_id]))
            y = math.sin(float(self.phi[leg_id]))
            xy[leg_id] = [x, y]

            A1, A2, A3 = amps[leg_id]
            hip, knee, ankle = self.mapper.map(x, y, float(A1), float(A2), float(A3))
            q_des_all.extend([hip, knee, ankle])

        q_des = np.asarray(q_des_all, dtype=np.float32)
        return LowLevelOutput(q_des=q_des, phi=self.phi.copy(), xy=xy, amps=amps)