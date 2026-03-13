# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RichCommand:
    vx_cmd: float
    wz_cmd: float
    step_height: float
    step_length: float
    clearance: float
    gait_id: float   # 0 tripod, 1 ripple, 2 wave
    gait_mix: float  # fine tuning continuo en [-1, 1]