# -*- coding: utf-8 -*-
import math

# Aproximación angular según la geometría mostrada en tu imagen
LEG_ANGLE_DEG = {
    1: -150.0,
    2: 150.0,
    4: 90.0,
    6: 30.0,
    5: -30.0,
    3: -90.0,
}


def leg_phase_offset(leg_id: int, phi_skew: float) -> float:
    """
    Convierte un phi_skew global en un offset de fase por pata
    usando su ángulo polar alrededor del cuerpo.
    """
    ang = math.radians(LEG_ANGLE_DEG[leg_id])
    return phi_skew * math.sin(ang)