"""Finite-volume average of the same CT K-dominant unit-load work field.

Only the virtual-work quadrature changes. The native local resolved stresses,
barriers, transport law, event thresholds, and initial state are unchanged.
"""
from __future__ import annotations

from math import pi, sqrt
import numpy as np

from ..ast2018.mechanics import unit_force_resolved_stress as point_projection
from ..literature_ct.specimen import CTSpecimen


def ct_cell_average_unit_stress(specimen, a_m, radius_m, x_m, drive_factors):
    x = np.asarray(x_m, dtype=float)
    if not isinstance(specimen, CTSpecimen) or x.ndim != 1 or len(x) < 2:
        return point_projection(specimen, a_m, radius_m, x_m, drive_factors)
    dx = x[1] - x[0]
    if dx <= 0 or not np.allclose(x, (np.arange(len(x))+.5)*dx, rtol=1e-10, atol=0):
        raise ValueError('CT work projection needs a uniform finite-volume grid')
    r = max(float(radius_m), 1e-30)
    lower = r + x - dx/2
    upper = r + x + dx/2
    # Exact cell mean of 1/sqrt(r+x); stable rationalized expression.
    average = 2 / (np.sqrt(upper) + np.sqrt(lower))
    factors = np.asarray(drive_factors, dtype=float)
    return (np.abs(factors)[..., None] * specimen.geometry_factor(a_m) /
            sqrt(2*pi) * average)
