"""Source-qualified physical-growth subset of copper potential-drop traces.

The original records stay intact. Low-temperature CuCrZr apparent extension is
an observation diagnostic because the source reports extensive blunting there.
"""
from __future__ import annotations

from .selection import copper_correlated_curve_groups


def physical_growth_groups():
    selected={}
    for key,rows in copper_correlated_curve_groups().items():
        condition=key[1]
        if 'CuCrZr_F_' in condition and ('_20C' in condition or '_100C' in condition):
            continue
        selected[key]=rows
    return selected


def apparent_blunting_diagnostics():
    return {key:rows for key,rows in copper_correlated_curve_groups().items()
            if 'CuCrZr_F_' in key[1] and ('_20C' in key[1] or '_100C' in key[1])}
