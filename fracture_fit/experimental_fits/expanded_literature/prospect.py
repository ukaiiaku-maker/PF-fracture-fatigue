"""Early prospect score for an unfinished W2024 R-curve run (search tooling).

Objective/diagnostic only: no rate law, barrier or material input changes.

The final assessment (cross_system_stateful_refit.assess) scores a complete
run with cost = rms^2 + 0.35 rise^2 + 0.5 shape^2 over the measured curve.
This module evaluates the SAME cost on a prospective curve built from the
history so far:

* measured points at or below the current extension use the predicted curve;
* beyond it, before a growth trend exists, the next reported point cannot lie
  below the present K under rising displacement, so the prospective value is
  max(K_now, measured) -- optimistic, penalising only excess magnitude;
* once the crack has passed the second measured extension, the apparent
  trend (a linear tangent over the recent part of the predicted curve,
  floored at K_now) is extrapolated, which carries magnitude, slope and
  curvature of the response so far. Points inside the initiation burst
  (below half the first measured extension) are excluded from the trend;
  three points just after initiation give arbitrary slopes;
* for a run that has ENDED without full support (final=True) there is no
  future loading to be optimistic about: unsupported points continue the
  trend if one exists, else stay flat at the last reported K.

The prospect is a likelihood screen, not a bound, and is reported with its
components so a rejected run remains auditable.
"""
from __future__ import annotations

from math import sqrt

import numpy as np

from .data import spacing_weights

TREND_POINTS = 3


def curve_cost(x, y, pred, weights):
    """Exactly the per-curve cost term of the final assessment."""
    weights = np.asarray(weights, float)
    weights = weights / weights.sum()
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    mean = max(float(np.sum(weights * np.abs(y))), 1e-30)
    residual = pred - y
    rms = float(np.sqrt(np.sum(weights * residual ** 2)) / mean)
    rise = float(((pred[-1] - pred[0]) - (y[-1] - y[0])) / mean)
    centered = residual - float(weights @ residual)
    shape = float(np.sqrt(np.sum(weights * centered ** 2)) / mean)
    return dict(cost=rms ** 2 + .35 * rise ** 2 + .5 * shape ** 2,
                rms_over_mean=rms, rise_error_over_mean=rise,
                shape_rms_over_mean=shape)


def _reported_points(history, cfg):
    from .w2024_adapter import w2024_observed_curve
    values = w2024_observed_curve(dict(history=history, expanded_config=cfg))
    return values[:, 0], values[:, 1]


def prospect(history, cfg, observations, *, final=False):
    """Prospective final cost of a run from its history so far."""
    if not history:
        return dict(cost=None, mode="no_history")
    xp, yp = _reported_points(history, cfg)
    x_now, K_now = float(xp[-1]), float(yp[-1])
    measured = sorted({float(row["crack_extension_m"])
                       for rows in observations.values() for row in rows})
    growth = xp >= .5 * measured[0]
    trend = None
    if (x_now >= measured[min(1, len(measured) - 1)]
            and int(np.sum(growth)) >= TREND_POINTS):
        gx, gy = xp[growth], yp[growth]
        recent = max(TREND_POINTS, len(gx) // 2)
        slope, intercept = np.polyfit(gx[-recent:], gy[-recent:], 1)
        trend = (float(slope), float(intercept))
    curves, terms = [], []
    for label, rows in observations.items():
        x = np.asarray([row["crack_extension_m"] for row in rows], float)
        y = np.asarray([row["value_SI"] for row in rows], float)
        pred = np.empty_like(y)
        seen = x <= x_now
        if np.any(seen):
            pred[seen] = np.interp(x[seen], xp, yp)
        ahead = ~seen
        if trend is None and final:
            pred[ahead] = K_now
            mode = "final_flat"
        elif trend is None:
            pred[ahead] = np.maximum(K_now, y[ahead])
            mode = "magnitude_bound"
        else:
            pred[ahead] = np.maximum(K_now, trend[0] * x[ahead] + trend[1])
            mode = "trend_extrapolation"
        term = curve_cost(x, y, pred, spacing_weights(rows))
        terms.append(term["cost"])
        curves.append(dict(curve=label, supported_points=int(np.sum(seen)),
                           points=len(rows), **term))
    return dict(cost=float(np.mean(terms)), mode=mode, K_now=K_now,
                extension_now_m=x_now, trend=trend, curves=curves)
