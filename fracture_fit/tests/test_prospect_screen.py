"""Early prospect screen for W2024 R-curve search runs (objective tooling).

Production failure: 66 of 122 candidates in the 20261120 fresh W search ran
to drive-domain, wall or step limits at K far above the measured 4.5-8.9
MPa sqrt(m) R-curve and were ranked as tied 'support 0'. The screen scores
the initial response with the final assessment's own cost and stops runs
that cannot produce a good fit.
"""
from math import sqrt

import numpy as np
import pytest

import experimental_fits.expanded_literature.cross_system_stateful_refit as stateful
from experimental_fits.expanded_literature import projected_bulk_refit as core
from experimental_fits.expanded_literature.cross_system_stateful_refit import grouped_observations
from experimental_fits.expanded_literature.prospect import prospect
from experimental_fits.expanded_literature.w2024_adapter import (
    ct_K_shape, dct_K_shape, w2024_config)

CONDITION = "W2024_fig13_recrystallized_RT"


@pytest.fixture(scope="module")
def setup():
    cfg = w2024_config(CONDITION)
    observations = grouped_observations(CONDITION)
    return cfg, observations


def _history(cfg, points):
    """Rows whose reported K (paper convention) equals the given (x, K)."""
    g = cfg["geometry"]
    shape = ct_K_shape if g["kind"] == "C(T)" else dct_K_shape
    rows = []
    for extension, K in points:
        alpha = (g["a0_nominal_m"] + extension) / g["W_m"]
        force = K * g["B_m"] * sqrt(g["W_m"]) / float(shape(alpha))
        rows.append(dict(extension_m=float(extension), force_N=float(force),
                         K_el_MPa_sqrt_m=K / 1e6))
    return rows


def _measured(observations):
    rows = next(iter(observations.values()))
    return (np.array([r["crack_extension_m"] for r in rows]),
            np.array([r["value_SI"] for r in rows]))


def test_full_history_prospect_equals_the_final_assessment_cost(setup, monkeypatch):
    cfg, observations = setup
    x, y = _measured(observations)
    xs = np.linspace(0, 1.05 * x[-1], 60)
    curve = 1.3 * np.interp(xs, x, y) + 4e5 * np.sin(xs / x[-1] * 7)
    history = _history(cfg, zip(xs, curve))
    monkeypatch.setattr(stateful, "summarize_history", lambda h: {})
    final = stateful.assess(dict(history=history, status="complete",
                                 expanded_config=cfg), observations, "K_R_reported")
    assert final["full_support"]
    assert prospect(history, cfg, observations)["cost"] == pytest.approx(final["cost"], rel=1e-12)


def test_no_growth_below_the_data_cannot_be_rejected(setup):
    cfg, observations = setup
    history = _history(cfg, [(0.0, K) for K in np.linspace(0, 4e6, 20)])
    verdict = prospect(history, cfg, observations)
    assert verdict["mode"] == "magnitude_bound" and verdict["cost"] == 0.0


def test_no_growth_far_above_the_data_is_rejected(setup):
    cfg, observations = setup
    history = _history(cfg, [(0.0, K) for K in np.linspace(0, 30e6, 20)])
    assert prospect(history, cfg, observations)["cost"] > 1.0


def test_initiation_burst_does_not_drive_the_extrapolation(setup):
    """The best completed run read cost 99 at 5% of its history before gating."""
    cfg, observations = setup
    x, y = _measured(observations)
    burst = [(0.0, 4.0e6), (1e-6, 4.4e6), (2e-6, 4.6e6), (3e-6, 4.7e6)]
    verdict = prospect(_history(cfg, burst), cfg, observations)
    assert verdict["trend"] is None and verdict["cost"] < 0.05
    # Once past the second measured point the apparent trend is used.
    grown = burst + [(xi, yi) for xi, yi in zip(x[:2], y[:2])] + [(1.05 * x[1], 1.02 * y[1])]
    later = prospect(_history(cfg, grown), cfg, observations)
    assert later["mode"] == "trend_extrapolation" and later["trend"] is not None


def test_final_mode_holds_an_ended_run_flat_at_its_last_K(setup):
    cfg, observations = setup
    history = _history(cfg, [(0.0, K) for K in np.linspace(0, 2e6, 10)])
    assert prospect(history, cfg, observations)["cost"] == 0.0
    assert prospect(history, cfg, observations, final=True)["cost"] > 0.3


def test_rank_orders_unfinished_runs_by_graded_cost():
    complete = dict(full_support=True, cost=0.4)
    near = dict(full_support=False, support_fraction=0., prospect_cost=0.2)
    far = dict(full_support=False, support_fraction=0., prospect_cost=2e4)
    unknown = dict(full_support=False, support_fraction=.5)
    order = sorted([unknown, far, near, complete], key=core.rank)
    assert order == [complete, near, far, unknown]


def test_screen_is_opt_in_and_set_in_the_robust_bundle():
    from experimental_fits.expanded_literature import projected_bulk_fresh_refit as fresh
    from experimental_fits.literature_ct.model import Settings, checkpoint_signature_settings
    assert "prospect_reject_cost" not in checkpoint_signature_settings(Settings())
    assert fresh.settings("W", "broad", robust=True).prospect_reject_cost == 1.0


def test_real_hopeless_candidate_is_stopped_within_a_few_steps():
    """lhs_009 previously ran 252 steps to the K=1000 drive limit (89 s)."""
    from experimental_fits.expanded_literature import projected_bulk_fresh_refit as fresh
    from experimental_fits.expanded_literature.w2024_adapter import simulate_w2024
    x = [88.09675932075199, 4.685484828691591, 0.7253240434921959, 35.934774697686535,
         -1.4171682835419612, 38.618420937503764, 1.5508060622146234,
         3.0798819397175654, 1.5687725875886018]
    result = simulate_w2024(CONDITION, x, fresh.settings("W", "broad", robust=True),
                            opening_family="exp_log_tail_scaled")
    assert result["status"] == "prospect_rejected"
    assert len(result["history"]) <= 20
    assert result["prospect"]["cost"] > 1.0
    assert result["prospect"]["reject_cost"] == 1.0
    graded = core.assessment("W", result)
    assert core.rank(graded)[0] == 1 and graded["prospect_cost"] >= 1.0


def test_robust_wall_limits_do_not_censor_the_best_archived_fit():
    """Best archived W vector: 554 s under the robust package (cost 0.060)."""
    from experimental_fits.expanded_literature import projected_bulk_fresh_refit as fresh
    for stage in ("broad", "refined", "confirmation"):
        archived = fresh.settings("W", stage).wall_limit_s
        robust = fresh.settings("W", stage, robust=True).wall_limit_s
        assert robust == fresh.ROBUST_WALL_FACTOR * archived and robust > 554.
