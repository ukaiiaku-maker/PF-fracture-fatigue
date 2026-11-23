"""Continuation of promising censored W search runs and seeded refinement.

Production failure: in the 20261122 robust W search lhs_029 (graded 0.31)
hit the broad-stage wall and was scored, never continued, although the
screen still judged it promising. Censored runs with a passing live
prospect are now resumed from their live checkpoint.
"""
import gzip
import json
from dataclasses import replace
from math import sqrt

import numpy as np
import pytest

from experimental_fits.expanded_literature import projected_bulk_fresh_refit as fresh
from experimental_fits.expanded_literature import projected_bulk_refit as core
from experimental_fits.expanded_literature.cross_system_stateful_refit import grouped_observations
from experimental_fits.expanded_literature.w2024_adapter import (
    ct_K_shape, dct_K_shape, w2024_config)

CONDITION = "W2024_fig13_recrystallized_RT"


def _history(cfg, points):
    g = cfg["geometry"]
    shape = ct_K_shape if g["kind"] == "C(T)" else dct_K_shape
    rows = []
    for extension, K in points:
        alpha = (g["a0_nominal_m"] + extension) / g["W_m"]
        force = K * g["B_m"] * sqrt(g["W_m"]) / float(shape(alpha))
        rows.append(dict(extension_m=float(extension), force_N=float(force),
                         K_el_MPa_sqrt_m=K / 1e6))
    return rows


@pytest.fixture(scope="module")
def curves():
    cfg = w2024_config(CONDITION)
    rows = next(iter(grouped_observations(CONDITION).values()))
    x = np.array([r["crack_extension_m"] for r in rows])
    y = np.array([r["value_SI"] for r in rows])
    good = _history(cfg, [(xi, yi) for xi, yi in zip(x[:3], y[:3])])
    poor = _history(cfg, [(0.0, K) for K in np.linspace(0, 40e6, 20)])
    return cfg, good, poor


def _fake(monkeypatch, tmp_path, cfg, outcomes):
    """Replace the isolated worker; returns the list of calls made."""
    calls = []
    live = tmp_path / "live_censored.json.gz"
    live.write_bytes(b"x")

    def isolated(case, x, setting, path, checkpoint_dir=None, resume_checkpoint=None):
        status, history = outcomes[min(len(calls), len(outcomes) - 1)]
        calls.append(dict(resume=resume_checkpoint, maximum_steps=setting.maximum_steps,
                          checkpoint_dir=checkpoint_dir))
        result = dict(status=status, history=history, elapsed_s=10.,
                      expanded_config=cfg,
                      live_checkpoint=str(live) if status in fresh.CENSORED else None)
        with gzip.open(path, "wt") as stream:
            json.dump(result, stream)
        return result
    monkeypatch.setattr(core, "isolated", isolated)
    return calls, live


def test_promising_wall_limited_run_is_resumed_until_it_ends(monkeypatch, tmp_path, curves):
    cfg, good, _ = curves
    calls, live = _fake(monkeypatch, tmp_path, cfg,
                        [("numerical_wall_limit", good), ("complete", good)])
    setting = fresh.settings("W", "broad", robust=True)
    result = fresh.continued("W", np.zeros(9), setting, tmp_path / "r.json.gz",
                             tmp_path / "ckpt")
    assert [c["resume"] for c in calls] == [None, str(live)]
    assert all(c["checkpoint_dir"] == tmp_path / "ckpt" for c in calls)
    assert result["status"] == "complete"
    assert result["continuation"]["resumed"] == 1
    assert result["continuation"]["elapsed_total_s"] == 20.
    with gzip.open(tmp_path / "r.json.gz", "rt") as stream:
        assert json.load(stream)["continuation"]["resumed"] == 1


def test_resumes_are_bounded_and_step_budget_grows(monkeypatch, tmp_path, curves):
    cfg, good, _ = curves
    calls, _ = _fake(monkeypatch, tmp_path, cfg, [("numerical_step_limit", good)])
    setting = fresh.settings("W", "broad", robust=True)
    result = fresh.continued("W", np.zeros(9), setting, tmp_path / "r.json.gz",
                             tmp_path / "ckpt")
    assert len(calls) == 1 + fresh.CONTINUATION_SEGMENTS
    assert [c["maximum_steps"] for c in calls] == [
        setting.maximum_steps * (k + 1) for k in range(len(calls))]
    assert result["continuation"]["resumed"] == fresh.CONTINUATION_SEGMENTS


def test_hopeless_or_unscreened_runs_are_not_resumed(monkeypatch, tmp_path, curves):
    cfg, good, poor = curves
    calls, _ = _fake(monkeypatch, tmp_path, cfg, [("numerical_wall_limit", poor)])
    fresh.continued("W", np.zeros(9), fresh.settings("W", "broad", robust=True),
                    tmp_path / "r.json.gz", tmp_path / "ckpt")
    assert len(calls) == 1
    # Without the screen (archived settings) there is no likelihood verdict.
    censored = dict(status="numerical_wall_limit", history=good, expanded_config=cfg,
                    live_checkpoint=str(tmp_path / "live_censored.json.gz"))
    assert fresh.continuation_verdict("W", censored, fresh.settings("W", "broad")) is None
    assert fresh.continuation_verdict("W", censored,
                                      fresh.settings("W", "broad", robust=True)) is not None
    # A missing checkpoint cannot be resumed.
    missing = dict(censored, live_checkpoint=str(tmp_path / "absent.json.gz"))
    assert fresh.continuation_verdict("W", missing,
                                      fresh.settings("W", "broad", robust=True)) is None


def test_seed_pool_keeps_provenance_and_orders_by_archived_rank(tmp_path):
    def record(label, x, cost):
        return dict(label=label, x=list(x), assessment=dict(full_support=True, cost=cost))
    base = np.array([100., 14., .2, 70., 0., 40., 1.6, 2., 2.])
    for name, rows in (("a", [record("p1", base, .3), record("p2", base + .1, .05)]),
                       ("b", [record("q1", base, .3), record("q2", base + .2, .2)])):
        (tmp_path / name / "W").mkdir(parents=True)
        (tmp_path / name / "W" / "refined_wave2.json").write_text(json.dumps(rows))
    pool = fresh.seed_pool("W", [tmp_path / "a", tmp_path / "b"], 2)
    # Duplicate vector q1 == p1 is dropped; best archived cost first.
    assert [row["label"] for row in pool] == ["p2", "q2", "p1"]
    assert pool[0]["source"].endswith("a/W/refined_wave2.json")
    rows = fresh.refinement(pool, "W", 12, 1)
    assert [label for label, _ in rows[:3]] == [
        "wave1_incumbent_00", "wave1_incumbent_01", "wave1_incumbent_02"]
    assert np.allclose(rows[0][1], base + .1)


def test_real_censored_run_resumes_onto_the_uninterrupted_trajectory(tmp_path):
    """Step-censored, checkpointed, resumed robust W run == one run.

    Verified on the archived best vector over 15+15 steps (identical; 545 s).
    The test uses the cheap lhs_009 vector with every robust numerical
    option, the screen disabled so the step budget is what censors it.
    """
    from experimental_fits.expanded_literature.w2024_adapter import simulate_w2024
    x = [88.09675932075199, 4.685484828691591, 0.7253240434921959, 35.934774697686535,
         -1.4171682835419612, 38.618420937503764, 1.5508060622146234,
         3.0798819397175654, 1.5687725875886018]
    base = replace(fresh.settings("W", "broad", robust=True), prospect_reject_cost=None)
    run = lambda steps, **kw: simulate_w2024(CONDITION, x, replace(base, maximum_steps=steps),
                                             opening_family="exp_log_tail_scaled", **kw)
    full = run(24)
    first = run(12, checkpoint_dir=tmp_path)
    assert first["status"] == "numerical_step_limit" and first["live_checkpoint"]
    second = run(24, checkpoint_dir=tmp_path, resume_checkpoint=first["live_checkpoint"])
    assert second["status"] == full["status"]
    assert json.dumps(second["history"], sort_keys=True) == json.dumps(full["history"],
                                                                        sort_keys=True)


def test_seed_pool_accepts_a_profile_vector_list(tmp_path):
    x = [100., 14., .2, 70., 0., 40., 1.6, 0., 2.]
    path = tmp_path / "profile.json"
    path.write_text(json.dumps([dict(label="B0", x=x, cost=.004, full_support=True),
                                dict(label="B9", x=x[:7] + [9., 2.], cost=None,
                                     full_support=False)]))
    pool = fresh.seed_pool("W", [path], 1)
    assert [row["label"] for row in pool] == ["B0"] and pool[0]["archived_cost"] == .004
