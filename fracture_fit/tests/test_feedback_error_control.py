"""Regression: lhs_013 (W fresh broad search) force/hazard non-convergence.

Production failure: 'step retries exhausted: coupled force/hazard iteration
not converged' at step 96, K=375.9. Root cause: the pinned native operator
freezes constitutive coefficients over a fixed 0.1 s feedback substep. Above
K=374.13 retained content in a second bin sees positive effective stress and
release/capture/internal stress respond on nanosecond scales, so the fixed
substep books an O(substep) spurious opening and lands on a damped branch.

The fixture is the exact pre-step tip state written by the failing run.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

import experimental_fits.literature_ct.model as ct_model
from experimental_fits.expanded_literature import projected_bulk_fresh_refit as fresh
from experimental_fits.expanded_literature.w2024_adapter import simulate_w2024

FIXTURE = Path(__file__).parent / "fixtures" / "lhs013_release_burst_state.json"


class _Captured(BaseException):
    pass


@pytest.fixture(scope="module")
def lhs013():
    fx = json.loads(FIXTURE.read_text())
    original = ct_model.initialize_state

    def capture(*args, **kwargs):
        raise _Captured(original(*args, **kwargs))

    ct_model.initialize_state = capture
    try:
        simulate_w2024("W2024_fig13_recrystallized_RT", fx["meta"]["x"],
                       fresh.settings("W", "broad"),
                       opening_family="exp_log_tail_scaled")
    except _Captured as captured:
        state = captured.args[0]
    finally:
        ct_model.initialize_state = original
    for key, value in fx["state"].items():
        if isinstance(value, dict):
            current = getattr(state, key)
            setattr(state, key, np.asarray(value["array"], dtype=current.dtype)
                    .reshape(value["shape"]))
        else:
            setattr(state, key, value)
    return state, fx["meta"]


def _opening(state, K, T, duration):
    start = state.ast_transport_upl_m
    state.advance_time(duration, K, T)
    return state.ast_transport_upl_m - start


def _resolved_reference(state, K, T, duration, h0=1e-14, growth=1.05):
    """Same operator, geometric substeps from 1e-14 s (converged to <0.5%)."""
    start = state.ast_transport_upl_m
    t = 0.0
    h = h0
    while t < duration:
        step = min(h, duration - t)
        state._advance_spatial_step_unchecked(step, K, T)
        t += step
        h *= growth
    return state.ast_transport_upl_m - start


def test_below_release_onset_all_integrators_agree_on_zero_opening(lhs013):
    state, meta = lhs013
    for enable in (False, True):
        z = copy.deepcopy(state)
        if enable:
            z.enable_feedback_error_control(1e-3)
        assert _opening(z, meta["K_below"], meta["T_K"], 1e-3) == 0.0


def test_error_control_resolves_lhs013_release_transient(lhs013):
    state, meta = lhs013
    K, T, duration = meta["K_above"], meta["T_K"], 1e-3
    reference = _resolved_reference(copy.deepcopy(state), K, T, duration)
    assert reference > 1e-3  # a real ~6 m/s plastic-flow branch, not zero

    legacy = _opening(copy.deepcopy(state), K, T, duration)
    # Documents the production defect: fixed-substep result is far off.
    assert abs(legacy - reference) > reference

    controlled_state = copy.deepcopy(state)
    controlled_state.enable_feedback_error_control(1e-3)
    controlled = _opening(controlled_state, K, T, duration)
    assert abs(controlled - reference) < 0.02 * reference
    assert controlled_state.ast_feedback_error_steps < 2000


def test_error_control_rtol_is_validated(lhs013):
    state, _ = lhs013
    z = copy.deepcopy(state)
    for bad in (0.0, 1.0, -1e-3, float("nan")):
        with pytest.raises(ValueError):
            z.enable_feedback_error_control(bad)


def test_default_settings_keep_archived_checkpoint_identity():
    fields = ct_model.checkpoint_signature_settings(ct_model.Settings())
    assert "feedback_error_rtol" not in fields
    assert "force_bracket_fallback" not in fields
    on = ct_model.checkpoint_signature_settings(
        ct_model.Settings(feedback_error_rtol=1e-3, force_bracket_fallback=True))
    assert on["feedback_error_rtol"] == 1e-3 and on["force_bracket_fallback"] is True


# lhs_013 DC(T) displacement-control stiffness at the failing step:
# dK/dF = 372.0776/32925 MPa sqrt(m)/N and C = 1.2489e-8 m/N.
DK_DUPL = (372.0776 / 32925.0) / 1.2489e-8


def test_force_coupled_substeps_arrest_the_avalanche_as_a_load_drop(lhs013):
    state, meta = lhs013
    K_start, T = meta["K_above"] + 0.5, meta["T_K"]
    frozen = copy.deepcopy(state)
    frozen.enable_feedback_error_control(1e-3)
    runaway = _opening(frozen, K_start, T, 1e-3)

    def coupled_opening(duration):
        z = copy.deepcopy(state)
        z.enable_feedback_error_control(1e-3)
        u0 = z.ast_transport_upl_m
        z._K_provider = lambda s, t: K_start - DK_DUPL * max(s.ast_transport_upl_m - u0, 0.0)
        opened = _opening(z, K_start, T, duration)
        del z._K_provider
        return opened

    short, long = coupled_opening(1e-3), coupled_opening(1e-2)
    assert runaway > 1e-3
    # The avalanche is a finite load drop: it flows below the static onset
    # (hysteresis), then arrests. K stays far above zero and a 10x longer
    # step adds little opening.
    assert 0.0 < short < runaway / 10
    assert K_start - DK_DUPL * long > 150.0
    assert long < 1.2 * short


def test_force_coupling_without_error_control_fails_closed(lhs013):
    state, meta = lhs013
    z = copy.deepcopy(state)
    z._K_provider = lambda s, t: meta["K_above"]
    with pytest.raises(ValueError):
        z.advance_time(1e-3, meta["K_above"], meta["T_K"])


def test_shear_wave_glide_bound_limits_glide_and_scales_encounter(lhs013):
    from experimental_fits.literature_ct.materials import shear_wave_speed_m_s
    state, meta = lhs013
    c = shear_wave_speed_m_s(state.c.G_Pa, "W2024_fig13_recrystallized_RT")
    assert 2500 < c < 3200  # W: sqrt(G/19250 kg/m^3)
    K = meta["K_above"]
    free = state.local_rates(K, meta["T_K"])
    bounded_state = copy.deepcopy(state)
    bounded_state.enable_glide_speed_bound(c)
    bounded = bounded_state.local_rates(K, meta["T_K"])
    v_free = np.abs(free["peierls_velocity_m_s"])
    assert v_free.max() > c  # the production state was supersonic
    assert np.abs(bounded["peierls_velocity_m_s"]).max() <= c * (1 + 1e-12)
    slow = v_free <= c
    for key in ("peierls_velocity_m_s", "velocity_m_s", "encounter_s"):
        assert np.array_equal(np.asarray(bounded[key])[slow], np.asarray(free[key])[slow])
    fast = ~slow
    ratio = np.asarray(bounded["encounter_s"])[fast] / np.asarray(free["encounter_s"])[fast]
    assert np.allclose(ratio, c / v_free[fast])
    for key in ("taylor_completion_s", "tau_eff_Pa", "emission_drive_Pa"):
        assert np.array_equal(np.asarray(bounded[key]), np.asarray(free[key]))


def test_unknown_material_density_fails_closed():
    from experimental_fits.literature_ct.materials import mass_density_kg_m3
    assert mass_density_kg_m3("CuAl25_IG0_D") == 8860.
    assert mass_density_kg_m3("CrMnFeCoNi_recrystallized") == 7900.
    with pytest.raises(ValueError):
        mass_density_kg_m3("Unobtainium_1")


def test_vanishing_log_tail_barrier_is_a_typed_physical_error():
    from experimental_fits.literature_ct.materials import BarrierlessCleavageError, material
    from experimental_fits.literature_ct.model import NATIVE, load_native, historical_start
    fx = json.loads(FIXTURE.read_text())
    mods, _ = load_native(NATIVE)
    base, _, _ = historical_start(NATIVE, mods[2], mods[3].CommonPhysics)
    candidate = material(base, 293.15, fx["meta"]["x"], "W2024_fig13_recrystallized_RT",
                         opening_family="exp_log_tail_scaled")
    assert np.all(candidate.cleavage.barrier_eV(np.array([1e8]), 293.15) > 0)
    with pytest.raises(BarrierlessCleavageError):
        candidate.cleavage.barrier_eV(np.array([1e16]), 293.15)
    assert issubclass(BarrierlessCleavageError, ValueError)  # old handlers still catch it


def test_runs_finish_options_are_opt_in_and_bundled_for_the_refit():
    from experimental_fits.expanded_literature import projected_bulk_fresh_refit as fresh
    names = ("feedback_error_rtol", "force_bracket_fallback", "force_coupled_substeps",
             "glide_speed_bound", "ligament_opening_limit")
    default = ct_model.checkpoint_signature_settings(fresh.settings("W", "broad"))
    assert not any(name in default for name in names)
    robust = fresh.settings("W", "broad", robust=True)
    assert robust.ligament_opening_limit and robust.force_coupled_substeps
    assert robust.glide_speed_bound == "shear_wave" and robust.feedback_error_rtol == 1e-3
    with pytest.raises(ValueError):
        ct_model.initialize_state(None, None, None, None,
                                  ct_model.Settings(force_coupled_substeps=True))


def _coupled(state, K_start, T, rtol, duration):
    z = copy.deepcopy(state)
    z.enable_feedback_error_control(rtol)
    u0 = z.ast_transport_upl_m
    provider = lambda s, t: K_start - DK_DUPL * max(s.ast_transport_upl_m - u0, 0.0)
    z._K_provider = provider
    opened = _opening(z, K_start, T, duration)
    K_end = provider(z, z.time_s)
    del z._K_provider
    return opened, K_end, z


def test_implicit_force_coupling_converges_the_arrest_K(lhs013):
    """The arrest K is what the fit sees; it must not depend on rtol.

    Explicit coupling (K read at the substep start) gave 240.2 / 246.8
    MPa sqrt(m) at rtol 1e-3 / 1e-2 against a converged 246.3. Implicit
    coupling gives 246.44 at 1e-3.
    """
    state, meta = lhs013
    K_start, T = meta["K_above"] + 0.5, meta["T_K"]
    _, K_tight, _ = _coupled(state, K_start, T, 2e-4, 2e-3)
    opened, K_loose, z = _coupled(state, K_start, T, 1e-3, 2e-3)
    assert opened > 0 and K_tight < K_start - 100.0
    assert abs(K_loose - K_tight) < 0.5


def test_implicit_substep_satisfies_end_state_force_balance(lhs013):
    state, meta = lhs013
    K_start, T = meta["K_above"] + 0.5, meta["T_K"]
    z = copy.deepcopy(state)
    u0 = z.ast_transport_upl_m
    provider = lambda s, t: K_start - DK_DUPL * max(s.ast_transport_upl_m - u0, 0.0)
    calls = []
    original = type(z)._advance_spatial_step_unchecked

    def spy(self, h, K, T_K):
        calls.append(K)
        return original(self, h, K, T_K)

    type(z)._advance_spatial_step_unchecked = spy
    try:
        # Across the flow onset a 1e-6 s substep books ~8 um at once: the
        # force balance has no root there and the substep must be rejected.
        with pytest.raises(ArithmeticError):
            copy.deepcopy(z)._implicit_force_substep(1e-6, z.time_s + 1e-6, provider, T)
        calls.clear()
        z.enable_feedback_error_control(1e-3)
        z._implicit_force_substep(1e-8, z.time_s + 1e-8, provider, T)
    finally:
        type(z)._advance_spatial_step_unchecked = original
    # The last K used is the K of the END state, within the controller tolerance.
    assert abs(calls[-1] - provider(z, z.time_s)) <= 1e-3 * K_start
    assert z.ast_transport_upl_m > u0


def test_both_ct_controllers_apply_the_physical_stop_rules():
    import inspect
    from experimental_fits.literature_ct import model, unload_model
    for module, name in ((model, "simulate"), (unload_model, "simulate_unload")):
        source = inspect.getsource(getattr(module, name))
        assert "physical_ligament_opening_limit" in source, name
        assert "physical_barrierless_cleavage" in source, name


def test_refit_cache_digest_covers_the_tip_integrator_and_material_laws():
    hashes, _ = fresh.source_digest()
    names = {Path(path).as_posix() for path in hashes}
    for tail in ("ast2018/spatial.py", "literature_ct/materials.py",
                 "literature_ct_log_tail/materials.py",
                 "literature_ct_log_tail/materials_scaled.py"):
        assert any(name.endswith(tail) for name in names), tail


def test_coupled_tip_advance_ignores_the_passed_K(lhs013):
    """The CT trial reuses one replay per renewal path under force coupling.

    That is exact only if the K argument never reaches the tip operator
    when a provider is set; this pins that invariant.
    """
    state, meta = lhs013
    K_start, T = meta["K_above"] + 0.5, meta["T_K"]
    results = []
    for passed_K in (0.0, K_start, 900.0):
        z = copy.deepcopy(state)
        z.enable_feedback_error_control(1e-3)
        u0 = z.ast_transport_upl_m
        z._K_provider = lambda s, t: K_start - DK_DUPL * max(s.ast_transport_upl_m - u0, 0.0)
        z.advance_time(1e-4, passed_K, T)
        del z._K_provider
        results.append((z.ast_transport_upl_m, z.mobile_m2.copy(), z.retained_m2.copy()))
    for other in results[1:]:
        assert other[0] == results[0][0]
        assert np.array_equal(other[1], results[0][1])
        assert np.array_equal(other[2], results[0][2])


def test_state_snapshot_shares_frozen_parameters_and_copies_state(lhs013):
    from experimental_fits.ast2018.spatial import _state_snapshot
    state, _ = lhs013
    provider = object()
    fields = dict(state.__dict__, _K_provider=provider)
    snap = _state_snapshot(fields)
    assert snap["p"] is state.p and snap["c"] is state.c
    assert snap["_K_provider"] is provider
    assert snap["mobile_m2"] is not state.mobile_m2
    assert np.array_equal(snap["mobile_m2"], state.mobile_m2)
