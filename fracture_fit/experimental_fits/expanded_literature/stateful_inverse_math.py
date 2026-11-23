"""Conditional inverse coordinates for the unchanged spatial Arrhenius model.

These functions initialize searches. They neither prescribe a crack path nor
replace the native state evolution or experimental J observer.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log, pi, sqrt

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import gammainc, gammaincinv, gammaln


class ConditionalPathError(ValueError):
    """A target guide and a frozen native state cannot share the controller."""

    def __init__(self,message,diagnostics):
        super().__init__(message)
        self.diagnostics=diagnostics


@dataclass(frozen=True)
class Clock:
    attempt_s: float
    correlation_s: float
    hits: float
    increment_m: float

    def validate(self) -> None:
        if not all(isfinite(v) and v > 0 for v in
                   (self.attempt_s, self.correlation_s, self.hits,
                    self.increment_m)):
            raise ValueError("positive finite clock coordinates required")


def effective_rate_s(barrier_over_kT: float, clock: Clock) -> float:
    """Exactly the native cooperative completion rate for positive barriers."""
    clock.validate()
    if not isfinite(barrier_over_kT) or barrier_over_kT <= 0:
        raise ValueError("positive finite barrier required")
    z = clock.attempt_s * clock.correlation_s * exp(-barrier_over_kT)
    return float(gammainc(clock.hits, z) / clock.correlation_s)


def barrier_for_rate_over_kT(rate_s: float, clock: Clock) -> float:
    """Invert the cooperative clock without an artificial low-rate floor.

    For tiny probabilities the inverse gamma underflows; the first term of its
    small-z expansion is evaluated in log space. The branch is reached only
    where the neglected relative correction is below floating-point accuracy.
    """
    clock.validate()
    probability = rate_s * clock.correlation_s
    if not isfinite(rate_s) or rate_s <= 0 or not 0 < probability < 1:
        raise ValueError("required rate lies outside open cooperative domain")
    max_probability = float(gammainc(clock.hits,
                                     clock.attempt_s * clock.correlation_s))
    if probability >= max_probability:
        raise ValueError("required rate needs a nonpositive barrier")
    if probability < 1e-200:
        log_z = (log(probability) + gammaln(clock.hits + 1)) / clock.hits
    else:
        z = float(gammaincinv(clock.hits, probability))
        if z <= 0 or not isfinite(z):
            raise ArithmeticError("inverse gamma did not return finite exposure")
        log_z = log(z)
    barrier = log(clock.attempt_s * clock.correlation_s) - log_z
    if barrier <= 0 or not isfinite(barrier):
        raise ValueError("required rate needs a nonpositive barrier")
    return float(barrier)


def clock_sensitivity(barrier_over_kT: float, clock: Clock) -> dict[str, float]:
    """Log-rate response to barrier, attempt frequency and correlation time."""
    rate = effective_rate_s(barrier_over_kT, clock)
    z = clock.attempt_s * clock.correlation_s * exp(-barrier_over_kT)
    p = rate * clock.correlation_s
    chi = exp(clock.hits * log(z) - z - gammaln(clock.hits) - log(p))
    return dict(rate_s=rate, exposure=z, completion_probability=p,
                chi=chi, dlograte_dbarrier=-chi,
                dlograte_dlogattempt=chi, dlograte_dlogcorrelation=chi-1)


def opening_over_kT(stress_Pa, x, *, exp_a: float, exp_n: float):
    """The existing EXP plus continuing log tail in dimensionless units."""
    x = np.asarray(x, float)
    if x.shape != (9,) or not np.all(np.isfinite(x)):
        raise ValueError("nine finite coordinates required")
    sigma = np.asarray(stress_Pa, float)
    if np.any(sigma < 0) or not np.all(np.isfinite(sigma)):
        raise ValueError("finite nonnegative stresses required")
    g0, gf, log_exp, B, log_tail = x[0], x[1], x[2], x[7], x[8]
    if not 0 < gf < g0 or B < 0 or exp_a < 0 or exp_n <= 0:
        raise ValueError("invalid opening coordinates")
    exp_scale = 10**log_exp * 1e9
    tail_scale = 10**log_tail * 1e9
    q = exp_a * (sigma / exp_scale)**exp_n
    g = gf + (g0-gf) * np.exp(-q) - B * np.log1p((sigma/tail_scale)**2)
    return float(g) if np.ndim(g) == 0 else g


def opening_logstress_slope(stress_Pa, x, *, exp_a: float, exp_n: float):
    """Return -d(G/kT)/d(log stress), the positive activation slope."""
    sigma = np.asarray(stress_Pa, float)
    x = np.asarray(x, float)
    if np.any(sigma <= 0):
        raise ValueError("positive stress required for log slope")
    exp_scale = 10**x[2] * 1e9
    tail_scale = 10**x[8] * 1e9
    q = exp_a * (sigma/exp_scale)**exp_n
    slope = (x[0]-x[1])*np.exp(-q)*exp_n*q + \
        x[7]*2*sigma*sigma/(tail_scale*tail_scale+sigma*sigma)
    return float(slope) if np.ndim(slope) == 0 else slope


def pivot_tail_proposal(x, pivot_stress_Pa: float, new_tail_over_kT: float,
                        new_tail_scale_Pa: float, bounds, *,
                        exp_a: float, exp_n: float,
                        domain_stress_Pa) -> np.ndarray:
    """Change stress slope while preserving the barrier at a visited pivot."""
    old = np.asarray(x, float)
    b = np.asarray(bounds, float)
    if old.shape != (9,) or b.shape != (9, 2):
        raise ValueError("nine-coordinate vector and bounds required")
    if pivot_stress_Pa <= 0 or new_tail_scale_Pa <= 0:
        raise ValueError("positive pivot and tail scale required")
    candidate = old.copy()
    old_L = np.log1p((pivot_stress_Pa/(10**old[8]*1e9))**2)
    new_L = np.log1p((pivot_stress_Pa/new_tail_scale_Pa)**2)
    delta = new_tail_over_kT*new_L-old[7]*old_L
    candidate[0] += delta
    candidate[1] += delta
    candidate[7] = new_tail_over_kT
    candidate[8] = np.log10(new_tail_scale_Pa/1e9)
    if np.any(candidate < b[:, 0]) or np.any(candidate > b[:, 1]):
        raise ValueError("pivot proposal exceeds original fit bounds")
    domain = np.asarray(domain_stress_Pa, float)
    if np.any(opening_over_kT(domain, candidate,
                             exp_a=exp_a, exp_n=exp_n) <= 0):
        raise ValueError("pivot proposal leaves positive-barrier domain")
    before = opening_over_kT(pivot_stress_Pa, old,
                             exp_a=exp_a, exp_n=exp_n)
    after = opening_over_kT(pivot_stress_Pa, candidate,
                            exp_a=exp_a, exp_n=exp_n)
    if abs(after-before) > 1e-10*max(1, abs(before)):
        raise ArithmeticError("pivot barrier was not preserved")
    return candidate


def height_slope_proposal(x, pivot_stress_Pa: float,
                          new_EXP_scale_Pa: float,
                          target_logstress_slope: float, bounds, *,
                          exp_a: float, exp_n: float,
                          domain_stress_Pa) -> np.ndarray:
    """Solve legal G0/floor coordinates for a visited height and slope.

    The logarithmic tail and its onset remain unchanged. This is an exact
    reparameterization of the existing EXP plus continuing-tail surface, not
    an independent barrier or fitted fracture law.
    """
    old=np.asarray(x,float)
    b=np.asarray(bounds,float)
    if old.shape!=(9,) or b.shape!=(9,2) or pivot_stress_Pa<=0 or \
            new_EXP_scale_Pa<=0 or target_logstress_slope<=0:
        raise ValueError('positive pivot/scale/slope and nine-coordinate bounds required')
    sigma=float(pivot_stress_Pa)
    new_scale=float(new_EXP_scale_Pa)
    q=exp_a*(sigma/new_scale)**exp_n
    e=np.exp(-q)
    denominator=e*exp_n*q
    if denominator<=1e-12:
        raise ValueError('EXP term is inactive at the proposed stress scale')
    tail_scale=10**old[8]*1e9
    L=np.log1p((sigma/tail_scale)**2)
    tail_slope=old[7]*2*sigma*sigma/(tail_scale*tail_scale+sigma*sigma)
    amplitude=(target_logstress_slope-tail_slope)/denominator
    if amplitude<=0:
        raise ValueError('target slope is below the retained tail contribution')
    height=float(opening_over_kT(sigma,old,exp_a=exp_a,exp_n=exp_n))
    candidate=old.copy()
    candidate[2]=np.log10(new_scale/1e9)
    candidate[1]=height+old[7]*L-amplitude*e
    candidate[0]=candidate[1]+amplitude
    if np.any(candidate<b[:,0]) or np.any(candidate>b[:,1]) or \
            candidate[1]>=candidate[0]:
        raise ValueError('height/slope projection exceeds original bounds')
    domain=np.asarray(domain_stress_Pa,float)
    if np.any(opening_over_kT(domain,candidate,exp_a=exp_a,exp_n=exp_n)<=0):
        raise ValueError('projection leaves positive-barrier domain')
    got_height=float(opening_over_kT(sigma,candidate,
                                    exp_a=exp_a,exp_n=exp_n))
    got_slope=float(opening_logstress_slope(sigma,candidate,
                                          exp_a=exp_a,exp_n=exp_n))
    if abs(got_height-height)>1e-10*max(1,abs(height)) or \
            abs(got_slope-target_logstress_slope)>1e-10*max(1,abs(target_logstress_slope)):
        raise ArithmeticError('height/slope projection lost its pivot invariants')
    return candidate


def two_anchor_slope_proposal(x, onset_stress_Pa: float,
                              mature_stress_Pa: float,
                              new_EXP_scale_Pa: float,
                              new_tail_scale_Pa: float,
                              target_mature_logstress_slope: float,
                              bounds, *, exp_a: float, exp_n: float,
                              domain_stress_Pa,
                              onset_height_shift_over_kT: float = 0.,
                              mature_height_shift_over_kT: float = 0.) -> np.ndarray:
    """Constrain two visited barrier heights while changing the mature slope.

    At fixed EXP and tail stress scales, barrier height and log-stress slope
    are linear in ``G0``, ``Gf`` and the continuing-tail amplitude. Solving
    those three coordinates keeps the native barrier family and avoids a
    proposal that preserves the late rate but suppresses first passage.
    The optional height shifts are explicit inverse coordinates in kBT.
    """
    old = np.asarray(x, float)
    limit = np.asarray(bounds, float)
    if (old.shape != (9,) or limit.shape != (9, 2) or
            not 0 < onset_stress_Pa < mature_stress_Pa or
            new_EXP_scale_Pa <= 0 or new_tail_scale_Pa <= 0 or
            target_mature_logstress_slope <= 0):
        raise ValueError('valid anchors, scales, slope and nine bounds required')
    stresses = np.array([onset_stress_Pa, mature_stress_Pa], float)
    q = exp_a * (stresses / new_EXP_scale_Pa)**exp_n
    e = np.exp(-q)
    tail_log = np.log1p((stresses / new_tail_scale_Pa)**2)
    tail_slope = 2*mature_stress_Pa**2 / (
        new_tail_scale_Pa**2 + mature_stress_Pa**2)
    system = np.array([
        [e[0], 1-e[0], -tail_log[0]],
        [e[1], 1-e[1], -tail_log[1]],
        [e[1]*exp_n*q[1], -e[1]*exp_n*q[1], tail_slope]])
    if not np.all(np.isfinite(system)) or np.linalg.cond(system) > 1e10:
        raise ValueError('two-anchor projection is ill conditioned')
    heights = opening_over_kT(stresses, old, exp_a=exp_a, exp_n=exp_n)
    target = np.array([heights[0]+onset_height_shift_over_kT,
                       heights[1]+mature_height_shift_over_kT,
                       target_mature_logstress_slope])
    g0, gf, B = np.linalg.solve(system, target)
    candidate = old.copy()
    candidate[[0, 1, 7]] = [g0, gf, B]
    candidate[2] = np.log10(new_EXP_scale_Pa / 1e9)
    candidate[8] = np.log10(new_tail_scale_Pa / 1e9)
    if (not np.all(np.isfinite(candidate)) or
            np.any(candidate < limit[:, 0]) or
            np.any(candidate > limit[:, 1]) or
            not 0 < candidate[1] < candidate[0]):
        raise ValueError('two-anchor proposal exceeds original bounds')
    domain = np.asarray(domain_stress_Pa, float)
    if np.any(opening_over_kT(domain, candidate,
                             exp_a=exp_a, exp_n=exp_n) <= 0):
        raise ValueError('two-anchor proposal leaves positive-barrier domain')
    actual = opening_over_kT(stresses, candidate,
                             exp_a=exp_a, exp_n=exp_n)
    slope = opening_logstress_slope(mature_stress_Pa, candidate,
                                    exp_a=exp_a, exp_n=exp_n)
    if (np.max(abs(actual-target[:2])) > 1e-10*max(1., np.max(abs(target[:2]))) or
            abs(slope-target[2]) > 1e-10*max(1., abs(target[2]))):
        raise ArithmeticError('two-anchor barrier invariants failed')
    return candidate


def conditional_path(markers_extension_m, markers_J_N_m, state_extension_m,
                     state_Jpl_N_m, state_radius_m, state_shield_MPa_sqrt_m,
                     state_upl_m, specimen, loading_speed_m_s: float,
                     clock: Clock):
    """Conditional mechanics-to-rate inversion along an admissible state guide.

    Native states, not a fitted free radius curve, provide the latent fields.
    Marker interpolation is a descriptive guide only. Its derivative is never
    scored as independent data and the result is not a full dynamic solution.
    """
    a = np.asarray(state_extension_m, float)
    m = np.asarray(markers_extension_m, float)
    J = np.asarray(markers_J_N_m, float)
    if len(m) < 3 or np.any(np.diff(m) <= 0) or len(a) < 3 or \
            np.any(np.diff(a) <= 0) or a[0] < m[0] or a[-1] > m[-1]:
        raise ValueError("strictly ordered, marker-supported path required")
    if loading_speed_m_s <= 0:
        raise ValueError("positive monotonic load speed required")
    guide = PchipInterpolator(m, J)
    Jg = guide(a)
    Jpl = np.asarray(state_Jpl_N_m, float)
    r = np.asarray(state_radius_m, float)
    shield = np.asarray(state_shield_MPa_sqrt_m, float)
    upl = np.asarray(state_upl_m, float)
    if any(len(v) != len(a) for v in (Jpl,r,shield,upl)):
        raise ValueError("latent path length mismatch")
    Jel = Jg-Jpl
    if np.any(Jel <= 0) or np.any(r <= 0):
        raise ValueError("conditional path requires positive elastic J and radius")
    K = np.sqrt(specimen.Eprime_Pa*Jel)*1e-6
    absolute_a = specimen.a0_m+a
    Y = np.array([specimen.geometry_factor(v) for v in absolute_a])
    C = np.array([specimen.compliance(v)+specimen.instrument_compliance_m_per_N
                  for v in absolute_a])
    force = K*1e6/Y
    U = C*force+upl
    dU_da = PchipInterpolator(a,U).derivative()(a)
    if np.any(dU_da <= 0):
        raise ConditionalPathError(
            "conditional path cannot be traversed by monotonic loading",
            dict(extension_m=a.tolist(),required_U_m=U.tolist(),
                 dU_da=dU_da.tolist(),required_K_MPa_sqrt_m=K.tolist(),
                 required_force_N=force.tolist(),guide_J_N_m=Jg.tolist(),
                 baseline_Jpl_N_m=Jpl.tolist(),baseline_upl_m=upl.tolist()))
    sigma = np.maximum(K-shield,0)*1e6/np.sqrt(2*pi*r)
    rate = loading_speed_m_s/(dU_da*clock.increment_m)
    g = np.array([barrier_for_rate_over_kT(float(v),clock) for v in rate])
    return dict(extension_m=a,guide_J_N_m=Jg,required_K_MPa_sqrt_m=K,
                required_force_N=force,required_U_m=U,
                required_opening_stress_Pa=sigma,
                required_velocity_m_s=rate*clock.increment_m,
                required_rate_s=rate,required_barrier_over_kT=g)
