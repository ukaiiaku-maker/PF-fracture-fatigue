"""Small, explicit CT reference operators for the literature handoff.

All inputs and outputs are SI. These are observation/elastic reference functions,
not a constitutive model, a fit, a finite-element solver, or a qualified large-
scale-yielding crack-tip stress field. Sources: ASTM E399 compact-specimen
relations; Gludovatz et al. 2016, Methods Eqs.1-5. No Ast geometry is used.
"""
from math import sqrt


def _alpha(a_m, W_m):
    if not (W_m > 0 and 0 < a_m < W_m):
        raise ValueError("Require 0 < absolute crack length a < specimen W")
    return a_m / W_m


def ct_K_shape(alpha):
    """Dimensionless standard CT stress-intensity shape f(alpha)."""
    if not .2 <= alpha < 1:
        raise ValueError("CT K shape used only for 0.2 <= a/W < 1")
    return ((2 + alpha) / (1 - alpha)**1.5 *
            (.886 + 4.64 * alpha - 13.32 * alpha**2 + 14.72 * alpha**3 - 5.6 * alpha**4))


def ct_K_el_Pa_sqrt_m(P_N, a_m, W_m, B_m, B_N_m=None):
    """Standard CT elastic K, with paper's side-groove thickness correction."""
    B_N_m = B_m if B_N_m is None else B_N_m
    if not (P_N >= 0 and 0 < B_N_m <= B_m):
        raise ValueError("Require tensile load and 0 < BN <= B")
    return P_N * ct_K_shape(_alpha(a_m, W_m)) / sqrt(B_m * B_N_m * W_m)


def ct_CMOD_shape(alpha):
    """Dimensionless mouth-compliance q; NOT a K shape function.

    This is the expression printed as RM60 Eq.4. It belongs in mouth
    compliance, not in K. Only the standard integral-knife-edge gauge is implied.
    """
    if not .2 <= alpha < 1:
        raise ValueError("CMOD shape used only for 0.2 <= a/W < 1")
    return 19.75 / (1 - alpha)**2 * (.5 + .192 * alpha + 1.385 * alpha**2 - 2.919 * alpha**3 + 1.842 * alpha**4)


def Eprime_plane_strain(E_Pa, nu):
    if not (E_Pa > 0 and -1 < nu < .5):
        raise ValueError("Invalid isotropic elastic constants")
    return E_Pa / (1 - nu**2)


def ct_CMOD_compliance_m_per_N(a_m, W_m, B_m, Eprime_Pa):
    if B_m <= 0 or Eprime_Pa <= 0:
        raise ValueError("Thickness and effective modulus must be positive")
    return ct_CMOD_shape(_alpha(a_m, W_m)) / (Eprime_Pa * B_m)


def crconi_alpha_from_loadline_u(u):
    """Gludovatz2016 Eq.1, rotation-corrected load-line compliance variable."""
    return 1.000196 - 4.06319*u + 11.242*u*u - 106.043*u**3 + 464.335*u**4 - 650.677*u**5


def crconi_loadline_compliance_m_per_N(a_m, W_m, B_m, B_N_m, E_Pa):
    """Invert paper Eq.1/2; uses E, not Eprime, exactly as printed.

    This is corrected specimen load-line compliance, not actuator compliance.
    Missing finite-rotation histories must remain an explicit approximation.
    No claim of standard certification outside the paper's geometry is made.
    """
    alpha = _alpha(a_m, W_m)
    if not (.2 <= alpha <= .95 and 0 < B_N_m <= B_m and E_Pa > 0):
        raise ValueError("Outside declared reference-operator geometry")
    lo, hi = 0.0, .3
    for _ in range(80):
        mid = (lo + hi) / 2
        if crconi_alpha_from_loadline_u(mid) > alpha:
            lo = mid
        else:
            hi = mid
    u = (lo + hi) / 2
    B_e = B_m - (B_m - B_N_m)**2 / B_m
    return (1/u - 1)**2 / (B_e * E_Pa)


def crconi_Jpl_increment_N_per_m(Jpl_previous, delta_Apl_J, a_previous_m, a_current_m, W_m, B_N_m):
    """Paper Eq.5 on accepted states; plastic area is work-conjugate P dvpl_LL.

    Does not manufacture plastic area from total crosshead work. Negative
    increments are not silently clipped; the caller must audit work balance.
    A step too large for the recurrence must be subdivided, not capped.
    """
    _alpha(a_previous_m, W_m)
    _alpha(a_current_m, W_m)
    if a_current_m < a_previous_m or B_N_m <= 0:
        raise ValueError("Require nonnegative advance and positive net thickness")
    b = W_m - a_previous_m
    eta, gamma = 2 + .522*b/W_m, 1 + .76*b/W_m
    correction = 1 - gamma*(a_current_m - a_previous_m)/b
    if correction <= 0:
        raise ValueError("Subdivide crack-advance step for the J recurrence")
    return (Jpl_previous + eta*delta_Apl_J/(B_N_m*b)) * correction


def total_J_N_per_m(K_el_Pa_sqrt_m, Jpl_N_per_m, Eprime_Pa):
    return K_el_Pa_sqrt_m**2 / Eprime_Pa + Jpl_N_per_m


def equivalent_K_J_Pa_sqrt_m(J_N_per_m, Eprime_Pa):
    """Dependent diagnostic; never an independent datum or automatic tip drive."""
    if J_N_per_m < 0 or Eprime_Pa <= 0:
        raise ValueError("Invalid J or effective modulus")
    return sqrt(Eprime_Pa * J_N_per_m)


def actuator_equilibrium_force_N(actuator_displacement_m, plastic_loadline_displacement_m,
                                 specimen_loadline_compliance_m_per_N, machine_compliance_m_per_N=0):
    if specimen_loadline_compliance_m_per_N <= 0 or machine_compliance_m_per_N < 0:
        raise ValueError("Invalid specimen or machine compliance")
    return max(0.0, (actuator_displacement_m - plastic_loadline_displacement_m) /
               (specimen_loadline_compliance_m_per_N + machine_compliance_m_per_N))
