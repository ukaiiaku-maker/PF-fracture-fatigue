"""Moving-frame 1-D projection of the production v9.11 bulk update.

This module does not replace the signed crack-tip state.  It adds an optional
continuum bulk state whose operator order matches ``bulk_same_pt_km``:

    half mobile/retained exchange -> thermodynamic plastic event ->
    Kocks--Mecking storage/recovery -> half exchange.

The missing 2-D equilibrium problem is represented explicitly by a declared
K-dominant, Schmid-equivalent stress projection.  Accumulated equivalent
plastic strain relaxes the local trial stress, so the projected state cannot
keep producing strain at a fixed load after the elastic trial stress has been
exhausted.  No fitted shielding multiplier is introduced.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

KB_EV_PER_K = 8.617333262145e-5


@dataclass(frozen=True)
class ProjectedBulkConfig:
    bins: int = 64
    length_m: float = 75e-6
    initial_retained_m2: float = 5e12
    forest_floor_m2: float = 5e12
    k_store: float = math.sqrt(2.0)
    k_dyn: float = 1.0
    thermo_event_strain: float = 1e-4
    equivalent_strain_factor: float = 1.0 / math.sqrt(3.0)
    # Existing production FEM default from configure_sharp_overlay; this is a
    # fixed stress-resolution support, not a fitted material length.
    stress_resolution_m: float = 1.2e-6
    travel_m: float = 1e-3
    # Out-of-plane height of the projected bulk strip.  None keeps the
    # archived convention (physics.active_strip_width_m, i.e. the grain-size
    # front width).  This is a declared plastic-zone geometry choice.
    strip_width_m: float | None = None

    def validate(self) -> None:
        values = asdict(self)
        if self.bins < 4:
            raise ValueError("projected bulk grid requires at least four bins")
        for key, value in values.items():
            if key == "bins" or (key == "strip_width_m" and value is None):
                continue
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"projected bulk {key} must be positive and finite")


def _arrhenius(surface, stress_Pa, T_K, prefactor_s):
    barrier = np.asarray(surface.barrier_eV(np.maximum(stress_Pa, 0.0), T_K), float)
    return max(float(prefactor_s), 0.0) * np.exp(
        np.clip(-barrier / (KB_EV_PER_K * max(float(T_K), 1e-12)), -700.0, 0.0)
    )


def exact_exchange(mobile, retained, encounter_s, release_s, dt_s):
    """Exact conservative two-state exchange used by the 2-D controller."""
    mobile = np.maximum(np.asarray(mobile, float), 0.0)
    retained = np.maximum(np.asarray(retained, float), 0.0)
    encounter = np.maximum(np.asarray(encounter_s, float), 0.0)
    release = np.maximum(np.asarray(release_s, float), 0.0)
    if not (mobile.shape == retained.shape == encounter.shape == release.shape):
        raise ValueError("bulk exchange arrays must have identical shapes")
    if dt_s <= 0:
        return mobile.copy(), retained.copy(), 0.0, 0.0
    total = mobile + retained
    rate = encounter + release
    equilibrium = np.divide(encounter, rate, out=np.zeros_like(rate), where=rate > 0) * total
    decay = np.exp(-np.minimum(rate * float(dt_s), 700.0))
    retained_new = np.clip(equilibrium + (retained - equilibrium) * decay, 0.0, total)
    mobile_new = total - retained_new
    trapped = float(np.sum(np.maximum(retained_new - retained, 0.0)))
    released = float(np.sum(np.maximum(retained - retained_new, 0.0)))
    return mobile_new, retained_new, trapped, released


def translate_piecewise_constant(field, shift_m, dx_m, *, far_fill=0.0):
    """Conservatively sample ``old(x + shift)`` on the unchanged FV grid."""
    source = np.asarray(field, float)
    if source.ndim != 1 or dx_m <= 0 or shift_m < 0:
        raise ValueError("invalid moving-frame translation")
    n = source.size
    length = n * dx_m
    out = np.empty_like(source)
    shift = float(shift_m)
    for j in range(n):
        left = j * dx_m + shift
        right = left + dx_m
        integral = 0.0
        inside_left = max(left, 0.0)
        inside_right = min(right, length)
        if inside_right > inside_left:
            first = max(int(math.floor(inside_left / dx_m)), 0)
            last = min(int(math.floor((inside_right - 1e-15 * dx_m) / dx_m)), n - 1)
            for i in range(first, last + 1):
                overlap = max(min(inside_right, (i + 1) * dx_m) - max(inside_left, i * dx_m), 0.0)
                integral += source[i] * overlap
        outside = dx_m - max(inside_right - inside_left, 0.0)
        integral += float(far_fill) * outside
        out[j] = integral / dx_m
    return out


class ProjectedBulkState:
    """Continuum bulk state attached to the translating crack-tip frame."""

    mode = "projected_bulk_same_pt_km"

    def __init__(self, candidate, physics, specimen, config: ProjectedBulkConfig):
        config.validate()
        self.p = candidate
        self.physics = physics
        self.specimen = specimen
        self.config = config
        self.dx_m = config.length_m / config.bins
        self.n_material_cells = int(math.ceil((config.length_m + config.travel_m) /
                                              self.dx_m)) + 1
        self.material_x_m = ((np.arange(self.n_material_cells, dtype=float) + 0.5) *
                             self.dx_m)
        self.extension_m = 0.0
        self.mobile_m2 = np.zeros(self.n_material_cells, dtype=float)
        self.retained_m2 = np.full(self.n_material_cells,
                                   config.initial_retained_m2, dtype=float)
        self.equivalent_plastic_strain = np.zeros(self.n_material_cells, dtype=float)
        self.cumulative_plastic_u_m = 0.0
        self.external_plastic_work_J = 0.0
        self.dissipated_plastic_work_J = 0.0
        self.storage_added_integral_m = 0.0
        self.dynamic_recovery_removed_integral_m = 0.0
        self.exchange_trapped_integral_m = 0.0
        self.exchange_released_integral_m = 0.0
        self.translation_exit_integral_m = 0.0
        self.translation_inflow_integral_m = 0.0
        self.accepted_equivalent_strain_volume_m3 = 0.0
        self.maximum_hazard = 0.0
        self.calls = 0
        self.last = self._empty_diagnostic()

    def _empty_diagnostic(self):
        return dict(max_external_equivalent_stress_Pa=0.0,
                    max_effective_equivalent_stress_Pa=0.0,
                    max_peierls_rate_s=0.0,max_taylor_release_rate_s=0.0,
                    max_thermo_hazard=0.0,accepted_plastic_u_increment_m=0.0,
                    accepted_external_work_increment_J=0.0,
                    accepted_dissipation_increment_J=0.0)

    @property
    def strip_width_m(self):
        if self.config.strip_width_m is not None:
            return float(self.config.strip_width_m)
        return float(self.physics.active_strip_width_m)

    @property
    def cell_volume_m3(self):
        return (self.specimen.B_m * self.strip_width_m * self.dx_m)

    @property
    def x_m(self):
        """Current material-cell centres relative to the translating tip."""
        return self.material_x_m - self.extension_m

    def _active_overlap_m(self):
        left = self.material_x_m - 0.5 * self.dx_m - self.extension_m
        right = left + self.dx_m
        return np.maximum(np.minimum(right, self.config.length_m) -
                          np.maximum(left, 0.0), 0.0)

    def _rates(self, effective_stress_Pa, T_K, active=None):
        """v9.11 ``bulk_same_pt_km`` rates (EmissionDerivedPeierlsTaylorModel v9.6).

        Peierls and single-hit Taylor rates are detailed-balance net rates
        (forward minus the zero-stress reverse rate).  Taylor completion is the
        uncapped mean gamma-completion rate ``single / order`` with no renewal
        window, identical to v9.6 ``taylor_completion_rates`` and to the native
        v9.13 tip state.
        """
        forest = np.maximum(self.retained_m2, self.config.forest_floor_m2)
        spacing = 1.0 / (2.0 * np.sqrt(forest))
        jump = spacing
        stress = np.maximum(np.asarray(effective_stress_Pa, float), 0.0)
        p_surface = self.p.peierls.surface(self.p.emission)
        peierls_stress = self.p.peierls.stress_fraction * stress
        peierls_forward = _arrhenius(p_surface, peierls_stress, T_K, self.p.peierls.nu0_s)
        peierls_reverse = _arrhenius(p_surface, np.zeros(1), T_K, self.p.peierls.nu0_s)[0]
        peierls = np.maximum(peierls_forward - peierls_reverse, 0.0)
        t_surface = self.p.taylor.surface(self.p.emission)
        phi = spacing / max(float(self.physics.b_m), 1e-30)
        if np.isfinite(float(self.physics.taylor_phi_max)):
            phi = np.minimum(phi, float(self.physics.taylor_phi_max))
        taylor_stress = self.p.taylor.stress_fraction * stress * phi
        single_forward = _arrhenius(t_surface, taylor_stress, T_K, self.p.taylor.nu0_s)
        single_reverse = _arrhenius(t_surface, np.zeros(1), T_K, self.p.taylor.nu0_s)[0]
        corr_length = self.p.taylor_corr_scale / (
            2.0 * math.sqrt(max(self.p.taylor_corr_rho_c_m2, 1e-300)))
        order = 1.0 + 2.0 * corr_length * np.sqrt(forest)
        release = np.maximum(single_forward - single_reverse, 0.0) / order
        encounter = (max(float(self.physics.encounter_efficiency), 0.0) *
                     jump * peierls * np.sqrt(forest))
        if active is not None:
            active = np.asarray(active, bool)
            peierls = np.where(active, peierls, 0.0)
            release = np.where(active, release, 0.0)
            encounter = np.where(active, encounter, 0.0)
        return forest, jump, peierls, release, encounter

    def projected_external_stress_Pa(self, K_MPa_sqrt_m, tip_radius_m):
        # Exact finite-volume average of K/sqrt(2*pi*(r+x)).  Point sampling
        # at a cell centre creates a mesh-dependent active stress as the first
        # cell approaches the singular tip.
        left = self.material_x_m - 0.5 * self.dx_m - self.extension_m
        right = left + self.dx_m
        active_left = np.maximum(left, 0.0)
        active_right = np.minimum(right, self.config.length_m)
        overlap = np.maximum(active_right - active_left, 0.0)
        radius = max(float(tip_radius_m), 1e-30)
        support = float(self.config.stress_resolution_m)
        plateau = (2.0 * (math.sqrt(radius + support) - math.sqrt(radius)) /
                   support / math.sqrt(2.0 * math.pi))
        below = np.maximum(np.minimum(active_right, support) - active_left, 0.0)
        above_left = np.maximum(active_left, support)
        above = np.where(active_right > above_left,
            2.0 * (np.sqrt(radius + np.maximum(active_right,0.0)) -
                   np.sqrt(radius + np.maximum(above_left,0.0))) /
            math.sqrt(2.0 * math.pi), 0.0)
        average_kernel = np.divide(plateau * below + above, overlap,
                                   out=np.zeros_like(overlap), where=overlap > 0)
        singular = max(float(K_MPa_sqrt_m), 0.0) * 1e6 * average_kernel
        schmid = max(abs(float(v)) for v in self.physics.emission_schmid_factors)
        # Equivalent uniaxial stress producing the same maximum resolved shear.
        return math.sqrt(3.0) * schmid * singular

    def advance_time(self, dt_s, K_MPa_sqrt_m, T_K, tip_radius_m, a_m):
        dt = max(float(dt_s), 0.0)
        self.calls += 1
        if dt == 0:
            self.last = self._empty_diagnostic()
            return 0.0
        external = self.projected_external_stress_Pa(K_MPa_sqrt_m, tip_radius_m)
        overlap = self._active_overlap_m()
        active = overlap > 0
        G = max(float(self.specimen.shear_modulus_Pa), 1e-30)
        relaxation = 3.0 * G * math.sqrt(2.0 / 3.0) * self.equivalent_plastic_strain
        effective = np.maximum(external - relaxation, 0.0)

        _, jump0, peierls0, release0, encounter0 = self._rates(effective, T_K, active)
        self.mobile_m2, self.retained_m2, trapped0, released0 = exact_exchange(
            self.mobile_m2, self.retained_m2, encounter0, release0, 0.5 * dt)

        _, jump, peierls, _, _ = self._rates(effective, T_K, active)
        dot_ep_kin = (self.config.equivalent_strain_factor * self.mobile_m2 *
                      abs(float(self.physics.b_m)) * jump * peierls)
        hazard = np.clip(dot_ep_kin * dt / self.config.thermo_event_strain, 0.0, 80.0)
        probability = 1.0 - np.exp(-hazard)
        dgamma_eq = 0.999 * effective / (3.0 * G)
        dep_max = dgamma_eq / math.sqrt(2.0 / 3.0)
        dep = probability * dep_max
        effective_after = np.maximum(effective - 3.0 * G * math.sqrt(2.0 / 3.0) * dep, 0.0)

        total = self.mobile_m2 + self.retained_m2
        forest = np.maximum(self.retained_m2, self.config.forest_floor_m2)
        storage = (self.config.k_store * np.sqrt(forest) /
                   max(abs(float(self.physics.b_m)), 1e-30) * dep)
        self.mobile_m2 += storage
        removal = np.minimum(self.config.k_dyn * total * dep,
                             self.mobile_m2 + self.retained_m2)
        fraction = np.divide(removal, self.mobile_m2 + self.retained_m2,
                             out=np.zeros_like(removal),
                             where=(self.mobile_m2 + self.retained_m2) > 0)
        self.mobile_m2 *= 1.0 - fraction
        self.retained_m2 *= 1.0 - fraction

        _, _, _, release1, encounter1 = self._rates(effective_after, T_K, active)
        self.mobile_m2, self.retained_m2, trapped1, released1 = exact_exchange(
            self.mobile_m2, self.retained_m2, encounter1, release1, 0.5 * dt)

        self.equivalent_plastic_strain += dep
        unit_external = np.divide(external, max(float(K_MPa_sqrt_m), 0.0),
                                  out=np.zeros_like(external),
                                  where=np.full(external.shape, K_MPa_sqrt_m > 0))
        unit_force_K = self.specimen.geometry_factor(a_m) * 1e-6
        volumes = self.specimen.B_m * self.strip_width_m * overlap
        du = float(np.sum(unit_external * unit_force_K * dep * volumes))
        force = (float(K_MPa_sqrt_m) * 1e6 / self.specimen.geometry_factor(a_m)
                 if K_MPa_sqrt_m > 0 else 0.0)
        external_work = force * du
        dissipation = float(np.sum(0.5 * (effective + effective_after) * dep * volumes))
        self.cumulative_plastic_u_m += du
        self.external_plastic_work_J += external_work
        self.dissipated_plastic_work_J += dissipation
        self.storage_added_integral_m += float(np.sum(storage) * self.dx_m)
        self.dynamic_recovery_removed_integral_m += float(np.sum(removal) * self.dx_m)
        self.exchange_trapped_integral_m += (trapped0 + trapped1) * self.dx_m
        self.exchange_released_integral_m += (released0 + released1) * self.dx_m
        self.accepted_equivalent_strain_volume_m3 += float(np.sum(dep * volumes))
        self.maximum_hazard = max(self.maximum_hazard, float(np.max(hazard)))
        self.last = dict(max_external_equivalent_stress_Pa=float(np.max(external)),
                         max_effective_equivalent_stress_Pa=float(np.max(effective)),
                         max_peierls_rate_s=float(np.max(peierls)),
                         max_taylor_release_rate_s=float(np.max(release1)),
                         max_thermo_hazard=float(np.max(hazard)),
                         accepted_plastic_u_increment_m=du,
                         accepted_external_work_increment_J=external_work,
                         accepted_dissipation_increment_J=dissipation)
        return du

    def translate_tip(self, da_m):
        da = max(float(da_m), 0.0)
        if da == 0:
            return
        old_overlap = self._active_overlap_m()
        total = self.mobile_m2 + self.retained_m2
        self.extension_m += da
        if self.extension_m + self.config.length_m > self.n_material_cells * self.dx_m + 1e-12:
            raise ArithmeticError("projected bulk specimen-fixed domain exhausted")
        new_overlap = self._active_overlap_m()
        self.translation_exit_integral_m += float(np.sum(total * np.maximum(old_overlap-new_overlap,0.0)))
        self.translation_inflow_integral_m += float(
            self.config.initial_retained_m2 * np.sum(np.maximum(new_overlap-old_overlap,0.0)))

    def summary(self):
        overlap=self._active_overlap_m();active=overlap>0
        weights=overlap/max(float(np.sum(overlap)),1e-30)
        return dict(mode=self.mode,projection="K-dominant maximum-Schmid equivalent stress",
                    operator="v9.11 half-exchange/event/Kocks-Mecking/half-exchange",
                    stress_resolution_m=self.config.stress_resolution_m,
                    stress_resolution_provenance=(
                        "production configure_sharp_overlay default tip_h_fine=1.2e-6 m"),
                    static_recovery="not active: alloy melting/diffusion data absent from fit records",
                    frame="specimen-fixed material cells; no crack-event remap",
                    strip_width_m=self.strip_width_m,
                    bins=self.config.bins,material_cells=self.n_material_cells,
                    length_m=self.config.length_m,dx_m=self.dx_m,
                    extension_m=self.extension_m,
                    mobile_mean_m2=float(np.sum(weights*self.mobile_m2)),
                    mobile_max_m2=float(np.max(self.mobile_m2[active])),
                    retained_mean_m2=float(np.sum(weights*self.retained_m2)),
                    retained_max_m2=float(np.max(self.retained_m2[active])),
                    equivalent_plastic_strain_max=float(np.max(self.equivalent_plastic_strain[active])),
                    cumulative_plastic_u_m=self.cumulative_plastic_u_m,
                    external_plastic_work_J=self.external_plastic_work_J,
                    dissipated_plastic_work_J=self.dissipated_plastic_work_J,
                    storage_added_integral_m=self.storage_added_integral_m,
                    dynamic_recovery_removed_integral_m=self.dynamic_recovery_removed_integral_m,
                    exchange_trapped_integral_m=self.exchange_trapped_integral_m,
                    exchange_released_integral_m=self.exchange_released_integral_m,
                    translation_exit_integral_m=self.translation_exit_integral_m,
                    translation_inflow_integral_m=self.translation_inflow_integral_m,
                    maximum_hazard=self.maximum_hazard,**self.last)

    def capture(self):
        return dict(config=asdict(self.config),
                    arrays=dict(mobile_m2=self.mobile_m2.tolist(),
                                retained_m2=self.retained_m2.tolist(),
                                equivalent_plastic_strain=self.equivalent_plastic_strain.tolist()),
                    scalars={key:value for key,value in self.__dict__.items()
                             if isinstance(value,(int,float)) and key not in {"dx_m"}},
                    last=self.last)

    def restore(self, payload):
        if payload["config"] != asdict(self.config):
            raise ValueError("projected bulk checkpoint configuration differs")
        for key, values in payload["arrays"].items():
            value = np.asarray(values, float)
            if value.shape != (self.n_material_cells,):
                raise ValueError(f"projected bulk checkpoint shape differs: {key}")
            setattr(self, key, value)
        for key, value in payload["scalars"].items():
            setattr(self, key, value)
        self.last = dict(payload["last"])


def advance_tip_and_bulk(tip_state, bulk_state, duration_s, da_m, K0, K1, T_K,
                         extension_m, steps, a0_m):
    """One shared fixed schedule; time evolution precedes translation."""
    max_tip = max(float(tip_state.c.moving_tip_cfl) * float(tip_state.dx), 1e-30)
    max_bulk = max(float(bulk_state.dx_m), 1e-30)
    if steps < 1 or da_m / steps > min(max_tip, max_bulk) * (1.0 + 1e-12):
        raise ArithmeticError("shared tip/bulk translation schedule violates CFL")
    dt = max(float(duration_s), 0.0) / steps
    da = max(float(da_m), 0.0) / steps
    old_override = tip_state._emission_geometry_extension_override_m
    tip_state._emission_geometry_extension_override_m = max(float(extension_m), 0.0)
    tip_state.begin_diagnostic_interval()
    try:
        for j in range(steps):
            fraction = (j + 0.5) / steps
            Kmid = K0 + fraction * (K1 - K0)
            current_a = a0_m + extension_m + fraction * da_m
            if dt > 0:
                provider = getattr(tip_state, "_K_provider", None)
                if provider is None:
                    tip_state.advance_time(dt, Kmid, T_K)
                    K_bulk = Kmid
                else:
                    # Force-coupled step: the tip resolves K(t) internally;
                    # the bulk sees the mean live K over this part.
                    K_start = provider(tip_state, tip_state.time_s)
                    tip_state.advance_time(dt, Kmid, T_K)
                    K_bulk = .5 * (K_start + provider(tip_state, tip_state.time_s))
                bulk_state.advance_time(dt, K_bulk, T_K, tip_state.tip_radius_m(), current_a)
            if da > 0:
                tip_state.translate_tip(da)
                bulk_state.translate_tip(da)
    finally:
        tip_state._emission_geometry_extension_override_m = old_override
    tip_state.interval_tip_radius_end_m = tip_state.tip_radius_m()
    tip_state.interval_tip_radius_max_m = max(
        float(tip_state.interval_tip_radius_max_m), float(tip_state.interval_tip_radius_end_m))
