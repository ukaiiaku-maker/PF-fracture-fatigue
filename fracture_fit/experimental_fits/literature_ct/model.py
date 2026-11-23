"""Displacement-controlled CT integration of the corrected signed spatial state.

Numerical event grouping does not change the physical event length or hazard:
all unit-exponential thresholds are retained. A grouped step integrates the
state-dependent action and moves the physical field through the exact renewal
count plus the existing intra-event path convention. Intermediate event times
are not claimed exact. Group/time/space refinement is required for each selected
trajectory. group=1 localizes every first passage.
"""
from __future__ import annotations
import copy
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from math import ceil, sqrt
from pathlib import Path
import time
import numpy as np
from scipy.optimize import brentq

from ..ast2018.native import load_native,historical_start
from ..ast2018.spatial import _mechanical_state_type,_advance_coupled_fixed_schedule,_event_rate_audit
from ..ast2018.mechanics import birth_plastic_displacement
from .materials import material,physics_record,shear_wave_speed_m_s,BarrierlessCleavageError
from .observers import CTObserver
from .specimen import from_config
from .checkpoint import (capture_state, restore_state, write_checkpoint,
                         read_checkpoint, threshold_identity)
from .projected_bulk import (ProjectedBulkConfig, ProjectedBulkState,
                             advance_tip_and_bulk)

_STABLE_NATIVE = Path(__file__).resolve().parents[4] / 'ast2018_native_source_ce2bf9d4'
NATIVE = _STABLE_NATIVE if _STABLE_NATIVE.is_dir() else Path('/private/tmp/ast2018_native_source')
EVENT_M=20e-9


def threshold_pool_size(target, specimen, group):
    """Reserve independent renewal thresholds through the physical ligament.

    Growth can pass the reported resistance extent during an unload. The
    loading-envelope observer then needs the unload/reload transaction to
    finish, so a pool sized only to the reported extent can be exhausted.
    The wider pool preserves the seeded prefix exactly and does not alter any
    event rate, threshold law, or event length.
    """
    physical_extension=max(.95*specimen.W_m-specimen.a0_m,0.)
    return int(ceil(max(target,physical_extension)/EVENT_M))+max(group*4,100)


@dataclass
class Settings:
    bins:int=32
    group:int=256
    K_step_MPa:float=2.
    maximum_steps:int=12000
    wall_limit_s:float=90.
    seed:int=20261109
    initial_density_m2:float=1e12
    initial_slip_radius_m:float=100e-9
    unload_spacing_m:float=0.
    unload_coordinate:str='extension'
    unload_fraction:float=.2
    unload_speed_factor:float=1.
    unload_dwell_s:float=0.
    target_override_m:float|None=None
    maximum_elastic_K_MPa:float=1000.
    mpz_length_m:float|None=None
    source_zone_length_m:float|None=None
    blunting_length_m:float|None=None
    initial_profile_decay_length_m:float|None=None
    initial_profile_cutoff_m:float|None=None
    spatial_snapshot_extensions_m:tuple[float,...]=()
    capture_swept_shear:bool=False
    # Optional projection of the production 2-D bulk_same_pt_km sequence.
    # tip_only is exactly the archived fitting model.
    bulk_plasticity_mode:str='tip_only'
    bulk_bins:int=128
    bulk_length_m:float|None=None
    bulk_initial_density_m2:float=5e12
    bulk_k_store:float=sqrt(2.)
    bulk_k_dyn:float=1.
    bulk_thermo_event_strain:float=1e-4
    bulk_stress_resolution_m:float=1.2e-6
    # None keeps the archived grain-size strip height (declared choice).
    bulk_strip_width_m:float|None=None
    # Numerical representation only. None keeps the archived fixed native
    # feedback substep. A value enables step-doubling local-error control of
    # the tip transport/storage operator (see AstMechanicalState).
    feedback_error_rtol:float|None=None
    # Numerical representation only. When the force/hazard Picard iteration
    # fails, solve the same equilibrium by bracketing F in [0, elastic].
    force_bracket_fallback:bool=False
    # Numerical representation only. Within each trial step, recompute K from
    # the live displacement-controlled force F=(u-upl)/C at every controlled
    # tip substep instead of a frozen K0->K1 ramp, so a plastic avalanche
    # unloads the specimen (load drop) inside the step. Requires
    # feedback_error_rtol.
    force_coupled_substeps:bool=False
    # Physics (opt-in): None keeps unbounded Arrhenius glide; 'shear_wave'
    # bounds |v_glide| by sqrt(G/rho) of the declared material.
    glide_speed_bound:str|None=None
    # Model-validity stop (opt-in): end the run with a physical status once
    # the plastic load-line opening reaches the remaining ligament W-a. The
    # elastic compliance and K solutions do not describe the specimen beyond
    # this (gross-section collapse), so later "results" are not physical.
    ligament_opening_limit:bool=False
    # Search screen (opt-in, objective tooling, no physics): an adapter that
    # supplies a progress monitor stops the run once its prospective final
    # cost exceeds this value (status 'prospect_rejected').
    prospect_reject_cost:float|None=None


def checkpoint_signature_settings(settings):
    """Keep pre-ledger checkpoint identities valid in the default mode."""
    fields=asdict(settings)
    if settings.feedback_error_rtol is None:
        fields.pop('feedback_error_rtol')
    if not settings.force_bracket_fallback:
        fields.pop('force_bracket_fallback')
    if not settings.force_coupled_substeps:
        fields.pop('force_coupled_substeps')
    if settings.glide_speed_bound is None:
        fields.pop('glide_speed_bound')
    if not settings.ligament_opening_limit:
        fields.pop('ligament_opening_limit')
    if settings.prospect_reject_cost is None:
        fields.pop('prospect_reject_cost')
    if not settings.capture_swept_shear:
        fields.pop('capture_swept_shear')
    if settings.bulk_plasticity_mode=='tip_only':
        # The optional bulk implementation must not invalidate accepted
        # checkpoints from the unchanged default path.
        for name in ('bulk_plasticity_mode','bulk_bins','bulk_length_m',
                     'bulk_initial_density_m2','bulk_k_store','bulk_k_dyn',
                     'bulk_thermo_event_strain','bulk_stress_resolution_m',
                     'bulk_strip_width_m'):
            fields.pop(name)
    return fields


def initialize_projected_bulk(candidate,physics,specimen,settings,target_m):
    if settings.bulk_plasticity_mode=='tip_only':
        return None
    if settings.bulk_plasticity_mode!='projected_bulk_same_pt_km':
        raise ValueError('bulk_plasticity_mode must be tip_only or projected_bulk_same_pt_km')
    length=(float(settings.bulk_length_m) if settings.bulk_length_m is not None
            else min(float(physics.blunting_length_m),
                     .95*float(specimen.W_m)-float(specimen.a0_m)))
    config=ProjectedBulkConfig(bins=int(settings.bulk_bins),length_m=length,
        initial_retained_m2=float(settings.bulk_initial_density_m2),
        forest_floor_m2=5e12,k_store=float(settings.bulk_k_store),
        k_dyn=float(settings.bulk_k_dyn),
        thermo_event_strain=float(settings.bulk_thermo_event_strain),
        stress_resolution_m=float(settings.bulk_stress_resolution_m),
        travel_m=max(float(target_m),EVENT_M),
        strip_width_m=(None if settings.bulk_strip_width_m is None
                       else float(settings.bulk_strip_width_m)))
    return ProjectedBulkState(candidate,physics,specimen,config)


def renewal_path(action,thresholds,event_length=EVENT_M):
    n=int(np.searchsorted(thresholds,action,side='right'))
    if n>=len(thresholds):raise ArithmeticError('renewal threshold cache exhausted')
    previous=thresholds[n-1] if n else 0.
    fraction=np.clip((action-previous)/(thresholds[n]-previous),0.,1.)
    return n*event_length+event_length*fraction**.95,n


def initialize_state(spatial,candidate,physics,specimen,settings,material_id=None):
    if settings.force_coupled_substeps and settings.feedback_error_rtol is None:
        raise ValueError('force_coupled_substeps requires feedback_error_rtol')
    if settings.glide_speed_bound not in (None,'shear_wave'):
        raise ValueError("glide_speed_bound must be None or 'shear_wave'")
    state=_mechanical_state_type(spatial.EmergentGNDState,specimen,'signed_pileup')(candidate,physics)
    if settings.glide_speed_bound=='shear_wave':
        if material_id is None:
            raise ValueError('shear-wave glide bound requires the material id')
        state.enable_glide_speed_bound(shear_wave_speed_m_s(physics.G_Pa,material_id))
    # Balanced retained precrack content; no net GND at t=0. This is a declared
    # effective initial state, not a recovered fatigue history or a recovery law.
    decay=(physics.mpz_length_m/8 if settings.initial_profile_decay_length_m is None
           else float(settings.initial_profile_decay_length_m))
    if decay<=0:raise ValueError('initial profile decay length must be positive')
    profile=np.exp(-state.x/decay)
    if settings.initial_profile_cutoff_m is not None:
        profile=np.where(state.x<float(settings.initial_profile_cutoff_m),profile,0.)
    state.retained_m2[:]=settings.initial_density_m2*profile[None,None,:]/4
    state.accumulated_slip_m2[:]=profile[None,None,:]
    radius=state.tip_radius_m()-physics.r0_m
    if radius>0:
        state.accumulated_slip_m2*=max(settings.initial_slip_radius_m-physics.r0_m,0)/radius
    state.ast_section=None
    if settings.feedback_error_rtol is not None:
        state.enable_feedback_error_control(settings.feedback_error_rtol)
    if settings.capture_swept_shear:
        state.enable_swept_shear_ledger()
    return state


def coupled_K_provider(z,bz,old,old_bulk,specimen,physics,u,v,upl,a,a1,da):
    """K from the live displacement-controlled force inside one trial step.

    Same balance the trial applies at the step end, F=equilibrium(u,upl,a),
    evaluated at each controlled tip substep with the opening accrued so far
    (transport, source birth and the lagged projected bulk). Crack length
    follows the committed translation fraction toward the trial a1.
    """
    t0=float(z.time_s);x0=float(z.extension_m)
    radius=old.tip_radius_m();factors=old.emission_drive_factors()
    conversion=physics.activation_to_line_content_per_system
    def provider(state,t_abs):
        birth=birth_plastic_displacement(state.cumulative_source_activations-old.cumulative_source_activations,
                                         conversion,physics,specimen,a,radius,factors)
        bulk_u=(bz.cumulative_plastic_u_m-old_bulk.cumulative_plastic_u_m
                if bz is not None else 0.)
        up=upl+state.ast_transport_upl_m-old.ast_transport_upl_m+birth+bulk_u
        fraction=(min(max((float(state.extension_m)-x0)/da,0.),1.) if da>0 else 0.)
        at=a+fraction*(a1-a)
        F=specimen.equilibrium_force(u+v*(float(t_abs)-t0),up,at)
        return specimen.current_K_MPa_sqrt_m(max(F,0.),at)
    return provider


def accepted_observer_trial(observer,specimen,force0,force1,upl0,upl1,a0,a1):
    """Never mutate the live J/work observer before a step is accepted."""
    trial=copy.deepcopy(observer)
    trial.advance(specimen,force0,force1,upl0,upl1,a0,a1)
    return trial


def _spatial_diagnostic(state,specimen,T_K,time_s,actuator_m,force_N,extension_m,label,
                        bulk_state=None):
    """Read-only accepted-state fields; rates are instantaneous diagnostics.

    Integrated transport work is recorded by the conservative native operator
    and retained separately below. These frozen-state rates are not substituted
    for that substep work integral.
    """
    a=specimen.a0_m+extension_m
    K=specimen.current_K_MPa_sqrt_m(force_N,a)
    rates=state.local_rates(K,T_K)
    mobile=np.maximum(np.asarray(state.mobile_m2,float),0.)
    retained=np.maximum(np.asarray(state.retained_m2,float),0.)
    velocity=np.asarray(rates['velocity_m_s'],float)
    gamma=state.c.b_m*np.sum(mobile,axis=1)*velocity
    tau=np.asarray(rates['tau_eff_Pa'],float)
    shield=(np.asarray(state.c.shielding_orientation_factors,float)[:,None]
            *state.signed_gnd_m2()*state._shield_kernel[None,:])
    result=dict(label=label,actual_extension_m=float(extension_m),time_s=float(time_s),
        actuator_m=float(actuator_m),force_N=float(force_N),K_el_MPa_sqrt_m=float(K),
        x_m=state.x.tolist(),dx_m=float(state.dx),cell_area_m2=float(state.cell_area_m2),
        state_strip_width_m=float(state.state_strip_width_m),
        mobile_m2=state.mobile_m2.tolist(),retained_m2=state.retained_m2.tolist(),
        accumulated_birth_memory_m2=state.accumulated_slip_m2.tolist(),
        signed_mobile_m2=(state.mobile_m2[:,1,:]-state.mobile_m2[:,0,:]).tolist(),
        signed_retained_m2=(state.retained_m2[:,1,:]-state.retained_m2[:,0,:]).tolist(),
        signed_shielding_contribution_MPa_sqrt_m=shield.tolist(),
        signed_plastic_shear_rate_s=np.sum(gamma,axis=0).tolist(),
        absolute_plastic_shear_rate_s=np.sum(abs(gamma),axis=0).tolist(),
        effective_plastic_power_J_per_m_s_cell=(np.sum(tau*gamma,axis=0)*state.cell_area_m2).tolist(),
        dissipative_plastic_power_J_per_m_s_cell=(np.sum(np.maximum(tau*gamma,0.),axis=0)*state.cell_area_m2).tolist(),
        emission_rate_per_site_s=np.asarray(rates['emission_rate_per_site_s']).tolist(),
        source_multiplicity_per_system=float(state.source_geometry()['multiplicity_per_system']),
        cumulative_source_activations=state.cumulative_source_activations.tolist(),
        source_support_m=float(state.c.source_zone_length_m),
        source_bins=int(min(len(state.x),ceil(state.c.source_zone_length_m/state.dx))),
        shielding_kernel_MPa_sqrt_m_per_m2=state._shield_kernel.tolist(),
        cumulative=dict(emitted_per_m=float(state.ast_emitted_line_per_m),
            escaped_per_m=float(state.ast_escaped_line_per_m),
            escaped_near_per_m=float(state.ast_escaped_near_line_per_m),
            escaped_far_per_m=float(state.ast_escaped_far_line_per_m),
            captured_per_m=float(state.ast_captured_line_per_m),
            released_per_m=float(state.ast_released_line_per_m),
            recovered_per_m=float(state.ast_recovered_line_per_m),
            annihilated_per_m=float(state.ast_annihilated_line_per_m),
            translation_exit_per_m=float(state.ast_translation_exit_line_per_m),
            external_plastic_work_J_per_m=float(state.external_plastic_work_J_per_m),
            effective_plastic_work_J_per_m=float(state.effective_plastic_work_J_per_m),
            effective_plastic_dissipation_J_per_m=float(state.effective_plastic_dissipation_J_per_m)),
        interpretation='instantaneous frozen-state Orowan rates; integrated work is native substep ledger')
    if hasattr(state,'ast_swept_shear_by_system_cell'):
        result['accepted_swept_shear_by_system_cell']=state.ast_swept_shear_by_system_cell.tolist()
        result['accepted_swept_work_J_per_m_by_system_cell']=state.ast_swept_work_J_per_m_by_system_cell.tolist()
        result['accepted_swept_shear_area_generated_m2']=float(state.ast_swept_shear_area_generated_m2)
        result['accepted_swept_shear_area_exited_m2']=float(state.ast_swept_shear_area_exited_m2)
        result['accepted_swept_work_generated_J_per_m']=float(state.ast_swept_work_generated_J_per_m)
        result['accepted_swept_work_exited_J_per_m']=float(state.ast_swept_work_exited_J_per_m)
        result['accepted_swept_shear_wake_by_system_cell']=state.ast_swept_shear_wake_by_system_cell.tolist()
        result['accepted_swept_work_wake_J_per_m_by_system_cell']=state.ast_swept_work_wake_J_per_m_by_system_cell.tolist()
        result['wake_origin_a_m']=float(specimen.a0_m)
        result['wake_dx_m']=float(state.dx)
    if bulk_state is not None:
        result['projected_bulk']={**bulk_state.summary(),
            'x_m':bulk_state.x_m.tolist(),
            'mobile_m2':bulk_state.mobile_m2.tolist(),
            'retained_m2':bulk_state.retained_m2.tolist(),
            'equivalent_plastic_strain':bulk_state.equivalent_plastic_strain.tolist()}
    return result


def simulate(cfg,x,settings=None,specimen_changes=None,*,opening_family='exp_constant_floor',
             checkpoint_dir=None,checkpoint_targets_m=(),resume_checkpoint=None,
             stop_after_checkpoint=False,parameter_probe=None,
             source_site_scale=1.,blunting_coefficient=None,
             correlation_time_s=None,progress_monitor=None):
    s=settings or Settings()
    if s.unload_coordinate not in ('extension','actuator'):
        raise ValueError('unload_coordinate must be extension or actuator')
    if not 0.<s.unload_fraction<1.:
        raise ValueError('unload_fraction must be in (0,1)')
    started=time.monotonic()
    mods,receipt=load_native(NATIVE)
    base,common,_=historical_start(NATIVE,mods[2],mods[3].CommonPhysics)
    specimen=from_config(cfg,**(specimen_changes or {}))
    T=float(cfg['temperature_K'])
    candidate=material(base,T,x,cfg['material_id'],opening_family=opening_family)
    if not np.isfinite(source_site_scale) or source_site_scale<=0:
        raise ValueError('source site scale must be positive and finite')
    if source_site_scale!=1.:
        candidate=replace(candidate,rho_source0_m2=
                          candidate.rho_source0_m2*float(source_site_scale))
    if blunting_coefficient is not None:
        if not np.isfinite(blunting_coefficient) or blunting_coefficient<=0:
            raise ValueError('blunting coefficient must be positive and finite')
        candidate=replace(candidate,c_blunt=float(blunting_coefficient))
    physics=physics_record(common,specimen,cfg['material_id'],s.bins,
        mpz_length_m=s.mpz_length_m,source_zone_length_m=s.source_zone_length_m,
        blunting_length_m=s.blunting_length_m)
    if correlation_time_s is not None:
        if not np.isfinite(correlation_time_s) or correlation_time_s<=0:
            raise ValueError('correlation time must be positive and finite')
        physics=replace(physics,cleavage_correlation_time_s=float(correlation_time_s))
        physics.validate()
    target=cfg['required_extension_m'] if s.target_override_m is None else s.target_override_m
    state=initialize_state(mods[1],candidate,physics,specimen,s,cfg['material_id'])
    bulk_state=initialize_projected_bulk(candidate,physics,specimen,s,target)
    n_events=threshold_pool_size(target,specimen,s.group)
    rng=np.random.default_rng(s.seed)
    individual=rng.exponential(size=n_events)
    thresholds=np.cumsum(individual)
    action=path=extension=t=u=upl=force=0.
    count=0; observer=CTObserver();rows=[];blocks=[];spatial_snapshots=[]
    spatial_targets=tuple(sorted(float(v) for v in s.spatial_snapshot_extensions_m))
    next_spatial=0
    initial_line=float(np.sum(state.mobile_m2+state.retained_m2)*state.dx)
    speed=float(cfg['loading']['reported_speed_m_per_s'])
    next_unload=s.unload_spacing_m if s.unload_spacing_m else float('inf')
    phase='loading';return_u=unload_u=dwell_until=0.
    checkpoint_targets=tuple(sorted(float(v) for v in checkpoint_targets_m))
    next_checkpoint=0
    step_start=0
    identity=threshold_identity(individual,seed=s.seed,
        algorithm=type(rng.bit_generator).__name__,n_events=n_events)
    signature_input=dict(config=cfg,settings=checkpoint_signature_settings(s),specimen=asdict(specimen),
        material=asdict(candidate),physics=asdict(physics),native=receipt,
        event_length_m=EVENT_M,opening_family=opening_family)
    signature=hashlib.sha256(json.dumps(signature_input,sort_keys=True).encode()).hexdigest()

    if resume_checkpoint is not None:
        saved=read_checkpoint(resume_checkpoint)
        saved_input=saved['signature_input']
        comparable_saved=copy.deepcopy(saved_input)
        comparable_current=copy.deepcopy(signature_input)
        for comparable in (comparable_saved,comparable_current):
            # Wall time and the permitted step budget are numerical censors,
            # not physical input. An accepted live state may resume with more
            # compute while all geometry, material, observer and RNG inputs stay.
            comparable['settings'].pop('wall_limit_s',None)
            comparable['settings'].pop('maximum_steps',None)
        if (saved['signature']!=hashlib.sha256(json.dumps(saved_input,sort_keys=True).encode()).hexdigest()
                or json.dumps(comparable_saved,sort_keys=True)!=json.dumps(comparable_current,sort_keys=True)
                or saved['threshold_identity']!=identity):
            raise ValueError('restart physical inputs or threshold pool differ')
        restore_state(state,saved['state'])
        if (saved.get('bulk_state') is None) != (bulk_state is None):
            raise ValueError('restart projected bulk mode differs')
        if bulk_state is not None:
            bulk_state.restore(saved['bulk_state'])
        if saved['rng_state']!=rng.bit_generator.state:
            raise ValueError('post-pool RNG state differs')
        outer=saved['outer']
        action=float(outer['action']);path=float(outer['path']);extension=float(outer['extension'])
        t=float(outer['t']);u=float(outer['u']);upl=float(outer['upl']);force=float(outer['force'])
        count=int(outer['count']);initial_line=float(outer['initial_line'])
        next_unload=float(outer['next_unload']);phase=outer['phase']
        return_u=float(outer['return_u']);unload_u=float(outer['unload_u'])
        dwell_until=float(outer['dwell_until']);next_spatial=int(outer['next_spatial'])
        next_checkpoint=int(outer['next_checkpoint']);step_start=int(saved['step_next'])
        if tuple(saved['checkpoint_targets'])!=checkpoint_targets:
            raise ValueError('restart checkpoint target schedule differs')
        observer=CTObserver(**saved['observer']);rows=saved['history']
        blocks=saved['event_blocks'];spatial_snapshots=saved['spatial_snapshots']
    pulse_start_time=None
    pulse_end_time=None
    pulse_start_extension=None
    pulse_return=None
    unperturbed_candidate=candidate
    if parameter_probe is not None:
        if resume_checkpoint is None:
            raise ValueError('parameter probes require an accepted baseline checkpoint')
        channel=parameter_probe['channel']
        delta=float(parameter_probe['delta_kT'])*8.617333262145e-5*T
        if channel=='emission_H0':
            candidate=replace(candidate,emission=replace(candidate.emission,
                G00_eV=candidate.emission.G00_eV+delta))
        elif channel=='Peierls_H0':
            candidate=replace(candidate,peierls=replace(candidate.peierls,
                H0_eV=candidate.peierls.H0_eV+delta))
        elif channel=='Taylor_H0':
            candidate=replace(candidate,taylor=replace(candidate.taylor,
                H0_eV=candidate.taylor.H0_eV+delta))
        elif channel=='opening_floor':
            early=candidate.cleavage.early
            candidate=replace(candidate,cleavage=replace(candidate.cleavage,
                early=replace(early,floor_fraction=early.floor_fraction+
                    delta/early.zero_stress_eV(T))))
        else:
            raise ValueError(f'unsupported diagnostic parameter channel: {channel}')
        if delta==0 or not np.isfinite(delta):
            raise ValueError('finite nonzero diagnostic perturbation required')
        candidate.cleavage.barrier_eV(0.,T)
        candidate.emission.barrier_eV(0.,T)
        state.p=candidate
        if bulk_state is not None:
            bulk_state.p=candidate
        if 'pulse_duration_s' in parameter_probe:
            duration=float(parameter_probe['pulse_duration_s'])
            if not np.isfinite(duration) or duration<=0:
                raise ValueError('pulse duration must be finite and positive')
            pulse_start_time=t
            pulse_end_time=t+duration
            pulse_start_extension=extension

    def checkpoint_payload(step_next,requested=None):
        return dict(signature=signature,signature_input=signature_input,
            threshold_identity=identity,rng_state=rng.bit_generator.state,
            state=capture_state(state),bulk_state=(bulk_state.capture() if bulk_state else None),
            observer=asdict(observer),
            outer=dict(action=action,path=path,extension=extension,t=t,u=u,upl=upl,
                force=force,count=count,initial_line=initial_line,next_unload=next_unload,
                phase=phase,return_u=return_u,unload_u=unload_u,dwell_until=dwell_until,
                next_spatial=next_spatial,next_checkpoint=next_checkpoint),
            history=rows,event_blocks=blocks,spatial_snapshots=spatial_snapshots,
            checkpoint_targets=checkpoint_targets,step_next=step_next,
            requested_extension_m=requested,achieved_extension_m=extension)

    def checkpoint_after_accept(step_next):
        nonlocal next_checkpoint
        if checkpoint_dir is None or next_checkpoint>=len(checkpoint_targets):
            return False
        if extension<checkpoint_targets[next_checkpoint]-1e-14:
            return False
        requested=checkpoint_targets[next_checkpoint]
        next_checkpoint+=1
        payload=checkpoint_payload(step_next,requested)
        dest=Path(checkpoint_dir)/f'accepted_{requested:.6f}m.json.gz'
        write_checkpoint(dest,payload)
        return True

    def snapshot():
        nonlocal next_spatial
        a=specimen.a0_m+extension;Kel=specimen.current_K_MPa_sqrt_m(force,a)
        Jel=(Kel*1e6)**2/specimen.Eprime_Pa
        audit=_event_rate_audit(state,candidate,physics,Kel,T)
        source_geometry=state.source_geometry()
        source_rates=np.asarray(state.last_rate_initial_s,float)
        line=float(np.sum(state.mobile_m2+state.retained_m2)*state.dx)
        ledger=(initial_line+state.ast_emitted_line_per_m-line-
                state.ast_escaped_line_per_m-state.ast_recovered_line_per_m-
                state.ast_annihilated_line_per_m-state.ast_translation_exit_line_per_m)
        row=dict(time_s=t,actuator_m=u,loadline_m=u-force*specimen.instrument_compliance_m_per_N,
                 force_N=force,extension_m=extension,absolute_a_m=a,plastic_loadline_m=upl,
                 cmod_elastic_m=specimen.cmod_elastic(force,a),
                 # Plastic CMOD needs its own virtual field; deliberately unavailable.
                 cmod_total_m=None,K_el_MPa_sqrt_m=Kel,J_el_N_m=Jel,J_pl_N_m=observer.Jpl,
                 J_total_N_m=Jel+observer.Jpl,
                 K_J_MPa_sqrt_m=sqrt(max(Jel+observer.Jpl,0)*specimen.Eprime_Pa)*1e-6,
                 plastic_area_J=observer.plastic_area_J,radius_m=state.tip_radius_m(),
                 threshold_count=count,integrated_hazard=action,
                 field_path_m=path,controller_phase=phase,
                 line_balance_per_m=ledger,total_line_per_m=line,
                 birth_upl_m=state.ast_birth_upl_m,transport_upl_m=state.ast_transport_upl_m,
                 source_front_width_m=source_geometry['front_width_m'],
                 source_area_m2=source_geometry['source_area_m2'],
                 source_active_arc_factor=float(state._active_arc_factor),
                 source_site_density_per_system_m2=float(candidate.rho_source0_m2),
                 source_system_count=int(state.c.n_systems),
                 source_multiplicity_per_system=source_geometry['multiplicity_per_system'],
                 source_initial_per_site_rate_s=source_rates.tolist(),
                 source_snapshot_count_times_last_initial_rate_s=(
                     source_geometry['multiplicity_per_system']*source_rates).tolist(),
                 source_final_per_site_rate_s=np.asarray(
                     state.last_rate_final_s,float).tolist(),
                 source_last_implicit_activations=np.asarray(
                     state.last_source_activations,float).tolist(),
                 source_last_line_content=np.asarray(
                     state.last_line_content,float).tolist(),
                 source_cumulative_activations=np.asarray(
                     state.cumulative_source_activations,float).tolist(),
                 source_cumulative_line_content=np.asarray(
                     state.cumulative_line_content,float).tolist(),
                 source_activation_to_line_content=np.asarray(
                     state.c.activation_to_line_content_per_system,float).tolist(),
                 source_last_drive_Pa=np.asarray(
                     state.last_emission_drive_Pa,float).tolist(),
                 source_last_backstress_initial_Pa=np.asarray(
                     state.last_sigma_back_initial_Pa,float).tolist(),
                 source_last_effective_stress_Pa=np.asarray(
                     state.last_sigma_effective_final_Pa,float).tolist(),
                 emitted_per_m=state.ast_emitted_line_per_m,escaped_per_m=state.ast_escaped_line_per_m,
                 escaped_near_per_m=state.ast_escaped_near_line_per_m,
                 escaped_far_per_m=state.ast_escaped_far_line_per_m,
                 captured_per_m=state.ast_captured_line_per_m,released_per_m=state.ast_released_line_per_m,
                 recovered_per_m=state.ast_recovered_line_per_m,
                 annihilated_per_m=state.ast_annihilated_line_per_m,
                 translation_exit_per_m=state.ast_translation_exit_line_per_m,
                 maximum_local_balance_residual_per_m=state.ast_max_line_balance_residual_per_m)
        if bulk_state is not None:
            bulk=bulk_state.summary()
            row.update({f'bulk_{key}':value for key,value in bulk.items()
                        if isinstance(value,(str,bool,int,float))})
        row.update(audit);rows.append(row)
        while next_spatial<len(spatial_targets) and extension>=spatial_targets[next_spatial]-1e-14:
            requested=spatial_targets[next_spatial]
            spatial_snapshots.append(_spatial_diagnostic(state,specimen,T,t,u,force,extension,
                f'requested_{requested:.9g}_m',bulk_state))
            next_spatial+=1

    if resume_checkpoint is None:snapshot()
    status='running';error=None
    # Optional search screen: monitor(rows) -> None or an auditable verdict.
    # Reviewed on a geometric row schedule so long runs stay O(n log n).
    next_review=5;prospect_record=None
    try:
        for step in range(step_start,s.maximum_steps):
            if time.monotonic()-started>s.wall_limit_s:
                status='numerical_wall_limit';break
            if pulse_end_time is not None and pulse_return is None and t>=pulse_end_time:
                pulse_return=dict(actual_return_time_s=t,
                    actual_return_extension_m=extension,
                    action_at_return=action,count_at_return=count)
                candidate=unperturbed_candidate
                state.p=candidate
                if bulk_state is not None:
                    bulk_state.p=candidate
            # A resistance target reached during a load drop is not an
            # observed loading-envelope point. Finish the unload/reload
            # transaction before declaring full curve support.
            if extension>=target-1e-14 and phase=='loading':
                status='complete';break
            a=specimen.a0_m+extension
            if a>=.94*specimen.W_m:status='numerical_geometry_domain_limit';break
            unload_position=extension if s.unload_coordinate=='extension' else u
            if s.unload_spacing_m and unload_position>=next_unload and phase=='loading':
                return_u=u;unload_u=u-s.unload_fraction*force*(specimen.compliance(a)+specimen.instrument_compliance_m_per_N)
                phase='unloading';next_unload+=s.unload_spacing_m
            if phase=='unloading' and u<=unload_u+1e-14:
                phase='dwell';dwell_until=t+s.unload_dwell_s
            if phase=='dwell' and t>=dwell_until-1e-14:phase='reloading'
            if phase=='reloading' and u>=return_u-1e-14:phase='loading'
            v=(-speed*s.unload_speed_factor if phase=='unloading' else
               0. if phase=='dwell' else speed*s.unload_speed_factor if phase=='reloading' else speed)
            K0=specimen.current_K_MPa_sqrt_m(force,a)
            if K0>s.maximum_elastic_K_MPa:
                status='numerical_drive_domain_limit';break
            if s.ligament_opening_limit and upl>=specimen.W_m-a:
                status='physical_ligament_opening_limit';break
            rate0=state.cleavage_rate_s(K0,T)
            duK=s.K_step_MPa*1e6/specimen.geometry_factor(a)*(specimen.compliance(a)+specimen.instrument_compliance_m_per_N)
            dt=duK/max(abs(v),speed)
            # Renewals per step limited by a numerical group, not a new hazard.
            goal=min(count+int(s.group),n_events-1)
            dt=min(dt,max(thresholds[goal-1]-action,1e-10)/max(rate0,1e-30))
            if (phase=='loading' and s.unload_coordinate=='actuator'
                    and s.unload_spacing_m and u<next_unload):
                # Source schedules are imposed-displacement intervals.
                # Resolve the trigger exactly instead of jumping over it
                # with a large K-based step.
                dt=min(dt,(next_unload-u)/v)
            if phase=='unloading':dt=min(dt,max((unload_u-u)/v,0))
            elif phase=='reloading':dt=min(dt,max((return_u-u)/v,0))
            elif phase=='dwell':dt=min(dt,max(dwell_until-t,0))
            if pulse_end_time is not None and pulse_return is None:
                dt=min(dt,max(pulse_end_time-t,0.))
            dt=max(dt,1e-14)
            old=state
            old_bulk=bulk_state

            def trial(duration):
                unew=u+v*duration
                elastic=specimen.equilibrium_force(unew,upl,a)
                # A force and hazard fixed point on a replayed OLD state.
                # Force-coupled substeps read K from the live provider, so
                # the trial force F does not enter the replay: the result
                # depends only on the renewal path and is reused exactly.
                replayed={}
                def evaluate(F,Hp):
                    path1,n1=renewal_path(action+max(Hp,0),thresholds)
                    if s.force_coupled_substeps and (path1,n1) in replayed:
                        return replayed[(path1,n1)]
                    z=copy.deepcopy(old)
                    bz=copy.deepcopy(old_bulk) if old_bulk is not None else None
                    a1=specimen.a0_m+n1*EVENT_M
                    if a1>=.95*specimen.W_m:raise ArithmeticError('trial exceeds physical ligament support')
                    F1=max(F,0)
                    K1=specimen.current_K_MPa_sqrt_m(F1,a1)
                    da=max(path1-path,0)
                    parts=max(ceil(da/(physics.moving_tip_cfl*z.dx)),1)
                    if s.force_coupled_substeps:
                        z._K_provider=coupled_K_provider(z,bz,old,old_bulk,specimen,
                            physics,u,v,upl,a,a1,da)
                    try:
                        if bz is None:
                            _advance_coupled_fixed_schedule(z,duration,da,K0,K1,T,extension,parts)
                        else:
                            parts=max(parts,ceil(da/max(bz.dx_m,1e-30)),1)
                            advance_tip_and_bulk(z,bz,duration,da,K0,K1,T,extension,
                                                 parts,specimen.a0_m)
                    finally:
                        z.__dict__.pop('_K_provider',None)
                    birth=birth_plastic_displacement(z.cumulative_source_activations-old.cumulative_source_activations,
                        physics.activation_to_line_content_per_system,physics,specimen,a,
                        old.tip_radius_m(),old.emission_drive_factors())
                    z.ast_birth_upl_m+=birth
                    bulk_u=(bz.cumulative_plastic_u_m-old_bulk.cumulative_plastic_u_m
                            if bz is not None else 0.)
                    up1=upl+z.ast_transport_upl_m-old.ast_transport_upl_m+birth+bulk_u
                    out=specimen.equilibrium_force(unew,up1,a1)
                    z.ast_committed_a_m=a1
                    H=.5*(rate0+z.cleavage_rate_s(specimen.current_K_MPa_sqrt_m(out,a1),T))*duration
                    if s.force_coupled_substeps:
                        replayed[(path1,n1)]=(z,up1,out,H,path1,n1,a1,bz)
                    return z,up1,out,H,path1,n1,a1,bz
                def bracketed_force(Hp):
                    # Plastic opening only lowers the equilibrium force, so
                    # g(F)=F_out(F)-F has g(0)>=0 and g(elastic)<=0. Bisection
                    # finds the same fixed point Picard seeks when the
                    # transport response is too steep for a contraction. A
                    # bracket that collapses without a small residual is a
                    # real discontinuity and fails closed.
                    lo,hi=0.,float(elastic)
                    r_hi=evaluate(hi,Hp)
                    if abs(r_hi[2]-hi)/max(abs(r_hi[2]),1.)<2e-5:return r_hi
                    r_lo=evaluate(lo,Hp)
                    if r_lo[2]-lo<0 or r_hi[2]-hi>0:
                        raise ArithmeticError('force bracket lost: equilibrium map not monotone')
                    for _ in range(200):
                        mid=.5*(lo+hi);r=evaluate(mid,Hp)
                        if abs(r[2]-mid)/max(abs(r[2]),1.)<2e-5:return r
                        if r[2]-mid>0:lo=mid
                        else:hi=mid
                        if hi-lo<=1e-13*max(float(elastic),1.):break
                    raise ArithmeticError('force equilibrium discontinuous within bracket')
                F=elastic;H=rate0*duration
                for iteration in range(16):
                    result=evaluate(F,H)
                    residual=abs(result[2]-F)/max(abs(result[2]),1.)
                    herror=abs(result[3]-H)/max(abs(result[3]),1e-6)
                    # The trial geometry must agree with the ACCEPTED action,
                    # not just with a close hazard predictor. Even a small
                    # action residual can straddle a unit-renewal threshold.
                    _,accepted_count=renewal_path(action+result[3],thresholds)
                    if residual<2e-5 and herror<2e-4 and result[5]==accepted_count:
                        return result
                    damping=1. if iteration<5 else .5
                    F+=(result[2]-F)*damping;H+=(result[3]-H)*damping
                if not s.force_bracket_fallback:
                    raise ArithmeticError('coupled force/hazard iteration not converged')
                # Same accept test as the Picard path; only the force solve
                # differs. H is a smooth trapezoid of cleavage rates.
                for _ in range(40):
                    result=bracketed_force(H)
                    herror=abs(result[3]-H)/max(abs(result[3]),1e-6)
                    _,accepted_count=renewal_path(action+result[3],thresholds)
                    if herror<2e-4 and result[5]==accepted_count:
                        return result
                    H=result[3]
                raise ArithmeticError('bracketed force/hazard iteration not converged')

            for retry in range(18):
                try:
                    result=trial(dt)
                    # Restrict physical geometry/drive evolution independently
                    # of the threshold grouping. Rejection never changes RNG.
                    if result[5]-count>s.group*1.15:raise ArithmeticError('hazard group overshoot')
                    if s.group==1 and action+result[3]>thresholds[count]*(1+1e-7):
                        lo,hi=0.,dt
                        for _ in range(26):
                            mid=(lo+hi)/2; r=trial(mid)
                            if action+r[3]>=thresholds[count]:hi=mid
                            else:lo=mid
                        dt=hi;result=trial(dt)
                    break
                except (ArithmeticError,ValueError,FloatingPointError) as exc:
                    if retry==17:raise ArithmeticError(f'step retries exhausted: {exc}') from exc
                    dt*=.5
            z,up1,F1,H,path1,n1,a1,bz=result
            if not np.isfinite(H) or H<0:raise ArithmeticError('invalid physical action')
            if count==0 and n1>0 and spatial_targets:
                spatial_snapshots.append(_spatial_diagnostic(old,specimen,T,t,u,force,extension,
                    'pre_first_event',old_bulk))
            accepted_observer=accepted_observer_trial(observer,specimen,
                force,F1,upl,up1,a,a1)
            if n1>count:
                blocks.append(dict(first_event=count,last_event=n1-1,
                    time_start_s=t,time_end_s=t+dt,action_start=action,action_end=action+H,
                    exact_threshold_sum=float(individual[count:n1].sum()),
                    first_threshold=float(thresholds[count]),last_threshold=float(thresholds[n1-1]),
                    physical_event_length_m=EVENT_M,extension_end_m=n1*EVENT_M,
                    event_times='bracketed by accepted grouped interval; not individually localized'))
            observer=accepted_observer
            state=z;bulk_state=bz;t+=dt;u+=v*dt;upl=up1;force=F1;action+=H;path=path1;count=n1
            extension=count*EVENT_M
            snapshot()
            if checkpoint_after_accept(step+1) and stop_after_checkpoint:
                status='checkpointed';break
            if progress_monitor is not None and len(rows)>=next_review:
                next_review=max(len(rows)+5,int(1.05*len(rows)))
                verdict=progress_monitor(rows)
                if verdict is not None:
                    prospect_record=verdict;status='prospect_rejected';break
        else:status='numerical_step_limit'
    except TimeoutError as exc:
        status='numerical_wall_limit';error=str(exc)
    except Exception as exc:
        # Barrierless cleavage that survives every step retry is a physical
        # end of the test (unstable fracture), not a numerical failure.
        cause=exc.__cause__ if exc.__cause__ is not None else exc
        status=('physical_barrierless_cleavage' if isinstance(cause,BarrierlessCleavageError)
                else 'numerical_failure')
        error=f'{type(exc).__name__}: {exc}'
    live_checkpoint=None
    if checkpoint_dir is not None and status in ('numerical_wall_limit','numerical_step_limit'):
        # The loop breaks before the next trial or after an accepted step.
        # Preserve the entire Markov state and threshold suffix identity.
        step_next=(s.maximum_steps if status=='numerical_step_limit' else step)
        live_checkpoint=Path(checkpoint_dir)/'live_censored.json.gz'
        write_checkpoint(live_checkpoint,checkpoint_payload(step_next))
    final={name:getattr(state,name).tolist() for name in ('mobile_m2','retained_m2','accumulated_slip_m2')}
    if bulk_state is not None:
        final['projected_bulk']={**bulk_state.summary(),
            'x_m':bulk_state.x_m.tolist(),'mobile_m2':bulk_state.mobile_m2.tolist(),
            'retained_m2':bulk_state.retained_m2.tolist(),
            'equivalent_plastic_strain':bulk_state.equivalent_plastic_strain.tolist()}
    return dict(status=status,error=error,history=rows,event_blocks=blocks,
                spatial_snapshots=spatial_snapshots,
                final_state=final,settings=asdict(s),specimen=asdict(specimen),
                physics=asdict(physics),material=asdict(candidate),x=list(map(float,x)),native=receipt,
                elapsed_s=time.monotonic()-started,physical_event_length_m=EVENT_M,
                live_checkpoint=str(live_checkpoint) if live_checkpoint else None,
                prospect=prospect_record,
                inverse_scenario=dict(source_site_scale=float(source_site_scale),
                    blunting_coefficient=float(candidate.c_blunt),
                    correlation_time_s=float(physics.cleavage_correlation_time_s),
                    initial_radius_convention='initial radius held by rescaling accumulated slip memory'),
                bulk_projection=(dict(active=False,mode='tip_only') if bulk_state is None else
                    dict(active=True,**bulk_state.summary(),
                        limitation=('stateful projection of the production 2-D sequence; '
                                    'not a replacement for FE equilibrium or a calibrated bulk fit'))),
                rng=dict(seed=s.seed,bit_generator=type(rng.bit_generator).__name__,
                         unit_exponential_thresholds=individual[:count+1].tolist(),
                         state=rng.bit_generator.state),
                parameter_probe=parameter_probe,
                parameter_probe_pulse=(dict(start_time_s=pulse_start_time,
                    intended_end_time_s=pulse_end_time,
                    start_extension_m=pulse_start_extension,
                    actual_exposure_s=(pulse_return['actual_return_time_s']-pulse_start_time)
                        if pulse_return else None,**(pulse_return or {}))
                    if pulse_end_time is not None else None),
                numerical_grouping_qualified=False,
                observations=dict(cmod_total='unavailable: plastic CMOD virtual field not implemented',
                    J='paper incremental total J',K_R='conditional standard CT elastic K',
                    near_origin='apparent growth not identified as true growth; post-initiation sensitivity required',
                    bulk_work=('projected virtual work enters plastic load-line displacement and J only '
                               'when projected_bulk_same_pt_km is selected')))
