"""Force-localized 20% partial unloads; shared unchanged native CT kinetics.

The literal kinetic trial is identical to model.simulate (AST regression check).
Only the experimental controller differs: localize P=0.8 P_peak instead of
estimating that force change with the pre-unload elastic compliance. Reload
returns to the previous actuator displacement, a declared protocol hypothesis.
"""
from __future__ import annotations
import copy,time
from dataclasses import asdict
from math import ceil,sqrt
import numpy as np
from .model import (Settings,coupled_K_provider,NATIVE,EVENT_M,renewal_path,initialize_state,
    initialize_projected_bulk,
    load_native,historical_start,from_config,material,physics_record,CTObserver,
    _event_rate_audit,_advance_coupled_fixed_schedule,birth_plastic_displacement,
    advance_tip_and_bulk)
from .materials import BarrierlessCleavageError


def localize_force_drop(trial,duration,target):
    lo,hi=0.,duration
    for _ in range(26):
        mid=(lo+hi)/2
        result=trial(mid)
        if result[2]<=target:hi=mid
        else:lo=mid
    return hi,trial(hi)


def simulate_unload(cfg,x,settings=None,specimen_changes=None):
    s=settings or Settings()
    started=time.monotonic()
    mods,receipt=load_native(NATIVE)
    base,common,_=historical_start(NATIVE,mods[2],mods[3].CommonPhysics)
    specimen=from_config(cfg,**(specimen_changes or {}))
    T=float(cfg['temperature_K'])
    candidate=material(base,T,x,cfg['material_id'])
    physics=physics_record(common,specimen,cfg['material_id'],s.bins)
    target=cfg['required_extension_m'] if s.target_override_m is None else s.target_override_m
    state=initialize_state(mods[1],candidate,physics,specimen,s,cfg['material_id'])
    bulk_state=initialize_projected_bulk(candidate,physics,specimen,s,target)
    # A measurement cycle must return to its actuator envelope before its R
    # observation is available. Preallocate through the declared geometry
    # domain; this does not prescribe a terminal time or displacement.
    n_events=int(ceil((.94*specimen.W_m-specimen.a0_m)/EVENT_M))+max(s.group*4,100)
    rng=np.random.default_rng(s.seed)
    individual=rng.exponential(size=n_events)
    thresholds=np.cumsum(individual)
    action=path=extension=t=u=upl=force=0.
    count=0; observer=CTObserver();rows=[];blocks=[]
    initial_line=float(np.sum(state.mobile_m2+state.retained_m2)*state.dx)
    speed=float(cfg['loading']['reported_speed_m_per_s'])
    next_unload=s.unload_spacing_m if s.unload_spacing_m else float('inf')
    phase='loading';return_u=unload_force_target=dwell_until=0.

    def snapshot():
        a=specimen.a0_m+extension;Kel=specimen.current_K_MPa_sqrt_m(force,a)
        Jel=(Kel*1e6)**2/specimen.Eprime_Pa
        audit=_event_rate_audit(state,candidate,physics,Kel,T)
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
                 source_front_width_m=state.source_geometry()['front_width_m'],
                 source_multiplicity_per_system=state.source_geometry()['multiplicity_per_system'],
                 emitted_per_m=state.ast_emitted_line_per_m,escaped_per_m=state.ast_escaped_line_per_m,
                 captured_per_m=state.ast_captured_line_per_m,released_per_m=state.ast_released_line_per_m,
                 translation_exit_per_m=state.ast_translation_exit_line_per_m,
                 maximum_local_balance_residual_per_m=state.ast_max_line_balance_residual_per_m)
        if bulk_state is not None:
            bulk=bulk_state.summary()
            row.update({f'bulk_{key}':value for key,value in bulk.items()
                        if isinstance(value,(str,bool,int,float))})
        row.update(audit);rows.append(row)

    snapshot();status='running';error=None
    try:
        for step in range(s.maximum_steps):
            if time.monotonic()-started>s.wall_limit_s:
                status='numerical_wall_limit';break
            if extension>=target-1e-14 and (phase=='loading' or
                    (phase=='reloading' and u>=return_u-1e-14)):
                status='complete';break
            a=specimen.a0_m+extension
            if a>=.94*specimen.W_m:status='numerical_geometry_domain_limit';break
            if s.unload_spacing_m and extension>=next_unload and phase=='loading':
                return_u=u;unload_force_target=.8*force
                phase='unloading';next_unload=extension+s.unload_spacing_m
            if phase=='unloading' and force<=unload_force_target*(1+2e-5):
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
            if phase=='unloading':dt=min(dt,max((force-unload_force_target)*(specimen.compliance(a)+specimen.instrument_compliance_m_per_N)/(-v),0))
            elif phase=='reloading':dt=min(dt,max((return_u-u)/v,0))
            elif phase=='dwell':dt=min(dt,max(dwell_until-t,0))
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
                    if phase=='unloading' and force>unload_force_target and result[2]<unload_force_target:
                        dt,result=localize_force_drop(trial,dt,unload_force_target)
                    break
                except (ArithmeticError,ValueError,FloatingPointError) as exc:
                    if retry==17:raise ArithmeticError(f'step retries exhausted: {exc}') from exc
                    dt*=.5
            z,up1,F1,H,path1,n1,a1,bz=result
            if not np.isfinite(H) or H<0:raise ArithmeticError('invalid physical action')
            observer.advance(specimen,force,F1,upl,up1,a,a1)
            if n1>count:
                blocks.append(dict(first_event=count,last_event=n1-1,
                    time_start_s=t,time_end_s=t+dt,action_start=action,action_end=action+H,
                    exact_threshold_sum=float(individual[count:n1].sum()),
                    first_threshold=float(thresholds[count]),last_threshold=float(thresholds[n1-1]),
                    physical_event_length_m=EVENT_M,extension_end_m=n1*EVENT_M,
                    event_times='bracketed by accepted grouped interval; not individually localized'))
            state=z;bulk_state=bz;t+=dt;u+=v*dt;upl=up1;force=F1;action+=H;path=path1;count=n1
            extension=count*EVENT_M
            snapshot()
        else:status='numerical_step_limit'
    except TimeoutError as exc:
        status='numerical_wall_limit';error=str(exc)
    except Exception as exc:
        cause=exc.__cause__ if exc.__cause__ is not None else exc
        status=('physical_barrierless_cleavage' if isinstance(cause,BarrierlessCleavageError)
                else 'numerical_failure')
        error=f'{type(exc).__name__}: {exc}'
    final={name:getattr(state,name).tolist() for name in ('mobile_m2','retained_m2','accumulated_slip_m2')}
    if bulk_state is not None:
        final['projected_bulk']={**bulk_state.summary(),
            'x_m':bulk_state.x_m.tolist(),'mobile_m2':bulk_state.mobile_m2.tolist(),
            'retained_m2':bulk_state.retained_m2.tolist(),
            'equivalent_plastic_strain':bulk_state.equivalent_plastic_strain.tolist()}
    return dict(status=status,error=error,history=rows,event_blocks=blocks,unload_control='force_drop_0p2',
                final_state=final,settings=asdict(s),specimen=asdict(specimen),
                physics=asdict(physics),material=asdict(candidate),x=list(map(float,x)),native=receipt,
                elapsed_s=time.monotonic()-started,physical_event_length_m=EVENT_M,
                rng=dict(seed=s.seed,bit_generator=type(rng.bit_generator).__name__,preallocated_count=n_events,
                         unit_exponential_thresholds=individual[:count+1].tolist(),
                         state=rng.bit_generator.state),
                numerical_grouping_qualified=False,
                observations=dict(cmod_total='unavailable: plastic CMOD virtual field not implemented',
                    J='paper incremental total J',K_R='conditional standard CT elastic K',
                    near_origin='apparent growth not identified as true growth; post-initiation sensitivity required'))
