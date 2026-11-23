"""Curve-balanced criterion with support lexicographically before fit error."""
import numpy as np
from .data import spacing_weights


def curve(prediction,key):
    # At x=0 use the final accepted pre-event state, not the unloaded t=0.
    # Duplicate extensions thereafter retain the last accepted state; event
    # grouping/time refinement bounds this observation discretization.
    history=prediction['history']
    if prediction.get('settings',{}).get('unload_spacing_m',0)>0:
        # Report R on the loading envelope, not at the low-load intermediate
        # points of a hypothetical compliance-measurement cycle. Full state
        # and work histories, including the unload, remain saved separately.
        maximum=-float('inf');envelope=[]
        for h in history:
            displacement=h['actuator_m'];maximum=max(maximum,displacement)
            if displacement>=maximum-1e-14:envelope.append(h)
        history=envelope
    values={h['extension_m']:h[key] for h in history}
    xs=np.array(sorted(values));ys=np.array([values[x] for x in xs])
    return xs,ys


def assess(prediction,targets,early_cutoff_m=None):
    isJ=targets[0]['observable']=='J_total'
    # Primary comparison retains every supplied selected marker. A separate
    # 0.2 mm window is an analyst sensitivity, never the initiation definition.
    cutoff=0. if early_cutoff_m is None else early_cutoff_m
    selected=[r for r in targets if r['crack_extension_m']>=cutoff]
    key='J_total_N_m' if isJ else 'K_el_MPa_sqrt_m'
    xs,ys=curve(prediction,key)
    if not isJ:ys=ys*1e6
    scale=100e3 if isJ else 5e6
    required=max(r['crack_extension_m'] for r in selected)
    support=min(float(xs[-1]/required),1.)
    complete=prediction['status']=='complete' and support>=1-1e-8
    traces=[];residuals=[]
    for trace in sorted({r['curve_id'] for r in selected}):
        rows=sorted((r for r in selected if r['curve_id']==trace),key=lambda r:r['crack_extension_m'])
        supported=[r for r in rows if xs[0]<=r['crack_extension_m']<=xs[-1]]
        if not supported:continue
        w=np.asarray(spacing_weights(supported))
        xp=np.array([r['crack_extension_m'] for r in supported]);obs=np.array([r['value_SI'] for r in supported])
        pred=np.interp(xp,xs,ys);err=pred-obs
        # Equal trace budgets and normalized interval weights, not raster count.
        level=float(np.sum(w*(err/scale)**2))
        # Pooled markers at an identical extension have no time ordering.
        # Endpoint means make rise and start/end diagnostics invariant to PDF
        # path/CSV order while keeping the individual markers in level error.
        first=xp==xp[0];last=xp==xp[-1]
        observed_start=float(np.mean(obs[first]));observed_end=float(np.mean(obs[last]))
        predicted_start=float(np.mean(pred[first]));predicted_end=float(np.mean(pred[last]))
        rise=float(((predicted_end-predicted_start)-(observed_end-observed_start))/scale)
        metrics=dict(trace=trace,points=len(rows),supported_points=len(supported),
            weighted_bias_SI=float(w@err),weighted_RMS_SI=float(np.sqrt(w@(err*err))),
            observed_rise_SI=observed_end-observed_start,predicted_rise_SI=predicted_end-predicted_start,
            observed_start_SI=observed_start,observed_end_SI=observed_end,
            predicted_start_SI=predicted_start,predicted_end_SI=predicted_end,
            start_error_SI=predicted_start-observed_start,end_error_SI=predicted_end-observed_end,
            level_cost=level,rise_cost=rise*rise)
        traces.append(metrics)
        for r,p,e in zip(supported,pred,err):
            residuals.append(dict(point_id=r['point_id'],trace=trace,extension_m=r['crack_extension_m'],
                                  observed_SI=r['value_SI'],predicted_SI=float(p),residual_SI=float(e)))
    cost=float(np.mean([t['level_cost']+.35*t['rise_cost'] for t in traces])) if traces else 1e6
    # Unsupported candidates cannot outrank supported ones. Hazard action is a
    # restoration coordinate only when no observed extension has been reached.
    last=prediction['history'][-1]
    restoration=float(last['integrated_hazard'])
    rank=[0 if complete else 1,0. if complete else 1-support,cost]
    if support==0:rank[-1]=-float(np.log1p(max(restoration,0)))
    good=complete and all(t['weighted_RMS_SI']<scale and abs(t['predicted_rise_SI']-t['observed_rise_SI'])<
        max(.3*abs(t['observed_rise_SI']),.3*scale) for t in traces)
    return dict(cost=cost,rank=rank,support_fraction=support,full_support=complete,
                adequate_under_declared_criterion=good,working_scale_SI=scale,
                working_scale_kind='declared curve discrepancy scale; not experimental SD',
                early_cutoff_m=cutoff,traces=traces,residuals=residuals)
