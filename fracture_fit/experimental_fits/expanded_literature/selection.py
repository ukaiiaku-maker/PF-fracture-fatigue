"""Source-qualified curve selections and rate alternatives."""
from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np

from .data import PACKAGE_ROOT, grouped_targets, read_targets, spacing_weights


def copper_correlated_curve_groups():
    """143 eligible samples from 17 published traces, grouped as curves.

    Their default common-table exclusion protects marker objectives; the
    detailed table's explicit eligibility allows this separate shape fit.
    """
    path=(PACKAGE_ROOT/'studies'/'copper_steel'/'copper_main_JR_trace_samples.csv')
    with path.open(newline='') as f:
        eligible={r['point_id'] for r in csv.DictReader(f)
                  if r['conditional_curve_fit_eligible'].lower()=='true'}
    rows=[r for r in read_targets(paper_id='tahtinen1998_copper',
          include_screened_out=True) if r['point_id'] in eligible]
    if len(rows)!=len(eligible):raise ArithmeticError('Copper detail/common table mismatch')
    return grouped_targets(rows)


def w2020_rate_scenarios(condition_id):
    rows=read_targets(condition_id,include_screened_out=True)
    if not rows or rows[0]['paper_id']!='kalacska2020_tungsten_microcantilever':
        raise ValueError('Expected W 2020 microcantilever')
    table=float(rows[0]['loading_rate_table_m_per_s'])
    figure=float(rows[0]['loading_rate_figure_m_per_s'])
    if table==figure:return {'agreed_reported':table}
    return {'Table_1':table,'Figure_2_legend':figure}


def correlated_curve_score(groups, prediction_by_condition, scale_by_observable):
    """Equal condition then equal plotted-curve budgets; no per-pixel replication.

    A prediction entry is (observed-extension array, observed-value array) in
    the source's SI observation coordinates. Missing support is ranked before
    its available-point error; no constant tail or x extrapolation is used.
    """
    by_condition=defaultdict(list)
    diagnostics=[]
    for key,rows in groups.items():
        paper,condition,curve,observable,unit,extension=key
        if condition not in prediction_by_condition:continue
        xp,yp=prediction_by_condition[condition]
        xp=np.asarray(xp,float);yp=np.asarray(yp,float)
        # A no-growth trajectory has one accepted extension. It is a valid
        # censored forward result with zero R-curve support, not a malformed
        # prediction and never grounds constant-tail extrapolation.
        if len(xp)<1 or np.any(np.diff(xp)<=0) or len(xp)!=len(yp):
            raise ValueError('Prediction must have strictly increasing observation support')
        sorted_rows=sorted(rows,key=lambda r:r['crack_extension_m'])
        required=sorted_rows[-1]['crack_extension_m']
        first=sorted_rows[0]['crack_extension_m']
        observed_span=required-first
        covered=max(min(xp[-1],required)-max(xp[0],first),0.)
        support=min(covered/observed_span,1.) if observed_span>0 else float(xp[0]<=first<=xp[-1])
        supported=[r for r in sorted_rows if xp[0]<=r['crack_extension_m']<=xp[-1]]
        if not supported:
            cost=float('inf');bias=float('nan');rms=float('nan');rise=float('nan')
        else:
            w=np.asarray(spacing_weights(supported))
            x=np.array([r['crack_extension_m'] for r in supported]);y=np.array([r['value_SI'] for r in supported])
            pred=np.interp(x,xp,yp);err=pred-y
            scale=scale_by_observable[observable]
            cost=float(np.sum(w*(err/scale)**2))
            bias=float(np.sum(w*err));rms=float(np.sqrt(np.sum(w*err*err)))
            rise=float((pred[-1]-pred[0])-(y[-1]-y[0]))
        record=dict(paper=paper,condition=condition,curve=curve,observable=observable,
                    unit=unit,extension_definition=extension,points=len(rows),
                    supported_points=len(supported),support_fraction=support,
                    cost=cost,bias_SI=bias,RMS_SI=rms,rise_error_SI=rise)
        diagnostics.append(record);by_condition[(paper,condition)].append(record)
    condition_costs=[]
    for condition,records in by_condition.items():
        condition_costs.append(float(np.mean([r['cost'] for r in records])))
    complete=bool(diagnostics) and all(r['supported_points']==r['points'] for r in diagnostics)
    worst=max((1-r['support_fraction'] for r in diagnostics),default=1.)
    return dict(rank=[0 if complete else 1,worst,
                      float(np.mean(condition_costs)) if condition_costs else float('inf')],
                full_support=complete,condition_balanced_cost=float(np.mean(condition_costs))
                if condition_costs else float('inf'),curves=diagnostics)
