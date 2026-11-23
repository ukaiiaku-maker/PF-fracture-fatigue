"""A516 20 C broad opening screen, followed by unchanged native CT histories.

The analytic stage integrates the *native* three-hit Arrhenius opening hazard
on an initially elastic CT ramp at the declared initial radius. It ranks
coordinates only; it does not replace evolving plasticity, blunting, shielding
or the accepted-event J observer in the decisive spatial trajectories.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.special import gammainc
from scipy.stats import qmc

from ..ast2018.native import historical_start, load_native
from ..literature_ct.cache_io import load
from ..literature_ct.model import NATIVE, Settings
from ..literature_ct.objective import assess, curve
from ..literature_ct.specimen import from_config
from ..literature_ct_log_tail.materials_scaled import BOUNDS, NAMES
from .a516_adapter import a516_config
from .data import read_targets
from .logtail_refit import ROOT as CAMPAIGN, forward

ROOT = CAMPAIGN / 'a516_analytical_broad_20261112'
COD = 'seok2000_A516_20C_COD_gage'
HT = 'seok2000_A516_20C_HT_extensometer'
PAPER_POWER = {
    COD: .56, HT: .59,
    'seok2000_A516_-15C_COD_gage': .34,
    'seok2000_A516_0C_COD_gage': .44,
    'seok2000_A516_100C_COD_gage': .50,
    'seok2000_A516_100C_HT_extensometer': .51,
    'seok2000_A516_200C_HT_extensometer': .50,
    'seok2000_A516_300C_HT_extensometer': .50,
    'seok2000_A516_400C_HT_extensometer': .47,
    'seok2000_A516_500C_HT_extensometer': .49,
    'seok2000_A516_600C_HT_extensometer': .45,
}
GROUPS = ((12., 30.), (30., 60.), (60., 100.), (100., 160.))
BASE = np.array((87.62760269141408, 16.35549157438597,
    .59018983742057, 37.15713464521087, 1.1385859875521533,
    13.627225532713464, .8615604593721421, 0., 0.))


def context():
    cfg = a516_config(HT)
    specimen = from_config(cfg)
    mods, _ = load_native(NATIVE)
    base, common, _ = historical_start(NATIVE, mods[2], mods[3].CommonPhysics)
    physics = common
    return dict(exp_a=float(base.cleavage.exp_a),
        exp_n=float(base.cleavage.exp_n),
        nu0_s=float(physics.cleavage_nu0_s),
        hits=float(physics.cleavage_hits),
        correlation_s=float(physics.cleavage_correlation_time_s),
        radius_m=100e-9,
        Kdot_MPa_sqrt_m_s=float(cfg['loading']['reported_speed_m_per_s'] /
            specimen.compliance(specimen.a0_m) *
            specimen.geometry_factor(specimen.a0_m) * 1e-6))


def analytical_onset(x, ctx, K_max=250., K_step=.5):
    """Return K at unit integrated hazard for the declared elastic ramp."""
    x = np.atleast_2d(np.asarray(x, float))
    K = np.arange(0., K_max + K_step/2, K_step)
    stress_GPa = (K[None, :] * 1e6 /
        np.sqrt(2*np.pi*ctx['radius_m']) * 1e-9)
    scale = 10.**x[:, 2, None]
    onset = 10.**x[:, 8, None]
    G_over_kT = x[:, 1, None] + (x[:, 0, None]-x[:, 1, None]) * np.exp(
        -ctx['exp_a'] * (stress_GPa/scale)**ctx['exp_n']) - \
        x[:, 7, None] * np.log1p((stress_GPa/onset)**2)
    valid = np.all(G_over_kT > 0, axis=1)
    raw = ctx['nu0_s'] * np.exp(-np.maximum(G_over_kT, -100.))
    rate = (gammainc(ctx['hits'],
        np.minimum(raw*ctx['correlation_s'], 1e12)) /
        ctx['correlation_s'])
    action = np.cumsum((rate[:, 1:]+rate[:, :-1])*.5*K_step /
        ctx['Kdot_MPa_sqrt_m_s'], axis=1)
    reached = action[:, -1] >= 1.
    index = np.argmax(action >= 1., axis=1)
    result = np.where(reached, K[1:][index], np.inf)
    return np.where(valid, result, np.inf)


def candidate_pool(ctx):
    # Wider than the preceding local profile. Reproducible analytic sampling
    # changes no material row until a candidate is passed to native simulation.
    rng = np.random.default_rng(2026111205)
    sampler = qmc.LatinHypercube(d=5, seed=2026111205)
    u = sampler.random(8192)
    ranges = np.array(((25., 155.), (2., 36.), (-.8, 2.25),
                       (0., 3.5), (-.8, 1.8)))
    opening = ranges[:, 0] + u * (ranges[:, 1]-ranges[:, 0])
    opening = opening[opening[:, 1] < .85*opening[:, 0]]
    x = np.tile(BASE, (len(opening), 1))
    x[:, (0, 1, 2, 7, 8)] = opening
    onset = analytical_onset(x, ctx)
    # Three distinct plastic regimes, including the archived state. The
    # search varies emission, glide/release and their stress scales jointly.
    modes = (
        BASE[[3, 4, 5, 6]],
        np.array((27., .75, 8., .45)),
        np.array((43., 1.35, 6., .15)),
    )
    selected = []
    for lower, upper in GROUPS:
        ids = np.where((onset >= lower) & (onset < upper))[0]
        if not len(ids):
            continue
        # Stratify tail strength, then use a seeded draw to retain distinct
        # opening shapes without tuning against native outcomes.
        choices = []
        for lo, hi in ((0., .15), (.15, .75), (.75, 1.75), (1.75, 3.5)):
            subset = ids[(x[ids, 7] >= lo) & (x[ids, 7] < hi)]
            if len(subset): choices.append(int(rng.choice(subset)))
        for idx in choices:
            for mode_number, mode in enumerate(modes):
                row = x[idx].copy(); row[[3, 4, 5, 6]] = mode
                selected.append(dict(x=row.tolist(),
                    elastic_onset_K_MPa=float(onset[idx]),
                    onset_band_MPa=[lower, upper], plastic_mode=mode_number))
    selected.insert(0, dict(x=BASE.tolist(),
        elastic_onset_K_MPa=float(analytical_onset(BASE, ctx)[0]),
        onset_band_MPa='archived', plastic_mode=0))
    return selected, dict(sampled=len(x), finite=int(np.isfinite(onset).sum()),
        onset_by_band={f'{lo:g}-{hi:g}':int(((onset >= lo)&(onset < hi)).sum())
                       for lo, hi in GROUPS})


def score(result):
    metrics=[]
    for name in (COD, HT):
        points=sorted(read_targets(name), key=lambda row:row['crack_extension_m'])
        check=assess(result, points)
        xs, ys=curve(result, 'J_total_N_m')
        first, last=points[0]['crack_extension_m'],points[-1]['crack_extension_m']
        measured_mean=float(np.mean([p['value_SI'] for p in points]))
        trace=check['traces'][0] if check['traces'] else None
        power=None; early=None; late=None
        if xs[-1]>=last and xs[0]<=first:
            v0,v1=np.interp([first,last],xs,ys)
            if v0>0 and v1>0:
                power=float(np.log(v1/v0)/np.log(last/first))
            middle=np.sqrt(first*last)
            early=float(np.interp(middle,xs,ys)-v0)
            late=float(v1-np.interp(middle,xs,ys))
        rms=(float(trace['weighted_RMS_SI'])/measured_mean if trace else None)
        rise=(float(trace['predicted_rise_SI']-trace['observed_rise_SI']) /
              measured_mean if trace else None)
        curvature=(power-PAPER_POWER[name]) if power is not None else None
        metrics.append(dict(condition=name,support=check['support_fraction'],
            complete=check['full_support'],rms_over_mean=rms,
            rise_error_over_mean=rise,power=power,
            paper_power=PAPER_POWER[name],power_error=curvature,
            early_J_rise_N_m=early,late_J_rise_N_m=late,
            first_predicted_J_N_m=float(np.interp(first,xs,ys))
                if xs[0]<=first<=xs[-1] else None,
            last_predicted_J_N_m=float(np.interp(last,xs,ys))
                if xs[0]<=last<=xs[-1] else None))
    complete=result['status']=='complete' and all(m['complete'] for m in metrics)
    support=min(m['support'] for m in metrics)
    if complete:
        cost=float(np.mean([m['rms_over_mean']**2 +
            .35*m['rise_error_over_mean']**2 +
            .12*(m['power_error']/.3)**2 for m in metrics]))
    else: cost=None
    return complete,support,cost,metrics


def run(root=ROOT, maximum=49, hours=3.):
    root=Path(root); cache=root/'cache'; cache.mkdir(parents=True,exist_ok=True)
    ctx=context(); candidates, inventory=candidate_pool(ctx)
    (root/'PLAN.json').write_text(json.dumps(dict(
        source=__file__, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        analytic_model='native three-hit Arrhenius hazard on initial-radius elastic CT ramp',
        analytic_assumptions=ctx, analytic_inventory=inventory,
        material_bounds=BOUNDS,names=NAMES,candidates=candidates,
        native_model='same conservative spatial state and observer; 32 bins only for screening',
        native_limitations='elastic analytic stage omits evolving blunting, shielding and work',
        absolute_clock='assumed 1 um/s; source did not report speed',
        max_new_trajectories=maximum,hours=hours),indent=2)+'\n')
    settings=Settings(bins=32,group=512,K_step_MPa=8.,
        maximum_steps=30000,wall_limit_s=120.)
    started=time.monotonic(); records=[]
    for index,candidate in enumerate(candidates[:maximum]):
        if time.monotonic()-started+settings.wall_limit_s > hours*3600:break
        x=candidate['x']
        descriptor=dict(x=x,settings=asdict(settings),condition=HT,
            opening_family='exp_log_tail_scaled',source_sha256=
            hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        key=hashlib.sha256(json.dumps(descriptor,sort_keys=True).encode()).hexdigest()[:24]
        path=cache/f'{key}.json.gz'
        with (root/'submissions.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(event='submitted',index=index,key=key,
                cached=path.exists(),time_utc=time.time()))+'\n')
        result=load(path,expand=False) if path.exists() else forward(
            'a516',HT,x,settings,path)
        full,support,cost,metrics=score(result)
        record=dict(index=index,key=key,path=str(path),status=result['status'],
            elapsed_s=result.get('elapsed_s'),full_support=full,
            support_fraction=support,cost=cost,analytical_onset_K_MPa=
            candidate['elastic_onset_K_MPa'],plastic_mode=candidate['plastic_mode'],
            x=x,metrics=metrics)
        records.append(record)
        with (root/'submissions.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(event='returned',index=index,key=key,
                status=result['status'],elapsed_s=result.get('elapsed_s'),
                full_support=full,cost=cost,time_utc=time.time()))+'\n')
        (root/'RESULTS.json').write_text(json.dumps(records,indent=2)+'\n')
        print(index,result['status'],round(support,3),
              round(cost,3) if cost is not None else None,flush=True)
    with (root/'RESULTS.csv').open('w',newline='') as stream:
        fields=('index','key','status','elapsed_s','full_support',
            'support_fraction','cost','analytical_onset_K_MPa','plastic_mode','x')
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for r in records:writer.writerow({k:r[k] for k in fields})
    return records


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--maximum',type=int,default=49)
    parser.add_argument('--hours',type=float,default=3.)
    args=parser.parse_args();run(maximum=args.maximum,hours=args.hours)
