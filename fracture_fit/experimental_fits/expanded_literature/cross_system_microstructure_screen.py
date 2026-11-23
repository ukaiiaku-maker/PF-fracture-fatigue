"""CuAl25 and AA2090 signed-microstructure Arrhenius sensitivity screen."""
from __future__ import annotations

import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..literature_ct.cache_io import load,pack_rng
from ..literature_ct.model import Settings
from ..literature_ct.objective import curve
from ..literature_ct_log_tail.materials_scaled import BOUNDS
from .aa2090_adapter import simulate_aa2090
from .copper_seb_adapter import simulate_copper_main
from .other_poor_native_check import _targets, AA, CU
from .logtail_refit import ROOT as CAMPAIGN

ROOT=CAMPAIGN/'cross_system_microstructure_20261114'
SOURCES={
    'AA2090_25C':CAMPAIGN/'aa2090_bounded_bridge_20261113/REPORT.json',
    'CuAl25_20C':CAMPAIGN/'copper_extended_replay_20261113/REPORT.json',
}


def seed(kind):
    rows=json.loads(SOURCES[kind].read_text())
    if kind=='AA2090_25C':
        return next(r for r in rows if r['variant']=='opening_bridge_0.35')
    return rows


def candidates(source):
    x=np.asarray(source['x'],float)
    yield 'frozen_seed',x.tolist()
    for name,emit,glide in (('glide30',None,30.),('glide60',None,60.),
                            ('emission40_glide30',40.,30.)):
        trial=x.copy();trial[5]=glide
        if emit is not None:trial[3]=emit
        assert np.all(trial>=np.asarray(BOUNDS)[:,0])
        assert np.all(trial<=np.asarray(BOUNDS)[:,1])
        yield name,trial.tolist()


def assess(result,kind):
    points=_targets(kind)
    a,j=curve(result,'J_total_N_m')
    _,pl=curve(result,'J_pl_N_m')
    _,shield=curve(result,'shielding_pre_MPa_sqrt_m')
    rows=[]
    for curve_id in sorted({p['curve_id'] for p in points}):
        subset=sorted((p for p in points if p['curve_id']==curve_id),
                      key=lambda p:p['crack_extension_m'])
        x=np.asarray([p['crack_extension_m'] for p in subset])
        y=np.asarray([p['value_SI'] for p in subset])
        support=float(np.clip((a[-1]-x[0])/(x[-1]-x[0]),0.,1.))
        if result['status']!='complete' or a[0]>x[0] or a[-1]<x[-1]:
            rows.append(dict(curve=curve_id,full_support=False,support=support,
                             cost=None))
            continue
        pred=np.interp(x,a,j)
        weights=np.empty(len(x));weights[0]=(x[1]-x[0])/2
        weights[-1]=(x[-1]-x[-2])/2
        weights[1:-1]=(x[2:]-x[:-2])/2;weights/=weights.sum()
        mean=float(np.sum(weights*y));rise=float(y[-1]-y[0])
        rms=float(np.sqrt(np.sum(weights*(pred-y)**2))/mean)
        rise_error=float(((pred[-1]-pred[0])-rise)/mean)
        shape=float(np.sqrt(np.sum(weights*(((pred-pred[0])-(y-y[0]))/
                                            max(abs(rise),1e-30))**2)))
        cost=float(rms*rms+.35*rise_error**2+.5*shape**2)
        middle=np.sqrt(x[0]*x[-1]);model_mid=np.interp(middle,x,pred)
        observed_mid=np.interp(middle,x,y)
        rows.append(dict(curve=curve_id,full_support=True,support=1.,cost=cost,
            rms_over_mean=rms,rise_error_over_mean=rise_error,shape_rms=shape,
            first_J_N_m=float(pred[0]),last_J_N_m=float(pred[-1]),
            observed_first_J_N_m=float(y[0]),observed_last_J_N_m=float(y[-1]),
            model_mid_fraction=float((model_mid-pred[0])/(pred[-1]-pred[0]))
                if pred[-1]>pred[0] else None,
            observed_mid_fraction=float((observed_mid-y[0])/rise),
            plastic_J_fraction=float(np.interp(x[-1],a,pl)/pred[-1]),
            shielding_MPa_sqrt_m=float(np.interp(x[-1],a,shield))))
    full=all(r['full_support'] for r in rows)
    return dict(full_support=full,support=min(r['support'] for r in rows),
                cost=float(np.mean([r['cost'] for r in rows])) if full else None,
                curves=rows)


def _one(args):
    kind,variant,x,settings,root=args
    name=AA if kind=='AA2090_25C' else CU
    source=seed(kind)
    descriptor=dict(kind=kind,variant=variant,condition=name,x=x,
                    settings=asdict(settings),opening_family='exp_log_tail_scaled',
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if variant=='frozen_seed':
        path=Path(source['path']);result=load(path,expand=False)
    else:
        key=hashlib.sha256(json.dumps(descriptor,sort_keys=True).encode()).hexdigest()[:24]
        path=Path(root)/'cache'/f'{key}.json.gz'
        if path.is_file():result=load(path,expand=False)
        else:
            result=(simulate_aa2090(name,x,settings,opening_family='exp_log_tail_scaled')
                    if kind=='AA2090_25C' else
                    simulate_copper_main(name,x,settings,opening_family='exp_log_tail_scaled'))
            pack_rng(result,path)
            with gzip.open(str(path)+'.tmp','wt') as stream:json.dump(result,stream)
            Path(str(path)+'.tmp').replace(path)
    return dict(**descriptor,path=str(path),status=result['status'],
                elapsed_s=result.get('elapsed_s'),score=assess(result,kind))


def run(root=ROOT,workers=2):
    root=Path(root);(root/'cache').mkdir(parents=True,exist_ok=True)
    settings={
        'AA2090_25C':Settings(bins=32,group=512,K_step_MPa=6.,
            maximum_steps=30000,wall_limit_s=300.,unload_spacing_m=12.7e-6,
            unload_coordinate='actuator',unload_fraction=.2),
        'CuAl25_20C':Settings(bins=32,group=512,K_step_MPa=8.,
            maximum_steps=60000,wall_limit_s=1200.),
    }
    items=[(kind,variant,x,settings[kind],root) for kind in settings
           for variant,x in candidates(seed(kind))]
    (root/'PLAN.json').write_text(json.dumps(dict(
        sources={kind:seed(kind)['path'] for kind in settings},
        settings={kind:asdict(value) for kind,value in settings.items()},
        candidates={kind:dict(candidates(seed(kind))) for kind in settings},
        objective='equal per-curve cost with explicit level/rise/shape; no multiplier'),
        indent=2)+'\n')
    previous=json.loads((root/'REPORT.json').read_text()) if (root/'REPORT.json').exists() else []
    done={(r['kind'],r['variant']) for r in previous};out=list(previous)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending=[pool.submit(_one,item) for item in items
                 if (item[0],item[1]) not in done]
        for future in as_completed(pending):
            row=future.result();out.append(row)
            (root/'REPORT.json').write_text(json.dumps(out,indent=2)+'\n')
            print(row['kind'],row['variant'],row['status'],row['score']['cost'],flush=True)
    out.sort(key=lambda r:(r['kind'],r['variant']))
    (root/'REPORT.json').write_text(json.dumps(out,indent=2)+'\n')
    return out


if __name__=='__main__':run(workers=1)
