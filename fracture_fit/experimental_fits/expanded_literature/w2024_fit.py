"""Durable conditional fits for the four DC(T) W 2024 isotherms.

This is an independent-temperature search. Its 128-bin grouped native spatial
trajectories are screening calculations; selected vectors are replayed at 256
bins unchanged. Electrical bridge bias and absolute compliance stay named
observation/geometry scenarios, never hidden fit coordinates.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import signal
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..literature_ct.cache_io import load, pack_rng
from ..literature_ct.materials import BOUNDS, NAMES
from ..literature_ct.model import Settings
from .data import PACKAGE_ROOT, grouped_targets, read_targets
from .selection import correlated_curve_score
from .w2024_adapter import simulate_w2024, w2024_observed_curve

CONDITIONS=tuple(f'W2024_fig13_recrystallized_{x}' for x in ('RT','300C','500C','700C'))
ROOT=Path('runs/expanded_arrhenius_fit_20261110/w2024_dct_fit')
REFERENCE=Path('runs/literature_ct_v1_20261109/best/TZM_100C.json')


def atomic_json(path, value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def score(name, result, bridge):
    rows=read_targets(name)
    if not result.get('history'):return None
    p=w2024_observed_curve(result,bridge_fraction=bridge)
    return correlated_curve_score(grouped_targets(rows),{name:(p[:,0],p[:,1])},
                                  {'K_R_reported':5e6})


def evaluate(name,vector,settings,bridge,path):
    def timeout(*_):raise TimeoutError('W2024 DC(T) forward watchdog')
    previous=signal.signal(signal.SIGALRM,timeout)
    signal.setitimer(signal.ITIMER_REAL,settings.wall_limit_s+10)
    try:result=simulate_w2024(name,vector,settings)
    except Exception as exc:
        result=dict(status='worker_failure',error=f'{type(exc).__name__}: {exc}',
                    history=[],x=list(vector),settings=asdict(settings))
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,previous)
    pack_rng(result,path)
    with gzip.open(str(path)+'.tmp','wt') as f:json.dump(result,f)
    Path(str(path)+'.tmp').replace(path)
    return result


def run(root=ROOT,maximum=96,hours=4.):
    root=Path(root);(root/'cache').mkdir(parents=True,exist_ok=True)
    (root/'best').mkdir(exist_ok=True)
    source_paths=[Path(__file__),Path(__file__).with_name('w2024_adapter.py'),
                  Path(__file__).with_name('selection.py'),
                  Path(__file__).parent.parent/'literature_ct'/'model.py',
                  Path(__file__).parent.parent/'literature_ct'/'materials.py',
                  PACKAGE_ROOT/'scripts'/'load_targets.py',REFERENCE]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    digest=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    atomic_json(root/'plan.json',dict(start_UTC=datetime.now(timezone.utc).isoformat(),
        source_hashes=hashes,source_digest=digest,conditions=CONDITIONS,
        bridge_scenarios=[0.,.25,.5],central_bridge=0.,
        RT_K_scenario=293.15,E_Pa_scenario=400e9,nu_scenario=.28,
        a0_over_W_scenario=.5,initial_compliance_scale_scenario=1.,
        maximum_submissions=maximum,wall_budget_s=hours*3600,
        parameter_names=NAMES,bounds=BOUNDS,
        caveat='Source has no individual a0, E, nu or electrical bridge calibration.'))
    ledger=root/'submissions.jsonl';start=time.monotonic();count=0
    inherited=np.array(json.loads(REFERENCE.read_text())['selection']['x'],float)
    bounds=np.array(BOUNDS,float)
    def log(event):
        event['UTC']=datetime.now(timezone.utc).isoformat()
        with ledger.open('a') as f:f.write(json.dumps(event)+'\n');f.flush();os.fsync(f.fileno())
    for index,name in enumerate(CONDITIONS):
        rng=np.random.default_rng(20261112+index)
        candidates=[inherited.copy()]
        for floor in (8.,10.,12.,14.,16.,18.,20.,24.):
            x=inherited.copy();x[1]=floor;candidates.append(x)
        for scale in (-.3,.3):
            x=inherited.copy();x[2]+=scale;candidates.append(x)
        results=[];seen=set()
        def batch(vectors,label,setting):
            nonlocal count
            for vector in vectors:
                x=np.clip(np.asarray(vector,float),bounds[:,0],bounds[:,1])
                if x[1]>=x[0]:continue
                descriptor=dict(condition=name,x=x.tolist(),settings=asdict(setting),
                                source_digest=digest)
                key=hashlib.sha256(json.dumps(descriptor,sort_keys=True).encode()).hexdigest()[:24]
                if key in seen:continue
                seen.add(key);path=root/'cache'/f'{key}.json.gz'
                if not path.exists():
                    if count>=maximum or time.monotonic()-start+setting.wall_limit_s+20>hours*3600:
                        continue
                    count+=1;log(dict(event='submitted',key=key,label=label,**descriptor))
                    result=evaluate(name,x.tolist(),setting,0.,path)
                    log(dict(event='returned',key=key,label=label,condition=name,
                             status=result['status'],error=result.get('error'),
                             elapsed_s=result.get('elapsed_s')))
                else:result=load(path,expand=False)
                assessment=score(name,result,0.)
                results.append(dict(key=key,x=x.tolist(),status=result['status'],
                                    assessment=assessment))
        coarse=Settings(bins=128,group=256,K_step_MPa=2.,
                        maximum_steps=20000,wall_limit_s=120.)
        batch(candidates,'seed_floor_profile',coarse)
        if results:
            results.sort(key=lambda r:r['assessment']['rank'] if r['assessment'] else [3,1,1e99])
            best=results[0]['x']
            local=[]
            for j in range(10):
                x=np.array(best);x+=rng.normal(size=7)*np.array([5.,.5,.1,5.,.15,5.,.15])
                local.append(x)
            batch(local,'local_joint',coarse)
            results.sort(key=lambda r:r['assessment']['rank'] if r['assessment'] else [3,1,1e99])
            selected=results[0]
            atomic_json(root/'best'/f'{name}.json',dict(selection=selected,
                        candidates=results,temperature_independent=True))
            print(name,'coarse',selected['assessment']['rank'],flush=True)
            fine=Settings(bins=256,group=128,K_step_MPa=1.,
                          maximum_steps=30000,wall_limit_s=240.)
            prior=len(results);batch([selected['x']],'unchanged_256',fine)
            if len(results)>prior:
                confirmed=results[-1]
                result=load(root/'cache'/f"{confirmed['key']}.json.gz",expand=False)
                observed={str(b):score(name,result,b) for b in (0.,.25,.5)}
                atomic_json(root/'best'/f'{name}_confirmation.json',dict(
                    confirmed=confirmed,bridge_profiles=observed))
                print(name,'fine',observed['0.0']['rank'],flush=True)
    atomic_json(root/'FORWARD_COMPLETE.json',dict(submissions=count,
                elapsed_s=time.monotonic()-start,conditions_selected=len(list((root/'best').glob('*_confirmation.json')))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,default=ROOT)
    parser.add_argument('--maximum',type=int,default=96)
    parser.add_argument('--hours',type=float,default=4.)
    args=parser.parse_args();run(args.run,args.maximum,args.hours)
