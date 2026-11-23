"""Unchanged-parameter spatial replays of cross-system analytical seeds."""
from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ..literature_ct.cache_io import load,pack_rng
from ..literature_ct.model import Settings
from ..literature_ct.objective import assess,curve
from .aa2090_adapter import simulate_aa2090
from .copper_growth_selection import physical_growth_groups
from .copper_seb_adapter import simulate_copper_main
from .data import read_targets
from .other_poor_analytic_check import ROOT as SCREEN,AA,CU
from .logtail_refit import ROOT as CAMPAIGN

ROOT=CAMPAIGN/'other_poor_native_check_20261113'


def _targets(kind):
    if kind=='AA2090_25C':return read_targets(AA)
    return [row for key,part in physical_growth_groups().items()
            if key[1]==CU for row in part]


def _score(result,kind):
    points=_targets(kind)
    check=assess(result,points)
    a,j=curve(result,'J_total_N_m')
    traces=[]
    for curve_id in sorted(set(p['curve_id'] for p in points)):
        subset=sorted((p for p in points if p['curve_id']==curve_id),
                      key=lambda p:p['crack_extension_m'])
        x0,x1=subset[0]['crack_extension_m'],subset[-1]['crack_extension_m']
        supported=a[0]<=x0 and a[-1]>=x1 and result['status']=='complete'
        if not supported:
            traces.append(dict(curve=curve_id,full_support=False))
            continue
        xm=np.sqrt(x0*x1);y0,ym,y1=np.interp([x0,xm,x1],a,j)
        obs0,obs1=subset[0]['value_SI'],subset[-1]['value_SI']
        paper_power=np.log(obs1/obs0)/np.log(x1/x0)
        paper_mid=(xm**paper_power-x0**paper_power)/(x1**paper_power-x0**paper_power)
        res=next(r for r in check['traces'] if r['trace']==curve_id)
        mean=float(np.mean([p['value_SI'] for p in subset]))
        traces.append(dict(curve=curve_id,full_support=True,
            rms_over_mean=float(res['weighted_RMS_SI']/mean),
            rise_over_mean=float((res['predicted_rise_SI']-res['observed_rise_SI'])/mean),
            first_J_N_m=float(y0),middle_J_N_m=float(ym),last_J_N_m=float(y1),
            normalized_middle_rise=float((ym-y0)/(y1-y0)) if y1>y0 else None,
            paper_middle_rise=float(paper_mid)))
    full=check['full_support'] and all(r['full_support'] for r in traces)
    return full,check['support_fraction'],traces


def _one(root,kind,variant,vector,settings):
    condition=AA if kind=='AA2090_25C' else CU
    descriptor=dict(kind=kind,variant=variant,condition=condition,x=vector,
        settings=asdict(settings),opening_family='exp_log_tail_scaled',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    key=hashlib.sha256(json.dumps(descriptor,sort_keys=True).encode()).hexdigest()[:24]
    path=root/'cache'/f'{key}.json.gz'
    if path.exists():result=load(path,expand=False)
    else:
        if kind=='AA2090_25C':result=simulate_aa2090(condition,vector,settings,
            opening_family='exp_log_tail_scaled')
        else:result=simulate_copper_main(condition,vector,settings,
            opening_family='exp_log_tail_scaled')
        pack_rng(result,path)
        with gzip.open(str(path)+'.tmp','wt') as stream:json.dump(result,stream)
        Path(str(path)+'.tmp').replace(path)
    full,support,traces=_score(result,kind)
    return dict(**descriptor,key=key,path=str(path),status=result['status'],
        elapsed_s=result.get('elapsed_s'),full_support=full,
        support_fraction=support,traces=traces,
        final_radius_m=result.get('history',[{}])[-1].get('radius_m'))


def run(root=ROOT):
    root=Path(root);(root/'cache').mkdir(parents=True,exist_ok=True)
    (root/'final_figures').mkdir(exist_ok=True)
    screen=json.loads((SCREEN/'REPORT.json').read_text())
    records=[]
    for kind in ('AA2090_25C','CuAl25_20C'):
        src=screen[kind]
        x=np.array(src['archived_vector'],float)
        y=x.copy();y[[0,1,2,7,8]]=src['optimum']['opening']
        z=y.copy();z[3]=max(z[3],95.)
        settings=(Settings(bins=32,group=512,K_step_MPa=6.,
            maximum_steps=30000,wall_limit_s=240.,
            unload_spacing_m=12.7e-6,unload_coordinate='actuator',
            unload_fraction=.2) if kind=='AA2090_25C' else
            Settings(bins=32,group=512,K_step_MPa=8.,
                maximum_steps=40000,wall_limit_s=240.))
        for variant,vector in (('archived',x),('analytical_opening',y),
                               ('analytical_quiet_source',z)):
            row=_one(root,kind,variant,vector.tolist(),settings)
            records.append(row)
            (root/'REPORT.json').write_text(json.dumps(records,indent=2)+'\n')
            print(kind,variant,row['status'],round(row['support_fraction'],3),
                [round(t.get('rms_over_mean',-1),3) for t in row['traces']],flush=True)
        fig,ax=plt.subplots(figsize=(7,4.5))
        target=_targets(kind)
        for curve_id in sorted(set(p['curve_id'] for p in target)):
            subset=[p for p in target if p['curve_id']==curve_id]
            ax.scatter([p['crack_extension_m']*1e3 for p in subset],
                [p['value_SI']*1e-3 for p in subset],s=20,label=f'{curve_id} paper')
        for row in records:
            if row['kind']!=kind:continue
            a,j=curve(load(row['path'],expand=False),'J_total_N_m')
            ax.plot(a*1e3,j*1e-3,label=row['variant'])
        ax.set(xlabel='Crack extension (mm)',ylabel='J (kJ/m²)',
            title=f'{kind}: native check of analytical seed')
        ax.legend(fontsize=7);fig.tight_layout()
        for ext in ('.png','.pdf'):
            fig.savefig(root/'final_figures'/f'{kind}_native_check{ext}',dpi=180)
        plt.close(fig)
    return records


if __name__=='__main__':run()
