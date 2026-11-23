"""Analysis-only elastic CT expected-event curve for A516 20 C seeds.

Uses native opening G*(stress), native three-hit Arrhenius hazard and the
native 20 nm physical increment. The expected-speed ODE omits evolving
plastic displacement, shielding, blunting and stochastic scatter. Its output
is never a confirmed material fit; selected vectors require native 1-D replay.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import differential_evolution
from scipy.special import gammainc
from scipy.stats import qmc

from ..literature_ct.specimen import from_config
from ..literature_ct.model import EVENT_M
from .a516_adapter import a516_config
from .a516_analytical_broad import (BASE, COD, HT, ROOT as BROAD,
    PAPER_POWER, context)
from .data import read_targets
from .logtail_refit import ROOT as CAMPAIGN
from .data import spacing_weights

ROOT=CAMPAIGN/'a516_scalar_curve_fit_20261112'
OPENING_COLUMNS=(0,1,2,7,8)
BOUNDS=((25.,155.),(2.,36.),(-.8,2.25),(0.,3.5),(-.8,1.8))


class ScalarCT:
    def __init__(self,conditions=(COD,HT),specimen_changes=None,
                 target_reader=read_targets):
        self.ctx=context()
        self.powers=PAPER_POWER
        self.cfg=a516_config(conditions[-1])
        self.specimen=from_config(self.cfg,**(specimen_changes or {}))
        self.speed=float(self.cfg['loading']['reported_speed_m_per_s'])
        self.targets={name:sorted(target_reader(name),
            key=lambda row:row['crack_extension_m']) for name in conditions}
        self.target=max(row['crack_extension_m'] for rows in self.targets.values()
                        for row in rows)*1.01
        self.grid=np.linspace(0.,self.target,512)
        self.C=np.array([self.specimen.compliance(self.specimen.a0_m+a)
                         for a in self.grid])
        self.Y=np.array([self.specimen.geometry_factor(self.specimen.a0_m+a)
                         for a in self.grid])

    def evaluate(self,opening,*,rtol=1e-5,atol=1e-10,max_step=10.):
        opening=np.asarray(opening,float)
        if opening.shape!=(5,) or opening[1]>=opening[0]:
            return dict(status='invalid_coordinates',cost=1e6)
        g0,gf,log_scale,B,log_onset=opening
        c=self.ctx; scale=10.**log_scale; onset=10.**log_onset
        maximum_t=5000.
        invalid=[False]

        def rhs(t,z):
            a=float(np.clip(z[0],0.,self.target))
            K=self.speed*t/np.interp(a,self.grid,self.C)*\
                np.interp(a,self.grid,self.Y)*1e-6
            stress=K*1e6/np.sqrt(2*np.pi*c['radius_m'])*1e-9
            G=gf+(g0-gf)*np.exp(-c['exp_a']*(stress/scale)**c['exp_n'])-\
                B*np.log1p((stress/onset)**2)
            if G<=0:
                invalid[0]=True
                return [0.]
            rate=gammainc(c['hits'],min(c['nu0_s']*np.exp(-G)*
                c['correlation_s'],1e12))/c['correlation_s']
            return [EVENT_M*rate]

        def reached(t,z):return z[0]-self.target
        reached.terminal=True
        try:
            solution=solve_ivp(rhs,(0.,maximum_t),[0.],rtol=rtol,atol=atol,
                max_step=max_step,events=reached)
        except (FloatingPointError,OverflowError,ValueError):
            return dict(status='numerical_failure',cost=1e6)
        if invalid[0]:return dict(status='nonpositive_barrier',cost=1e6)
        extension=np.maximum.accumulate(solution.y[0])
        support=min(float(extension[-1]/self.target),1.)
        if solution.status!=1 or support<1-1e-6:
            return dict(status='unsupported',support=support,
                cost=20.+20.*(1.-support),last_t_s=float(solution.t[-1]),
                last_extension_m=float(extension[-1]))
        metrics=[]
        for name,points in self.targets.items():
            xs=np.array([p['crack_extension_m'] for p in points])
            observed=np.array([p['value_SI'] for p in points])
            times=np.interp(xs,extension,solution.t)
            K=self.speed*times/np.interp(xs,self.grid,self.C)*\
                np.interp(xs,self.grid,self.Y)*1e-6
            predicted=(K*1e6)**2/self.specimen.Eprime_Pa
            weights=np.asarray(spacing_weights(points),float)
            mean=float(np.mean(observed))
            rms=float(np.sqrt(np.sum(weights*(predicted-observed)**2))/mean)
            rise=float(((predicted[-1]-predicted[0])-
                (observed[-1]-observed[0]))/mean)
            power=float(np.log(predicted[-1]/predicted[0])/
                np.log(xs[-1]/xs[0])) if predicted[0]>0 else 10.
            curvature=power-self.powers[name]
            metrics.append(dict(condition=name,rms_over_mean=rms,
                rise_error_over_mean=rise,power=power,
                first_J_N_m=float(predicted[0]),
                last_J_N_m=float(predicted[-1]),
                first_K_MPa_sqrt_m=float(K[0]),
                last_K_MPa_sqrt_m=float(K[-1]),
                cost=rms*rms+.35*rise*rise+.12*(curvature/.3)**2))
        cost=float(np.mean([m['cost'] for m in metrics]))
        return dict(status='complete',cost=cost,support=1.,
            last_t_s=float(solution.t[-1]),metrics=metrics,
            trajectory=dict(time_s=solution.t.tolist(),
                extension_m=extension.tolist()))


def run(root=ROOT,samples=1024,generations=45):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    model=ScalarCT()
    sampler=qmc.LatinHypercube(d=5,seed=2026111219)
    u=sampler.random(samples);bounds=np.asarray(BOUNDS)
    candidates=bounds[:,0]+u*(bounds[:,1]-bounds[:,0])
    baseline=BASE[list(OPENING_COLUMNS)]
    candidates=np.vstack([baseline,candidates])
    records=[]
    for index,x in enumerate(candidates):
        result=model.evaluate(x)
        records.append(dict(stage='latin_hypercube',index=index,
            opening=x.tolist(),status=result['status'],
            cost=result['cost'],support=result.get('support',0.),
            metrics=result.get('metrics')))
    complete=sorted((r for r in records if r['status']=='complete'),
                    key=lambda r:r['cost'])
    if len(complete)<10:
        (root/'REPORT.json').write_text(json.dumps(dict(records=records),indent=2)+'\n')
        return records
    initial=np.array([r['opening'] for r in complete[:40]])
    # Seed the differential-evolution population with a diverse prefix;
    # optimization remains bounded by the same declared analytic ranges.
    def objective(x):return model.evaluate(x)['cost']
    optimum=differential_evolution(objective,BOUNDS,init=initial,
        maxiter=generations,popsize=8,seed=2026111220,
        tol=.001,polish=False,workers=1,updating='immediate')
    top=[r['opening'] for r in complete[:8]]+[optimum.x.tolist()]
    # Preserve distinct opening surfaces, not just several nearly identical
    # optimizer vectors. Full histories and target-point predictions saved.
    unique=[]
    for row in top:
        if all(np.linalg.norm((np.asarray(row)-np.asarray(old))/
                np.array((20.,5.,.5,.5,.5)))>.1 for old in unique):
            unique.append(row)
    finalists=[]
    for index,opening in enumerate(unique):
        result=model.evaluate(opening,rtol=1e-7,atol=1e-12,max_step=2.)
        vector=BASE.copy();vector[list(OPENING_COLUMNS)]=opening
        finalists.append(dict(index=index,x=vector.tolist(),opening=opening,
            result=result))
    payload=dict(source=__file__,sha256=hashlib.sha256(
        Path(__file__).read_bytes()).hexdigest(),
        model='native Arrhenius expected-event elastic CT; no plastic state',
        assumptions=model.ctx,opening_bounds=BOUNDS,
        source_clock='1 um/s analyst scenario',
        samples=samples,generations=generations,
        sampled_complete=len(complete),
        baseline=records[0],
        best_sampled=complete[:10],
        optimizer=dict(x=optimum.x.tolist(),fun=float(optimum.fun),
            nfev=int(optimum.nfev),message=str(optimum.message)),
        finalists=finalists)
    (root/'REPORT.json').write_text(json.dumps(payload,indent=2)+'\n')
    with (root/'CANDIDATES.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=('stage','index','opening',
            'status','cost','support','metrics'))
        writer.writeheader();writer.writerows(records)
    return finalists


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--samples',type=int,
        default=1024);parser.add_argument('--generations',type=int,default=45)
    args=parser.parse_args();run(samples=args.samples,generations=args.generations)
