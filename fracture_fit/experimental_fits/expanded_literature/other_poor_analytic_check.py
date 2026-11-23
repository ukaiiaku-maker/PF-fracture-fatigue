"""Analytical expected-event screens for poor AA2090 and CuAl25 curves.

The scalar approximation is used to challenge the archived native fit, not
to promote an elastic curve to an elastic-plastic material fit.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc

from ..literature_ct.specimen import from_config
from .a516_scalar_curve_fit import ScalarCT,BOUNDS,OPENING_COLUMNS
from .aa2090_adapter import aa2090_config
from .copper_growth_selection import physical_growth_groups
from .copper_seb_adapter import SEBSpecimen,copper_main_config
from .data import read_targets
from .logtail_refit import ROOT as CAMPAIGN

ROOT=CAMPAIGN/'other_poor_analytic_check_20261113'
AA='AA2090_T81_LT_p25C'
CU='tahtinen1998_CuAl25_IG0_D_unirradiated_LT_20C'


def _model(kind):
    model=ScalarCT()
    if kind=='AA2090_25C':
        cfg=aa2090_config(AA)
        specimen=from_config(cfg)
        targets={AA:sorted(read_targets(AA),key=lambda r:r['crack_extension_m'])}
    elif kind=='CuAl25_20C':
        cfg=copper_main_config(CU)
        g,e=cfg['geometry'],cfg['elastic']
        specimen=SEBSpecimen(g['W_m'],g['B_m'],g['B_N_m'],g['a0_nominal_m'],
            e['E_Pa'],e['nu'],g['span_m'])
        targets={k[2]:sorted(rows,key=lambda r:r['crack_extension_m'])
            for k,rows in physical_growth_groups().items()
            if k[1]==CU}
    else:raise ValueError(kind)
    model.cfg=cfg;model.specimen=specimen
    model.speed=cfg['loading']['reported_speed_m_per_s']
    model.targets=targets
    model.powers={name:float(np.log(rows[-1]['value_SI']/rows[0]['value_SI'])/
        np.log(rows[-1]['crack_extension_m']/rows[0]['crack_extension_m']))
        for name,rows in targets.items()}
    model.target=max(r['crack_extension_m'] for rows in targets.values()
                     for r in rows)*1.01
    model.grid=np.linspace(0,model.target,512)
    model.C=np.array([specimen.compliance(specimen.a0_m+a) for a in model.grid])
    model.Y=np.array([specimen.geometry_factor(specimen.a0_m+a) for a in model.grid])
    return model


def _archived(kind):
    if kind=='AA2090_25C':
        p=CAMPAIGN/'aa2090_sourceclock'/'best'/f'{AA}_confirmation.json'
        return json.loads(p.read_text())['selection']['x']
    p=CAMPAIGN/'copper_physical_growth'/'best'/'CuAl25_20C_confirmation.json'
    return json.loads(p.read_text())['selection']['x']


def run(root=ROOT,samples=384,generations=15):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    output={}
    for index,kind in enumerate(('AA2090_25C','CuAl25_20C')):
        model=_model(kind)
        base=np.asarray(_archived(kind),float)
        bounds=np.asarray(BOUNDS,float)
        sample=qmc.LatinHypercube(d=5,seed=2026111303+index).random(samples)
        candidates=np.vstack((base[list(OPENING_COLUMNS)],
            bounds[:,0]+sample*(bounds[:,1]-bounds[:,0])))
        records=[]
        for opening in candidates:
            r=model.evaluate(opening)
            records.append(dict(opening=opening.tolist(),status=r['status'],
                cost=r['cost'],support=r.get('support',0.),metrics=r.get('metrics')))
        complete=sorted((r for r in records if r['status']=='complete'),
                        key=lambda r:r['cost'])
        optimum=None
        if len(complete)>=10:
            initial=np.array([r['opening'] for r in complete[:40]])
            opt=differential_evolution(lambda x:model.evaluate(x)['cost'],
                BOUNDS,init=initial,maxiter=generations,popsize=8,
                seed=2026111314+index,tol=.001,polish=False)
            optimum=dict(opening=opt.x.tolist(),cost=float(opt.fun),
                nfev=int(opt.nfev),result=model.evaluate(opt.x))
        output[kind]=dict(conditions=list(model.targets),paper_endpoint_powers=model.powers,
            geometry=model.cfg['geometry'],loading=model.cfg['loading'],
            archived_vector=base.tolist(),archived_scalar=records[0],
            sampled_complete=len(complete),best_sampled=complete[:5],
            optimum=optimum,assumption='elastic expected-event curve, fixed 100 nm tip; excludes native source, blunting, unload history and plastic J')
        (root/'REPORT.json').write_text(json.dumps(output,indent=2)+'\n')
        print(kind,len(complete),optimum['cost'] if optimum else None,flush=True)
    return output


if __name__=='__main__':run()
