"""Conditional W 2024 C(T)/DC(T) mechanics and crack-length observers.

The DC(T) K factor is Eq. (3) in the supplied paper. Its compliance derivative
is fixed by elastic energy reciprocity. The absolute initial compliance and
electrical bridge bias remain declared scenarios, not fitted measurements.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from math import sqrt

import numpy as np

from ..literature_ct import model as ct_model
from ..literature_ct.model import Settings
from ..literature_ct.specimen import CTSpecimen
from ..literature_ct.reference import crconi_loadline_compliance_m_per_N, ct_K_shape
from .data import condition_config

_NODES,_WEIGHTS=np.polynomial.legendre.leggauss(32)


def dct_K_shape(alpha):
    a=np.asarray(alpha,float)
    if np.any((a<=0)|(a>=1)):raise ValueError('DC(T) a/W outside physical range')
    return ((2+a)/(1-a)**1.5 *
            (.76+4.8*a-11.58*a*a+11.43*a**3-4.08*a**4))


@dataclass(frozen=True)
class DCTSpecimen:
    W_m: float
    B_gross_m: float
    B_N_m: float
    a0_m: float
    E_Pa: float
    nu: float
    machine_ratio: float=0.
    initial_compliance_scale: float=1.
    bending_opening_shape: object='dct_k_dominant'

    @property
    def B_m(self):return self.B_N_m
    @property
    def Eprime_Pa(self):return self.E_Pa/(1-self.nu**2)
    @property
    def shear_modulus_Pa(self):return self.E_Pa/(2*(1+self.nu))
    def opening_shape(self,a,x):return 1.
    def geometry_factor(self,a):return float(dct_K_shape(a/self.W_m))/(
        self.B_gross_m*sqrt(self.W_m))
    def current_K_MPa_sqrt_m(self,force,a):return force*self.geometry_factor(a)*1e-6
    @property
    def initial_compliance_m_per_N(self):
        return self.initial_compliance_scale*crconi_loadline_compliance_m_per_N(
            self.a0_m,self.W_m,self.B_gross_m,self.B_N_m,self.E_Pa)
    @lru_cache(maxsize=16384)
    def compliance(self,a):
        if not self.a0_m<=a<.95*self.W_m:raise ValueError('DC(T) compliance outside declared ligament')
        if a==self.a0_m:return self.initial_compliance_m_per_N
        mid=(a+self.a0_m)/2;half=(a-self.a0_m)/2
        alpha=(mid+half*_NODES)/self.W_m
        integral=half*float(np.dot(_WEIGHTS,dct_K_shape(alpha)**2))
        # dC/da=2B/P² * (K²/E') for the reported K=P f/(B sqrt(W)).
        return self.initial_compliance_m_per_N+2*integral/(
            self.B_gross_m*self.W_m*self.Eprime_Pa)
    @property
    def instrument_compliance_m_per_N(self):
        return self.machine_ratio*self.initial_compliance_m_per_N
    def equilibrium_force(self,u,upl,a):
        return max((u-upl)/(self.compliance(a)+self.instrument_compliance_m_per_N),0.)
    def cmod_elastic(self,force,a):
        # No independent DC(T) CMOD calibration in the source package.
        return None


def w2024_config(condition_id,*,RT_K=293.15,E_Pa=400e9,nu=.28,
                 a0_over_W=.5,initial_compliance_scale=1.):
    source=condition_config(condition_id)
    if source['paper_id']!='gludovatz2024_tungsten':raise ValueError('Expected W 2024 condition')
    if RT_K not in (293.15,298.15) or E_Pa not in (350e9,400e9,450e9) or nu not in (.25,.28,.30):
        raise ValueError('W 2024 numeric RT or elastic choice outside declared scenarios')
    if a0_over_W not in (.45,.5,.55) or initial_compliance_scale not in (.5,1.,2.):
        raise ValueError('W 2024 geometry/compliance choice outside declared scenarios')
    g=source['geometry'];W=float(g['W_m']);B=float(g['B_m'])
    kind=g['kind']
    T=source['temperature_K'] if source['temperature_K'] is not None else RT_K
    return dict(paper_id=source['paper_id'],condition_id=condition_id,
        material_id=source['material_ids'][0],temperature_K=float(T),
        geometry=dict(kind=kind,W_m=W,B_m=B,B_N_m=B,
                      a0_nominal_m=a0_over_W*W,a0_profile_m=[.45*W,.5*W,.55*W]),
        elastic=dict(E_Pa=E_Pa,nu=nu),
        loading=dict(reported_speed_m_per_s=float(g['crosshead_speed_m_per_s'])),
        required_extension_m=float(source['default_selected_extension_max_m']),
        source_status=dict(a0='unreported; a0/W scenario',E_nu='unreported; scenario',
            RT='unreported numeric RT; scenario' if source['temperature_K'] is None else 'reported',
            compliance='DC(T) initial scale is CT-compliance hypothesis; derivative uses DC(T) K reciprocity',
            observation='SEM surface length' if kind=='C(T)' else 'DC electrical apparent length; bridge profile required'),
        initial_compliance_scale=initial_compliance_scale)


def w2024_observed_curve(result,*,bridge_fraction=0.):
    """Return the paper's reported K against its measurement-space extension.

    A positive bridge fraction reduces apparent electrical length. The same
    apparent length enters the reported K factor, while kinetics used true a.
    """
    if bridge_fraction not in (0.,.25,.5):raise ValueError('Undeclared bridge sensitivity')
    cfg=result['expanded_config'];g=cfg['geometry']
    if g['kind']=='C(T)' and bridge_fraction!=0:raise ValueError('SEM length has no electrical bridge mapping')
    W=g['W_m'];B=g['B_m'];a0=g['a0_nominal_m']
    shape=ct_K_shape if g['kind']=='C(T)' else dct_K_shape
    # Repeated pre-growth extensions are accepted load states, not distinct
    # R-curve x positions. Keep the last loading state at each extension.
    points={}
    for h in result['history']:
        extension=(1-bridge_fraction)*h['extension_m']
        a_app=a0+extension
        K=h['force_N']*float(shape(a_app/W))/(B*sqrt(W))
        points[extension]=K
    return np.asarray(sorted(points.items()),float)


def simulate_w2024(condition_id,vector,settings=None,*,RT_K=293.15,E_Pa=400e9,
                   nu=.28,a0_over_W=.5,initial_compliance_scale=1.,
                   specimen_changes=None,opening_family='exp_constant_floor',
                   checkpoint_dir=None,resume_checkpoint=None):
    cfg=w2024_config(condition_id,RT_K=RT_K,E_Pa=E_Pa,nu=nu,
        a0_over_W=a0_over_W,initial_compliance_scale=initial_compliance_scale)
    original_from=ct_model.from_config;original_physics=ct_model.physics_record
    def specimen_from(_cfg,**changes):
        g=_cfg['geometry'];e=_cfg['elastic']
        common=dict(W_m=g['W_m'],B_gross_m=g['B_m'],B_N_m=g['B_N_m'],
                    a0_m=g['a0_nominal_m'],E_Pa=e['E_Pa'],nu=e['nu'])
        if g['kind']=='DC(T)':
            common['initial_compliance_scale']=_cfg['initial_compliance_scale']
            common.update(changes);return DCTSpecimen(**common)
        common.update(changes);return CTSpecimen(**common)
    def tungsten_record(base,specimen,material_id,bins,**geometry_lengths):
        if material_id!=cfg['material_id']:raise ValueError('Material identity mismatch')
        p=original_physics(base,specimen,'Mo_BCC_effective_geometry',bins,
                           **geometry_lengths)
        grain=80e-6 if 'recrystallized' in material_id else 40e-6
        p=replace(p,b_m=.274e-9,active_strip_width_m=grain,
                  reference_front_width_m=grain,maximum_front_width_m=grain,
                  reference_source_area_m2=1e-9*grain)
        p.validate();return p
    ct_model.from_config=specimen_from;ct_model.physics_record=tungsten_record
    monitor=None
    limit=getattr(settings,'prospect_reject_cost',None)
    if limit is not None:
        # Search screen: stop once the prospective final cost (same cost as
        # the final assessment) exceeds the declared limit.
        from .cross_system_stateful_refit import grouped_observations
        from .prospect import prospect
        observations=grouped_observations(condition_id)
        def monitor(rows):
            verdict=prospect(rows,cfg,observations)
            if verdict['cost'] is not None and verdict['cost']>float(limit):
                return dict(verdict,reject_cost=float(limit),rows_reviewed=len(rows))
            return None
    try:result=ct_model.simulate(cfg,vector,settings or Settings(),specimen_changes,
                                 opening_family=opening_family,progress_monitor=monitor,
                                 checkpoint_dir=checkpoint_dir,
                                 resume_checkpoint=resume_checkpoint)
    finally:ct_model.from_config=original_from;ct_model.physics_record=original_physics
    result['expanded_config']=cfg
    result['source_status']=cfg['source_status']
    return result
