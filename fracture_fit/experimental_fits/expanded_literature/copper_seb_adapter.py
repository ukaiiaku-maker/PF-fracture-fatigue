"""Conditional Tahtinen 1998 copper SE(B) force, compliance and J mapping.

The source reports a 3x4x27 mm three-point bend bar, approximately a0/W=.5,
20% side grooves, 0.25 um/s displacement rate and ASTM E1737 J-R reduction.
Support span, E/nu and load-line versus actuator displacement calibration are
not supplied. Their central cases are explicit. This adapter never uses the
CT or Ast J operator for a bend specimen.
"""
from __future__ import annotations

from dataclasses import dataclass,replace
from functools import lru_cache
from math import sqrt

import numpy as np

from ..literature_ct import model as ct_model
from ..literature_ct.model import Settings
from .data import condition_config
from .selection import copper_correlated_curve_groups

_NODES,_WEIGHTS=np.polynomial.legendre.leggauss(32)
SPAN_SCENARIOS_M=(.012,.016,.020)
E_SCENARIOS_PA=(100e9,120e9,140e9)
NU_SCENARIOS=(.30,.34,.37)
A0_FRACTIONS=(.45,.5,.55)


def seb_K_shape(alpha):
    x=np.asarray(alpha,float)
    if np.any((x<=0)|(x>=1)):raise ValueError('SE(B) a/W outside physical range')
    return 3*np.sqrt(x)*(1.99-x*(1-x)*(2.15-3.93*x+2.7*x*x))/(
        2*(1+2*x)*(1-x)**1.5)


@dataclass(frozen=True)
class SEBSpecimen:
    W_m:float
    B_gross_m:float
    B_N_m:float
    a0_m:float
    E_Pa:float
    nu:float
    span_m:float
    initial_compliance_scale:float=1.
    machine_ratio:float=0.
    bending_opening_shape:object='seb_k_dominant'

    @property
    def B_m(self):return self.B_N_m
    @property
    def Eprime_Pa(self):return self.E_Pa/(1-self.nu**2)
    @property
    def shear_modulus_Pa(self):return self.E_Pa/(2*(1+self.nu))
    def opening_shape(self,a,x):return 1.
    def geometry_factor(self,a):
        return self.span_m*float(seb_K_shape(a/self.W_m))/(
            sqrt(self.B_gross_m*self.B_N_m)*self.W_m**1.5)
    def current_K_MPa_sqrt_m(self,force,a):return force*self.geometry_factor(a)*1e-6
    @property
    def initial_compliance_m_per_N(self):
        alpha=self.a0_m/self.W_m
        poly=1.193-1.98*alpha+4.478*alpha**2-4.443*alpha**3+1.739*alpha**4
        Be=self.B_gross_m-(self.B_gross_m-self.B_N_m)**2/self.B_gross_m
        # Standard ASTM E1820 SE(B) (S/W=4) load-line compliance, used as a
        # central hypothesis because the report does not publish
        # specimen-specific slopes: C = (S/(W-a))**2 * poly / (E' Be).
        # Its a-derivative agrees with K reciprocity, 2 S^2 f^2/(B W^3 E'),
        # to a few percent. The earlier 4/(E Be) prefactor gave a ~4.7x too
        # compliant C0 whose derivative contradicted that reciprocity.
        return self.initial_compliance_scale/(self.Eprime_Pa*Be)*(
            self.span_m/(self.W_m-self.a0_m))**2*poly
    @lru_cache(maxsize=16384)
    def compliance(self,a):
        if not self.a0_m<=a<.95*self.W_m:raise ValueError('SE(B) crack outside support')
        if a==self.a0_m:return self.initial_compliance_m_per_N
        mid=(a+self.a0_m)/2;half=(a-self.a0_m)/2
        alpha=(mid+half*_NODES)/self.W_m
        integral=half*float(np.dot(_WEIGHTS,seb_K_shape(alpha)**2))
        return self.initial_compliance_m_per_N+2*self.span_m**2*integral/(
            self.B_gross_m*self.W_m**3*self.Eprime_Pa)
    @property
    def instrument_compliance_m_per_N(self):
        return self.machine_ratio*self.initial_compliance_m_per_N
    def equilibrium_force(self,u,upl,a):
        return max((u-upl)/(self.compliance(a)+self.instrument_compliance_m_per_N),0.)
    def cmod_elastic(self,force,a):return None


@dataclass
class SEBObserver:
    Jpl:float=0.
    plastic_area_J:float=0.
    def advance(self,specimen,force0,force1,upl0,upl1,a0,a1):
        if a1<a0 or a1>=specimen.W_m:raise ValueError('SE(B) invalid crack growth')
        b=specimen.W_m-a0
        dA=.5*(force0+force1)*(upl1-upl0)
        self.plastic_area_J+=dA
        factor=1-.9*(a1-a0)/b
        if factor<=0:raise ValueError('SE(B) J step consumes ligament')
        self.Jpl=(self.Jpl+1.9*dA/(specimen.B_N_m*b))*factor
        K=force1*specimen.geometry_factor(a1)
        Jel=K*K/specimen.Eprime_Pa
        return Jel,self.Jpl,Jel+self.Jpl


def copper_main_config(condition_id,*,span_m=.016,E_Pa=120e9,nu=.34,
                       a0_fraction=.5,initial_compliance_scale=1.):
    source=condition_config(condition_id)
    if source['paper_id']!='tahtinen1998_copper' or 'hardened' in condition_id:
        raise ValueError('Expected main-report copper SE(B) condition')
    if span_m not in SPAN_SCENARIOS_M or E_Pa not in E_SCENARIOS_PA or nu not in NU_SCENARIOS or a0_fraction not in A0_FRACTIONS or initial_compliance_scale not in (.5,1.,2.):
        raise ValueError('Copper source unknowns must use declared scenarios')
    groups=copper_correlated_curve_groups()
    rows=[r for key,part in groups.items() if key[1]==condition_id for r in part]
    if not rows:raise ValueError('No eligible correlated copper curve samples')
    return dict(paper_id=source['paper_id'],condition_id=condition_id,
        material_id=source['material_ids'][0],temperature_K=float(source['temperature_K']),
        geometry=dict(W_m=.004,B_m=.003,B_N_m=.0024,
                      a0_nominal_m=.004*a0_fraction,span_m=span_m),
        elastic=dict(E_Pa=E_Pa,nu=nu),
        loading=dict(reported_speed_m_per_s=.25e-6),
        required_extension_m=max(r['crack_extension_m'] for r in rows),
        initial_compliance_scale=initial_compliance_scale,
        source_status=dict(span='unreported support span; analyst S/W scenario',
            E_nu='unreported numerical values; analyst scenario',
            a0='approximately 0.5 W; specimen values unavailable',
            C0='standard SE(B) load-line expression; not measured specimen slope',
            J='ASTM E1737 incremental SE(B) load-line η=1.9 γ=0.9; side-grooved K uses sqrt(B B_N)',
            extension='DC potential-drop apparent extension; blunting bias unresolved',
            interface='HIP-joint inhomogeneity cannot be represented by homogeneous adapter'))


def simulate_copper_main(condition_id,vector,settings=None,*,span_m=.016,
                         E_Pa=120e9,nu=.34,a0_fraction=.5,
                         initial_compliance_scale=1.,
                         opening_family='exp_constant_floor',
                         source_site_scale=1.,blunting_coefficient=None,
                         correlation_time_s=None,checkpoint_dir=None,
                         checkpoint_targets_m=(),resume_checkpoint=None,
                         stop_after_checkpoint=False):
    cfg=copper_main_config(condition_id,span_m=span_m,E_Pa=E_Pa,nu=nu,
        a0_fraction=a0_fraction,initial_compliance_scale=initial_compliance_scale)
    old_from=ct_model.from_config;old_record=ct_model.physics_record
    old_observer=ct_model.CTObserver
    def specimen_from(_cfg,**changes):
        g=_cfg['geometry'];e=_cfg['elastic']
        kwargs=dict(W_m=g['W_m'],B_gross_m=g['B_m'],B_N_m=g['B_N_m'],
            a0_m=g['a0_nominal_m'],span_m=g['span_m'],E_Pa=e['E_Pa'],nu=e['nu'],
            initial_compliance_scale=_cfg['initial_compliance_scale'])
        kwargs.update(changes);return SEBSpecimen(**kwargs)
    def copper_record(base,specimen,material_id,bins,**geometry_lengths):
        if material_id!=cfg['material_id']:raise ValueError('Copper material identity mismatch')
        p=old_record(base,specimen,'CrCoNi_effective_FCC_geometry',bins,
                     **geometry_lengths)
        grain=1e-6 if 'CuAl25' in material_id else 200e-6
        p=replace(p,b_m=.256e-9,active_strip_width_m=grain,
            reference_front_width_m=grain,maximum_front_width_m=grain,
            reference_source_area_m2=1e-9*grain)
        p.validate();return p
    ct_model.from_config=specimen_from;ct_model.physics_record=copper_record
    ct_model.CTObserver=SEBObserver
    try:result=ct_model.simulate(cfg,vector,settings or Settings(),
                                 opening_family=opening_family,
                                 source_site_scale=source_site_scale,
                                 blunting_coefficient=blunting_coefficient,
                                 correlation_time_s=correlation_time_s,
                                 checkpoint_dir=checkpoint_dir,
                                 checkpoint_targets_m=checkpoint_targets_m,
                                 resume_checkpoint=resume_checkpoint,
                                 stop_after_checkpoint=stop_after_checkpoint)
    finally:
        ct_model.from_config=old_from;ct_model.physics_record=old_record
        ct_model.CTObserver=old_observer
    result['expanded_config']=cfg
    return result
