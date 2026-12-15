"""Versioned positive EXP plasticity barriers with explicit affine floors.

Reference free energies are eV at Tref; gradients eV/K; stresses Pa; T in K.
Entropy in the CSV is in kB. The supported temperature domain is 275--1325 K.
Opening and its completion map are unchanged by this module.
"""
from dataclasses import dataclass
import math
import numpy as np

KB = 8.617333262145e-5
TLOW, THIGH = 275., 1325.

@dataclass(frozen=True)
class PositiveExpBarrier:
    G00_eV: float
    gT_eV_per_K: float
    sigc0_Pa: float
    exp_a: float
    exp_n: float
    floor_Gref_eV: float
    floor_gT_eV_per_K: float
    Tref_K: float = 481.33
    stress_law: str = 'constant'
    sigma_min_ratio: float = .1
    transition_K: float = 800.
    transition_width_K: float = 150.
    tail_power: float = 0.
    tail_scale_ratio: float = 1.
    tail_exponent: float = 1.
    attempt_frequency_s: float = 1e11
    is_transport: bool = False

    def characteristic_stress_Pa(self, T_K):
        T=float(T_K); q=self.sigma_min_ratio; w=self.transition_width_K
        if self.stress_law == 'constant': factor=1.
        elif self.stress_law == 'bounded_exponential':
            # sigc0 denotes the scale at the lower domain endpoint.
            factor=q+(1.-q)*math.exp(-(T-TLOW)/w)
        elif self.stress_law == 'logistic':
            factor=q+(1.-q)*float(np.exp(-np.logaddexp(0.,(T-self.transition_K)/w)))
        else: raise ValueError(self.stress_law)
        value=self.sigc0_Pa*factor
        if not math.isfinite(value) or value<=0:raise ValueError('Nonpositive stress scale')
        return value

    def zero_stress_eV(self,T_K):
        return self.G00_eV+self.gT_eV_per_K*(float(T_K)-self.Tref_K)

    def barrier_eV(self,stress_Pa,T_K):
        T=float(T_K)
        if not TLOW-1e-6 <= T <= THIGH+1e-6:raise ValueError('Outside declared temperature domain')
        G0=self.zero_stress_eV(T)
        F=self.floor_Gref_eV+self.floor_gT_eV_per_K*(T-self.Tref_K)
        if not 0<F<=G0 or self.exp_a<=0 or self.exp_n<=0:raise ValueError('Require 0 < floor <= G0 and positive EXP shapes')
        s=np.maximum(np.asarray(stress_Pa,dtype=float),0.)
        x=s/self.characteristic_stress_Pa(T)
        tail=1. if self.tail_power==0 else (1.+(x/self.tail_scale_ratio)**self.tail_power)**(-self.tail_exponent)
        return F*tail+(G0-F)*np.exp(-self.exp_a*x**self.exp_n)

    values_eV=barrier_eV

    def rate(self,stress_Pa,T_K):
        return self.attempt_frequency_s*np.exp(-self.barrier_eV(stress_Pa,T_K)/(KB*float(T_K)))

    def diagnostic(self,stress_Pa,T_K):
        """Partial derivatives hold physical stress and external state fixed."""
        s=max(float(stress_Pa),0.);T=float(T_K);scale=self.characteristic_stress_Pa(T)
        if self.stress_law=='constant':dscale=0.
        elif self.stress_law=='bounded_exponential':dscale=-(scale-self.sigc0_Pa*self.sigma_min_ratio)/self.transition_width_K
        else:
            logistic=float(np.exp(-np.logaddexp(0.,(T-self.transition_K)/self.transition_width_K)))
            dscale=-self.sigc0_Pa*(1.-self.sigma_min_ratio)*logistic*(1.-logistic)/self.transition_width_K
        G0=self.zero_stress_eV(T);F=self.floor_Gref_eV+self.floor_gT_eV_per_K*(T-self.Tref_K)
        x=s/scale;z=self.exp_a*x**self.exp_n;A=math.exp(-z)
        u=(x/self.tail_scale_ratio)**self.tail_power if self.tail_power else 0.
        h=(1.+u)**(-self.tail_exponent) if self.tail_power else 1.
        tail_factor=self.tail_exponent*self.tail_power*u/(1.+u)
        dT=self.floor_gT_eV_per_K*h+F*h*tail_factor*dscale/scale+(self.gT_eV_per_K-self.floor_gT_eV_per_K)*A+(G0-F)*A*z*self.exp_n*dscale/scale
        ds=None if s==0 else -(F*h*tail_factor+(G0-F)*A*z*self.exp_n)/s
        G=float(self.barrier_eV(s,T))
        return {'barrier_eV':G,'stress_scale_Pa':scale,'floor_branch_eV':F,'partial_G_partial_T_fixed_stress_state_eV_K':dT,'activation_entropy_kB':-dT/KB,'partial_G_partial_sigma_eV_Pa':ds,'activation_volume_m3':None if ds is None else -ds*1.602176634e-19,'fixed_stress_log_rate_thermal_derivative_per_K':(G-T*dT)/(KB*T*T),'derivative_convention':'fixed physical stress and frozen external state'}


@dataclass(frozen=True)
class PositiveExpTransport(PositiveExpBarrier):
    def as_surface(self,parent):
        return self

    @property
    def H0_eV(self):
        # Historical name: this is reference free energy, not H(T=0).
        return self.G00_eV

    @property
    def activation_entropy_kB(self):return -self.gT_eV_per_K/KB


def plasticity_from_registry_row(row):
    def value(key,default=None):
        raw=row.get(key)
        if raw is None or str(raw).strip()=='':
            if default is None:raise ValueError(f'Missing positive-floor field {key}')
            raw=default
        result=float(raw)
        if not math.isfinite(result):raise ValueError(f'Nonfinite field {key}')
        return result
    if value('emit_sT_GPa_per_K',0.)!=0.:
        raise ValueError('Positive EXP v2 requires its explicit stress-law fields; affine stress slope must be zero')
    result={}
    for name,nu in [('emit',1e11),('peierls',value('peierls_nu0_s')),('taylor',value('taylor_nu0_s'))]:
        G=value('emit_G00_eV') if name=='emit' else value(name+'_H0_eV')
        g=value('emit_gT_eV_per_K') if name=='emit' else -value(name+'_activation_entropy_kB')*KB
        constructor=PositiveExpBarrier if name=='emit' else PositiveExpTransport
        surface=constructor(G00_eV=G,gT_eV_per_K=g,sigc0_Pa=value('emit_sigc0_GPa')*1e9,exp_a=value(name+'_exp_a'),exp_n=value(name+'_exp_n'),floor_Gref_eV=value(name+'_floor_Gref_eV'),floor_gT_eV_per_K=-value(name+'_floor_entropy_kB')*KB,Tref_K=value('Tref_K'),stress_law=row.get('stress_law') or 'constant',sigma_min_ratio=value('sigma_min_ratio',.1),transition_K=value('transition_K',800.),transition_width_K=value('transition_width_K',150.),tail_power=value('tail_power',0.),tail_scale_ratio=value('tail_scale_ratio',1.),tail_exponent=value('tail_exponent',1.),attempt_frequency_s=nu,is_transport=name!='emit')
        if surface.sigc0_Pa<=0 or not 0<surface.sigma_min_ratio<=1 or surface.transition_width_K<=0 or surface.tail_scale_ratio<=0 or surface.tail_power<0 or surface.tail_exponent<=0:
            raise ValueError('Invalid positive stress-scale or power-tail parameters')
        for T in [TLOW,THIGH]:surface.barrier_eV(np.array([0.,3e10]),T)
        result[name]=surface
    return result['emit'],result['peierls'],result['taylor']
