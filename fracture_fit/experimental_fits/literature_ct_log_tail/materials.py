"""The previously used fatigue smooth-tail law, bound to the CT opening path.

The logarithmic term makes the raw Arrhenius rate a power of stress once the
early exponential has decayed. Its untruncated energy is only admissible over
stresses for which it stays positive; there is no numerical barrier clip here.
"""
from dataclasses import dataclass, replace
import numpy as np
from ..literature_ct.materials import (material as exp_material, KB, BOUNDS as EXP_BOUNDS,
                                       BarrierlessCleavageError)

TAIL_SCALE_PA = 1e9  # Same fixed scale as the prior Holper fatigue implementation.
NAMES = ('opening_G0_over_kT', 'opening_initial_floor_over_kT',
         'log10_opening_EXP_scale_GPa', 'emission_G_over_kT',
         'log10_emission_scale_GPa', 'Peierls_G_over_kT',
         'log10_Peierls_scale_GPa', 'log_tail_B_over_kT')
BOUNDS = EXP_BOUNDS + ((0., 5.),)


@dataclass(frozen=True)
class ExpLogTailSurface:
    early: object
    tail_eV: float
    tail_scale_Pa: float = TAIL_SCALE_PA

    def __post_init__(self):
        if not np.isfinite(self.tail_eV) or self.tail_eV < 0 or self.tail_scale_Pa <= 0:
            raise ValueError('invalid logarithmic tail')

    @property
    def G00_eV(self): return self.early.G00_eV
    @property
    def gT_eV_per_K(self): return self.early.gT_eV_per_K
    @property
    def sigc0_Pa(self): return self.early.sigc0_Pa
    @property
    def sT_Pa_per_K(self): return self.early.sT_Pa_per_K
    @property
    def Tref_K(self): return self.early.Tref_K

    def untruncated_eV(self, stress_Pa, T_K):
        sigma = np.asarray(stress_Pa, dtype=float)
        if not np.all(np.isfinite(sigma)) or not np.isfinite(T_K) or T_K <= 0:
            raise ValueError('nonfinite stress or invalid temperature')
        positive = np.maximum(sigma, 0.)
        return self.early.barrier_eV(positive, T_K) - self.tail_eV*np.log1p((positive/self.tail_scale_Pa)**2)

    def barrier_eV(self, stress_Pa, T_K):
        G = self.untruncated_eV(stress_Pa, T_K)
        if np.any(G <= 0) or not np.all(np.isfinite(G)):
            raise BarrierlessCleavageError('log-tail opening barrier nonpositive outside checked stress domain')
        return G

    values_eV = barrier_eV

    def derivative_eV_per_Pa(self, stress_Pa, T_K):
        self.barrier_eV(stress_Pa, T_K)
        s = np.maximum(np.asarray(stress_Pa, dtype=float), 0.)
        g0 = self.early.zero_stress_eV(T_K)
        floor = min(self.early.floor_max_fraction*g0,
                    max(self.early.floor_min_eV,self.early.floor_fraction*g0))
        scale = self.early.characteristic_stress_Pa(T_K)
        a = max(float(self.early.exp_a), 0.)
        n = max(float(self.early.exp_n), 1e-9)
        x = s/scale
        with np.errstate(divide='ignore',invalid='ignore'):
            early = -(g0-floor)*a*n/scale*np.power(x,n-1)*np.exp(-a*np.power(x,n))
        early = np.where(s>0,early,0.)
        return early - 2*self.tail_eV*s/(self.tail_scale_Pa**2+s*s)

    def activation_volume_m3(self, stress_Pa, T_K):
        return -1.602176634e-19*self.derivative_eV_per_Pa(stress_Pa,T_K)


def material(base,T_K,x,material_id):
    x=np.asarray(x,float)
    if x.shape!=(8,) or not np.all(np.isfinite(x)):
        raise ValueError('eight finite coordinates required')
    candidate=exp_material(base,T_K,x[:7],material_id)
    surface=ExpLogTailSurface(candidate.cleavage,float(x[7])*KB*T_K)
    return replace(candidate,cleavage=surface,candidate_id=candidate.candidate_id+'_EXP_LOG_TAIL')
