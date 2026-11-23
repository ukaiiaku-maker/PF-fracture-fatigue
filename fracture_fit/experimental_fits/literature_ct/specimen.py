"""CT geometry; independent of Ast cantilever calibration (all quantities SI)."""
from dataclasses import dataclass
from functools import lru_cache
from math import sqrt

from .reference import (ct_K_shape, crconi_loadline_compliance_m_per_N,
                        ct_CMOD_compliance_m_per_N)


@dataclass(frozen=True)
class CTSpecimen:
    W_m: float
    B_gross_m: float
    B_N_m: float
    a0_m: float
    E_Pa: float
    nu: float
    machine_ratio: float = 0.
    # Optional elastic-compliance scenario. Unity preserves archived CT runs.
    # For an isotropic plane-strain K/J pair, 1-nu**2 approximately restores
    # dC/da = 2 B (K/P)**2 / Eprime to the transferred load-line polynomial.
    loadline_compliance_scale: float = 1.
    # Non-None selects the shared spatial external-field operator. Its name
    # is historical: shape=1 here is the CT K-dominant field, not a beam field.
    bending_opening_shape: object = 'ct_k_dominant'

    @property
    def B_m(self):
        """Net load-carrying front in the plastic virtual-work integral only."""
        return self.B_N_m

    @property
    def Eprime_Pa(self):
        return self.E_Pa / (1-self.nu**2)

    @property
    def shear_modulus_Pa(self):
        return self.E_Pa / (2*(1+self.nu))

    def opening_shape(self, a, x):
        # Explicit near-tip K-dominant approximation, NOT an FE CT stress field.
        return 1.

    def geometry_factor(self, a):
        return ct_K_shape(a/self.W_m)/sqrt(self.B_gross_m*self.B_N_m*self.W_m)

    def current_K_MPa_sqrt_m(self, force, a):
        return force*self.geometry_factor(a)*1e-6

    @lru_cache(maxsize=8192)
    def compliance(self, a):
        # Standard load-line polynomial, using E exactly as the CrCoNi paper.
        # Its transfer to Mo is a declared elastic calibration approximation.
        if self.loadline_compliance_scale <= 0:
            raise ValueError('load-line compliance scale must be positive')
        return self.loadline_compliance_scale * crconi_loadline_compliance_m_per_N(
            a,self.W_m,self.B_gross_m,self.B_N_m,self.E_Pa)

    @property
    def instrument_compliance_m_per_N(self):
        return self.machine_ratio*self.compliance(self.a0_m)

    def equilibrium_force(self, u, upl, a):
        return max((u-upl)/(self.compliance(a)+self.instrument_compliance_m_per_N),0.)

    def cmod_elastic(self, force, a):
        return force*ct_CMOD_compliance_m_per_N(a,self.W_m,self.B_gross_m,self.Eprime_Pa)


def from_config(cfg, **changes):
    g,e=cfg['geometry'],cfg['elastic']
    args=dict(W_m=g.get('W_m',g.get('W_m_nominal')),
              B_gross_m=g['B_m'],B_N_m=g['B_N_m'],a0_m=g['a0_nominal_m'],
              E_Pa=e.get('E_Pa',e.get('E_Pa_nominal')),
              nu=e.get('nu',e.get('nu_nominal')))
    args.update(changes)
    return CTSpecimen(**args)
