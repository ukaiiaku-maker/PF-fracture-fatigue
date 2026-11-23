"""Exact single-basis v12 opening law, separately calibrated for Ast tungsten.

No fatigue material coefficients or event kinetics are changed by this module.
The native evaluator owns Arrhenius/cooperative rates and first passage.
"""
from dataclasses import dataclass
import numpy as np

KB_EV_PER_K = 8.617333262145e-5
EV_J = 1.602176634e-19


@dataclass(frozen=True)
class SlopingFloorSurface:
    floor_eV: float
    amplitude_eV: float
    sigma_b_Pa: float
    exponent: float
    smoothing_ratio: float = 1e-4
    activation_entropy_kB: float = 0.0
    Tref_K: float = 300.0
    attempt_frequency_s: float = 1e12

    def validate(self):
        values = np.array(list(self.__dict__.values()), dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError('Nonfinite sloping-floor parameter')
        if min(self.floor_eV, self.sigma_b_Pa, self.exponent,
               self.smoothing_ratio, self.Tref_K, self.attempt_frequency_s) <= 0 or self.amplitude_eV < 0:
            raise ValueError('Invalid sloping-floor domain')
        if not np.isfinite(self.denominator) or self.denominator <= 0:
            raise ValueError('Unresolved smoothing normalization')

    @property
    def denominator(self):
        p, eta = self.exponent, self.smoothing_ratio
        return (1 + eta * eta)**(.5 * p) - eta**p

    def _basis(self, sigma_Pa):
        sigma = np.asarray(sigma_Pa, dtype=float)
        if not np.all(np.isfinite(sigma)):
            raise ValueError('Nonfinite local opening stress')
        u = np.maximum(sigma, 0.) / self.sigma_b_Pa
        z = ((u*u + self.smoothing_ratio**2)**(.5*self.exponent)
             - self.smoothing_ratio**self.exponent) / self.denominator
        return np.exp(-z)

    def barrier_eV(self, sigma_Pa, T_K):
        if not np.isfinite(T_K) or T_K <= 0:
            raise ValueError('Invalid temperature')
        floor = self.floor_eV - KB_EV_PER_K*self.activation_entropy_kB*(T_K-self.Tref_K)
        # Reject extrapolation relying on the legacy numerical floor clip.
        if floor <= 0:
            raise ValueError('Thermal extrapolation gives nonpositive asymptote')
        return floor + self.amplitude_eV*self._basis(sigma_Pa)

    values_eV = barrier_eV

    def derivative_eV_per_Pa(self, sigma_Pa, T_K=None):
        sigma = np.asarray(sigma_Pa, dtype=float)
        if T_K is not None:
            self.barrier_eV(sigma, T_K)
        u = np.maximum(sigma, 0.)/self.sigma_b_Pa
        dz = (self.exponent*u*(u*u+self.smoothing_ratio**2)**(.5*self.exponent-1)
              / (self.sigma_b_Pa*self.denominator))
        return -self.amplitude_eV*self._basis(sigma)*dz

    def activation_volume_m3(self, sigma_Pa, T_K=None):
        return -EV_J*self.derivative_eV_per_Pa(sigma_Pa, T_K)

    # Legacy material-domain inspectors only; not alternate constitutive laws.
    @property
    def G00_eV(self): return self.floor_eV+self.amplitude_eV
    @property
    def gT_eV_per_K(self): return -KB_EV_PER_K*self.activation_entropy_kB
    @property
    def sigc0_Pa(self): return self.sigma_b_Pa
    @property
    def sT_Pa_per_K(self): return 0.
