"""Accepted-state plastic work and paper continuous J, never actuator area."""
from dataclasses import dataclass
from .reference import crconi_Jpl_increment_N_per_m


@dataclass
class CTObserver:
    Jpl: float = 0.
    plastic_area_J: float = 0.

    def advance(self,specimen,force0,force1,upl0,upl1,a0,a1):
        dA=.5*(force0+force1)*(upl1-upl0)
        self.plastic_area_J+=dA
        self.Jpl=crconi_Jpl_increment_N_per_m(
            self.Jpl,dA,a0,a1,specimen.W_m,specimen.B_N_m)
        K=force1*specimen.geometry_factor(a1)
        Jel=K*K/specimen.Eprime_Pa
        return Jel,self.Jpl,Jel+self.Jpl
