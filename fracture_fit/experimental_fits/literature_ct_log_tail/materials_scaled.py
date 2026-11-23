"""CT EXP plus logarithmic tail with an independently fitted onset scale."""
from dataclasses import replace
import numpy as np
from ..literature_ct.materials import material as exp_material,KB,BOUNDS as EXP_BOUNDS
from .materials import ExpLogTailSurface

NAMES=('opening_G0_over_kT','opening_initial_floor_over_kT',
       'log10_opening_EXP_scale_GPa','emission_G_over_kT',
       'log10_emission_scale_GPa','Peierls_G_over_kT',
       'log10_Peierls_scale_GPa','log_tail_B_over_kT',
       'log10_log_tail_onset_GPa')
BOUNDS=EXP_BOUNDS+((0.,5.),(-1.,4.))


def material(base,T_K,x,material_id):
    x=np.asarray(x,float)
    if x.shape!=(9,) or not np.all(np.isfinite(x)):
        raise ValueError('nine finite coordinates required')
    candidate=exp_material(base,T_K,x[:7],material_id)
    opening=ExpLogTailSurface(candidate.cleavage,float(x[7])*KB*T_K,10**float(x[8])*1e9)
    return replace(candidate,cleavage=opening,candidate_id=candidate.candidate_id+'_EXP_LOG_TAIL_SCALED')
