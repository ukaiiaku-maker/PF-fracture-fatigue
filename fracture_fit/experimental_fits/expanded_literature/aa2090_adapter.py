"""Conditional AA2090-T81 C(T) mapping from the NASA report.

The report gives B and deep side grooves but omits W, a0 and nu. These
variables stay explicit scenario choices. The standard total-J observer is
the existing CT observer; opening/emission/glide remain native Arrhenius laws.
"""
from __future__ import annotations

import csv
from dataclasses import replace

from ..literature_ct import model as ct_model
from ..literature_ct.model import Settings
from .data import PACKAGE_ROOT,condition_config

W_SCENARIOS_M=(.024,.036,.048)
A0_FRACTIONS=(.45,.5,.55)
NU_SCENARIOS=(.30,.33,.36)
BN_SCENARIOS_M=(.0096,.012)


def aa2090_config(condition_id,*,W_m=.024,a0_fraction=.5,nu=.33,B_N_m=.0096):
    source=condition_config(condition_id)
    if source['paper_id']!='nasa1995_la2st' or not condition_id.startswith('AA2090_'):
        raise ValueError('Expected NASA AA2090 CT J-R condition')
    if W_m not in W_SCENARIOS_M or a0_fraction not in A0_FRACTIONS or nu not in NU_SCENARIOS or B_N_m not in BN_SCENARIOS_M:
        raise ValueError('AA2090 unknown geometry must be a declared scenario')
    path=PACKAGE_ROOT/'studies'/'nasa'/'data'/'nasa2090_reported_properties.csv'
    with path.open(newline='') as f:properties={r['condition_id']:r for r in csv.DictReader(f)}
    E=float(properties[condition_id]['E_GPa'])*1e9
    return dict(paper_id=source['paper_id'],condition_id=condition_id,
        material_id=source['material_ids'][0],temperature_K=float(source['temperature_K']),
        geometry=dict(W_m=W_m,B_m=.012,B_N_m=B_N_m,a0_nominal_m=a0_fraction*W_m,
                      a0_profile_m=[f*W_m for f in A0_FRACTIONS]),
        elastic=dict(E_Pa=E,nu=nu),
        loading=dict(reported_speed_m_per_s=4e-6),
        required_extension_m=float(source['default_selected_extension_max_m']),
        source_status=dict(W='unreported; analyst conditional scenario',
            a0='unreported; analyst a0/W scenario',nu='unreported; analyst scenario',
            B='12 mm reported',B_N='9.6 mm if grooves are 1.2 mm each face; 12 mm alternative',
            unload='12.7 um displacement spacing reported; depth and full clock unavailable',
            initiation='0.2 mm ASTM offset distinct from 0.1 mm alternative',
            mechanisms='voids/delamination not identified by effective Arrhenius barriers'))


def simulate_aa2090(condition_id,vector,settings=None,*,W_m=.024,a0_fraction=.5,
                    nu=.33,B_N_m=.0096,opening_family='exp_constant_floor',
                    source_site_scale=1.,blunting_coefficient=None,
                    correlation_time_s=None):
    cfg=aa2090_config(condition_id,W_m=W_m,a0_fraction=a0_fraction,nu=nu,B_N_m=B_N_m)
    original=ct_model.physics_record
    def alloy_record(base,specimen,material_id,bins,**geometry_lengths):
        if material_id!=cfg['material_id']:raise ValueError('Material identity mismatch')
        p=original(base,specimen,'CrCoNi_effective_FCC_geometry',bins,
                   **geometry_lengths)
        p=replace(p,b_m=.286e-9,active_strip_width_m=50e-6,
                  reference_front_width_m=50e-6,maximum_front_width_m=50e-6,
                  reference_source_area_m2=1e-9*50e-6)
        p.validate();return p
    ct_model.physics_record=alloy_record
    try:result=ct_model.simulate(cfg,vector,settings or Settings(),
                                 opening_family=opening_family,
                                 source_site_scale=source_site_scale,
                                 blunting_coefficient=blunting_coefficient,
                                 correlation_time_s=correlation_time_s)
    finally:ct_model.physics_record=original
    result['expanded_source_condition']=condition_id
    result['source_status']=cfg['source_status']
    return result
