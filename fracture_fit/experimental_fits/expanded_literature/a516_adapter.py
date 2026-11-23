"""Conditional A516 CT input mapping; source unknowns stay explicit.

This reuses the accepted CT force equilibrium and incremental J operator.
The source reports stroke control, but not its absolute speed or E/nu.  These
are named analyst scenarios, never silently promoted to measurements.
"""
from __future__ import annotations

from dataclasses import replace

from ..literature_ct import model as ct_model
from ..literature_ct.model import Settings
from .data import condition_config

RATE_SCENARIOS_M_S = (1e-7, 1e-6, 1e-5)
E_SCENARIOS_PA = (180e9, 200e9, 220e9)
NU_SCENARIOS = (.27, .30, .33)


def a516_config(condition_id, *, rate_m_s=1e-6, E_Pa=200e9, nu=.30):
    source = condition_config(condition_id)
    if source['paper_id'] != 'seok2000_a516':
        raise ValueError('Expected A516 2000 condition')
    if rate_m_s not in RATE_SCENARIOS_M_S or E_Pa not in E_SCENARIOS_PA or nu not in NU_SCENARIOS:
        raise ValueError('A516 loading or elasticity must be a declared scenario')
    if source['temperature_K'] is None or not source['default_curve_records']:
        raise ValueError('This adapter requires a plotted J-R curve and numeric T')
    g = source['geometry']; W=float(g['W_m']); B=float(g['B_m'])
    a0=float(g['a0_nominal_m_scenario'])
    sensor=('HT_extensometer' if 'HT_extensometer' in condition_id else 'COD_gage')
    return dict(paper_id=source['paper_id'],condition_id=condition_id,
        material_id=source['material_ids'][0],temperature_K=float(source['temperature_K']),
        geometry=dict(W_m=W,B_m=B,B_N_m=B,a0_nominal_m=a0,
                      a0_profile_m=[.55*W,.60*W,.65*W],
                      blank_length_m=63e-3,
                      pin_hole_radius_m=(4.8e-3 if sensor=='HT_extensometer'
                                         else 6.4e-3),
                      pin_hole_representation='source geometry recorded; standard CT K and borrowed load-line compliance do not resolve the hole-size difference'),
        elastic=dict(E_Pa=E_Pa,nu=nu),
        loading=dict(reported_speed_m_per_s=rate_m_s),
        required_extension_m=float(source['default_selected_extension_max_m']),
        source_status=dict(rate='unreported; analyst stroke-speed scenario',
                           E_nu='unreported; analyst elastic scenario',
                           a0='reported approximately 0.6 W; per-specimen unknown',
                           B_N='no side groove reported; central B_N=B scenario',
                           sensor=sensor,
                           unload='10 percent force reduction reported; timestamps absent',
                           source_state='effective BCC geometry; grain/source length unmeasured'))


def simulate_a516(condition_id,vector,settings=None,*,rate_m_s=1e-6,
                  E_Pa=200e9,nu=.30,specimen_changes=None,
                  opening_family='exp_constant_floor',checkpoint_dir=None,
                  checkpoint_targets_m=(),resume_checkpoint=None,
                  stop_after_checkpoint=False,parameter_probe=None):
    cfg=a516_config(condition_id,rate_m_s=rate_m_s,E_Pa=E_Pa,nu=nu)
    original=ct_model.physics_record

    def effective_steel_record(base,specimen,material_id,bins,**geometry_lengths):
        if material_id!=cfg['material_id']:raise ValueError('Material identity mismatch')
        p=original(base,specimen,'Mo_BCC_effective_geometry',bins,**geometry_lengths)
        # b and source-width choices are explicit numerical/material scenarios,
        # not recovered A516 microstructure. Preserve all native rate laws.
        p=replace(p,b_m=.248e-9,active_strip_width_m=100e-6,
                  reference_front_width_m=100e-6,maximum_front_width_m=100e-6,
                  reference_source_area_m2=1e-9*100e-6)
        p.validate()
        return p

    ct_model.physics_record=effective_steel_record
    try: result=ct_model.simulate(cfg,vector,settings or Settings(),specimen_changes,
                                  opening_family=opening_family,
                                  checkpoint_dir=checkpoint_dir,
                                  checkpoint_targets_m=checkpoint_targets_m,
                                  resume_checkpoint=resume_checkpoint,
                                  stop_after_checkpoint=stop_after_checkpoint,
                                  parameter_probe=parameter_probe)
    finally:ct_model.physics_record=original
    result['expanded_source_condition']=condition_id
    result['source_status']=cfg['source_status']
    result['conditional_scenario']=dict(rate_m_s=rate_m_s,E_Pa=E_Pa,nu=nu,
        b_m=.248e-9,effective_source_width_m=100e-6)
    return result
