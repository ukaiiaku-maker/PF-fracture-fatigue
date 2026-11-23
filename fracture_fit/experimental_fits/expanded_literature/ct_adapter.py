"""Declared CT mapping for the 2014 five-component alloy.

Reuses the existing accepted CT controller, work observer and native signed
spatial state.  Only material identity, source-qualified inputs, and the FCC
effective geometry selector are adapted; production rows are untouched.
"""
from __future__ import annotations

import csv

from ..literature_ct import model as ct_model
from ..ast2018 import spatial as spatial_model
from ..literature_ct.model import Settings
from .data import PACKAGE_ROOT, condition_config
from .ct_projection import ct_cell_average_unit_stress


def hea2014_config(condition_id):
    source = condition_config(condition_id)
    if source['paper_id'] != 'gludovatz2014_crmnfeconi':
        raise ValueError('This CT adapter is source-qualified for the 2014 alloy only')
    if source['temperature_K'] is None:
        raise ValueError('A numeric test temperature is required')
    with (PACKAGE_ROOT / 'studies' / 'hea_magnesium' / 'data' /
          'hea2014_reported_properties.csv').open(newline='') as f:
        properties = {float(r['temperature_K']): r for r in csv.DictReader(f)}
    T = float(source['temperature_K'])
    p = properties[T]
    g = source['geometry']
    a0_range = g['a0_m_reported_range']
    a0 = (float(a0_range[0]) + float(a0_range[1])) / 2
    extension = float(source['default_selected_extension_max_m'])
    return dict(paper_id=source['paper_id'], condition_id=condition_id,
        material_id=source['material_ids'][0], temperature_K=T,
        geometry=dict(W_m=float(g['W_m']), B_m=float(g['B_m']),
                      B_N_m=float(g['BN_m_approx']), a0_nominal_m=a0,
                      a0_profile_m=list(map(float, a0_range))),
        elastic=dict(E_Pa=float(p['E_GPa'])*1e9, nu=float(p['nu'])),
        loading=dict(reported_speed_m_per_s=float(source['loading']['reported_speed_m_per_s'])),
        required_extension_m=extension,
        source_status=dict(a0='midpoint of reported range; not a specimen measurement',
                           BN='approximate net thickness',
                           clock='reported displacement rate; monotonic envelope is conditional',
                           FCC_geometry='effective isotropic two-channel approximation'))


def simulate_hea2014(condition_id, vector, settings=None, specimen_changes=None,
                     *, work_quadrature='point',opening_family='exp_constant_floor'):
    cfg = hea2014_config(condition_id)
    if work_quadrature not in ('point','cell_average'):
        raise ValueError('Unknown CT work quadrature')
    original = ct_model.physics_record
    old_projection = spatial_model.unit_force_resolved_stress

    def fcc_record(base, specimen, material_id, bins, **geometry_lengths):
        if material_id != cfg['material_id']:
            raise ValueError('Material identity mismatch')
        # The existing source operator has one FCC effective geometry branch.
        # Select that branch without relabeling the five-component alloy.
        return original(base, specimen, 'CrCoNi_effective_FCC_geometry', bins,
                        **geometry_lengths)

    ct_model.physics_record = fcc_record
    if work_quadrature == 'cell_average':
        spatial_model.unit_force_resolved_stress = ct_cell_average_unit_stress
    try:
        result = ct_model.simulate(cfg, vector, settings or Settings(), specimen_changes,
                                   opening_family=opening_family)
    finally:
        ct_model.physics_record = original
        spatial_model.unit_force_resolved_stress = old_projection
    result['expanded_source_condition'] = condition_id
    result['source_status'] = cfg['source_status']
    result['work_quadrature'] = work_quadrature
    return result
