"""Use the validated expanded-package loader without rewriting missing values.

The package stays under a versioned run input directory.  Its own loader is
part of the source receipt and keeps its six-field curve-group contract.
"""
from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path

PACKAGE_ROOT = (Path(__file__).resolve().parents[2] / 'runs' /
                'expanded_arrhenius_fit_20261110' / 'input' /
                'Fracture_Fit_Complete_20261110')


@lru_cache(maxsize=1)
def source_loader():
    path = PACKAGE_ROOT / 'scripts' / 'load_targets.py'
    spec = importlib.util.spec_from_file_location('expanded_fracture_targets_20261110', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_targets(condition_id=None, include_screened_out=False, *, kind='curves',
                 paper_id=None, root=None):
    return source_loader().read_targets(condition_id, include_screened_out,
        kind=kind, paper_id=paper_id, root=root or PACKAGE_ROOT)


def grouped_targets(rows):
    return source_loader().grouped_targets(rows)


def spacing_weights(rows):
    return source_loader().spacing_weights(rows)


def condition_config(condition_id, *, root=None):
    import json
    folder = (Path(root or PACKAGE_ROOT) / 'configs' / 'conditions')
    matches = list(folder.glob(f'*__{condition_id}.json'))
    if len(matches) != 1:
        raise ValueError(f'Expected one configuration for {condition_id}: {matches}')
    return json.loads(matches[0].read_text())
