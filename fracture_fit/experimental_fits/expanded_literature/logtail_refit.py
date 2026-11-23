"""Source-audited independent-isotherm EXP plus continuing-log-tail refits.

The old EXP rows are starts, not fixed parameters. Native spatial 1-D state,
Arrhenius event kinetics, and study-specific observation maps are unchanged.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import signal
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..literature_ct.cache_io import load, pack_rng
from ..literature_ct.model import Settings
from ..literature_ct.objective import assess
from ..literature_ct_log_tail.materials_scaled import BOUNDS, NAMES
from .aa2090_adapter import simulate_aa2090
from .a516_adapter import simulate_a516
from .ct_adapter import simulate_hea2014
from .data import PACKAGE_ROOT, read_targets
from .hea2014_search import CONDITIONS as HEA
from .w2024_adapter import simulate_w2024
from .w2024_fit import CONDITIONS as W2024, score as w_score

ROOT = Path('runs/expanded_arrhenius_logtail_20261111')
OLD = Path('runs/expanded_arrhenius_fit_20261110')
STUDIES = {
    'w2024': (W2024, 'w2024_dct_fit_v2'),
    'hea2014': (HEA, 'hea2014_search_v2'),
    'aa2090': (tuple(sorted({r['condition_id'] for r in
        read_targets(paper_id='nasa1995_la2st')})), 'aa2090_fit'),
}
ADAPTER = {'w2024': simulate_w2024, 'hea2014': simulate_hea2014,
           'aa2090': simulate_aa2090, 'a516': simulate_a516}


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def source_vector(study, name):
    old_name = STUDIES[study][1]
    return np.asarray(json.loads((OLD / old_name / 'best' /
        f'{name}.json').read_text())['selection']['x'], float)


def starts(study, name, index):
    old = source_vector(study, name)
    rng = np.random.default_rng(20261111 + index)
    rows = [np.r_[old, 0., 0.]]
    for B in (.15, .4, .8, 1.5):
        for onset in (-.5, 0., .5):
            x = np.r_[old, B, onset]
            rows.append(x)
    x=np.r_[old, .4, 0.];x[3]=40.;rows.append(x)
    # One condition-wide broad design moves every kinetic coordinate. A
    # one-parameter tail profile cannot repair a dormant source/work branch.
    ranges=((25.,140.),(3.,36.),(-.7,2.2),(15.,85.),(-1.,1.7),
            (8.,80.),(-1.,1.7),(0.,4.),(-.7,1.5))
    columns=[];n=24
    for lo,hi in ranges:
        u=(rng.permutation(n)+rng.uniform(size=n))/n
        columns.append(lo+(hi-lo)*u)
    for j in range(n):
        x=np.array([col[j] for col in columns])
        x[1]=min(x[1],.8*x[0])
        rows.append(x)
    return rows


def assessment(study, name, result):
    if not result.get('history'):
        return [3, 1., float('inf')], None
    if study == 'w2024':
        a = w_score(name, result, 0.)
        rises = [float(row['rise_error_SI']) / 5e6 for row in a['curves']
                 if np.isfinite(row['rise_error_SI'])]
        rank = list(a['rank'])
        rank[2] = float(a['condition_balanced_cost'] + np.mean(np.square(rises)))
        a['level_and_shape_cost'] = rank[2]
        return rank, a
    a = assess(result, read_targets(name))
    return a['rank'], a


def forward(study, name, x, setting, path):
    def timeout(*_):
        raise TimeoutError('continuing-tail native history watchdog')
    old = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, setting.wall_limit_s + 10.)
    try:
        result = ADAPTER[study](name, x, setting, opening_family='exp_log_tail_scaled')
    except Exception as exc:
        result = dict(status='worker_failure', error=f'{type(exc).__name__}: {exc}',
                      history=[], x=list(x), settings=asdict(setting))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.)
        signal.signal(signal.SIGALRM, old)
    pack_rng(result, path)
    with gzip.open(str(path) + '.tmp', 'wt') as stream:
        json.dump(result, stream)
    Path(str(path) + '.tmp').replace(path)
    return result


def run(study, conditions=None, maximum=100, hours=5., root=ROOT):
    names = tuple(conditions or STUDIES[study][0])
    folder = Path(root) / study
    (folder / 'cache').mkdir(parents=True, exist_ok=True)
    (folder / 'best').mkdir(exist_ok=True)
    files = [Path(__file__), Path(__file__).parent / (ADAPTER[study].__module__.split('.')[-1] + '.py'),
             Path(__file__).parent.parent / 'literature_ct' / 'model.py',
             Path(__file__).parent.parent / 'literature_ct' / 'materials.py',
             Path(__file__).parent.parent / 'literature_ct_log_tail' / 'materials.py',
             Path(__file__).parent.parent / 'literature_ct_log_tail' / 'materials_scaled.py',
             PACKAGE_ROOT / 'scripts' / 'load_targets.py',
             PACKAGE_ROOT / 'data' / 'fit_targets_SI.csv']
    files += [OLD / STUDIES[study][1] / 'best' / f'{name}.json' for name in names]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    atomic_json(folder / 'plan.json', dict(start_UTC=datetime.now(timezone.utc).isoformat(),
        source_hashes=hashes, source_digest=digest, conditions=names, names=NAMES,
        bounds=BOUNDS, opening='EXP plus B log1p[(sigma/onset)^2], strict G*>0',
        emission_40kT='seed only; all kinetics free within declared bounds',
        previous_family='EXP constant floor, reference only',
        maximum_new_submissions=maximum, wall_budget_s=hours * 3600))
    ledger = folder / 'submissions.jsonl'
    begin = time.monotonic()
    count = 0
    limits = np.asarray(BOUNDS, float)

    def log(row):
        row['UTC'] = datetime.now(timezone.utc).isoformat()
        with ledger.open('a') as stream:
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            os.fsync(stream.fileno())

    def evaluate(name, x, setting, label):
        nonlocal count
        x = np.clip(np.asarray(x, float), limits[:, 0], limits[:, 1])
        if x[1] >= x[0]:
            return None
        desc = dict(condition=name, x=x.tolist(), settings=asdict(setting),
                    source_digest=digest, opening_family='exp_log_tail_scaled')
        key = hashlib.sha256(json.dumps(desc, sort_keys=True).encode()).hexdigest()[:24]
        path = folder / 'cache' / f'{key}.json.gz'
        if not path.exists():
            if count >= maximum or time.monotonic() - begin + setting.wall_limit_s + 20 > hours * 3600:
                return None
            count += 1
            log(dict(event='submitted', key=key, label=label, **desc))
            result = forward(study, name, x.tolist(), setting, path)
            log(dict(event='returned', key=key, label=label, condition=name,
                     status=result['status'], elapsed_s=result.get('elapsed_s'),
                     error=result.get('error')))
        else:
            result = load(path, expand=False)
        rank, a = assessment(study, name, result)
        return dict(key=key, x=x.tolist(), status=result['status'], rank=rank,
                    assessment=a)

    coarse = Settings(bins=96, group=256, K_step_MPa=2. if study=='w2024' else 4.,
                      maximum_steps=20000, wall_limit_s=120.)
    fine = Settings(bins=192, group=128, K_step_MPa=1. if study=='w2024' else 2.,
                    maximum_steps=30000, wall_limit_s=300.)
    for index, name in enumerate(names):
        results = []
        for x in starts(study, name, index):
            row = evaluate(name, x, coarse, 'EXP_reference_tail_and_broad_seeds')
            if row is not None:
                results.append(row)
        if not results:
            continue
        results.sort(key=lambda row: row['rank'])
        rng = np.random.default_rng(20261211 + index)
        for j in range(16):
            parent=results[j%min(4,len(results))]
            x = np.asarray(parent['x']) + rng.normal(size=9) * np.asarray(
                [8., 3., .18, 10., .3, 10., .3, .35, .25])
            row = evaluate(name, x, coarse, 'joint_local')
            if row is not None:
                results.append(row)
                results.sort(key=lambda candidate: candidate['rank'])
        selected = results[0]
        atomic_json(folder / 'best' / f'{name}.json', dict(selection=selected,
                    candidates=results, temperature_independent=True))
        print(study, name, 'coarse', selected['rank'], flush=True)
        confirmed = evaluate(name, selected['x'], fine, 'unchanged_192')
        atomic_json(folder / 'best' / f'{name}_confirmation.json', dict(
                    selection=selected, confirmation=confirmed))
        print(study, name, 'fine', confirmed['rank'] if confirmed else None, flush=True)
    atomic_json(folder / 'FORWARD_PASS.json', dict(new_submissions=count,
        elapsed_s=time.monotonic() - begin, conditions_with_confirmations=sum(
            json.loads(p.read_text()).get('confirmation') is not None for p in
            (folder / 'best').glob('*_confirmation.json'))))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('study', choices=STUDIES)
    p.add_argument('--conditions', nargs='+')
    p.add_argument('--maximum', type=int, default=100)
    p.add_argument('--hours', type=float, default=5.)
    p.add_argument('--run', type=Path, default=ROOT)
    a = p.parse_args()
    run(a.study, a.conditions, a.maximum, a.hours, a.run)
