"""Durable, independent-isotherm CrMnFeCoNi 2014 CT search.

The existing spatial CT controller is run with grouped physical renewal
thresholds for search. Selected vectors are replayed unchanged on finer grids.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import signal
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..literature_ct.model import Settings
from ..literature_ct.materials import BOUNDS, NAMES
from ..literature_ct.objective import assess
from ..literature_ct.cache_io import load, pack_rng
from .ct_adapter import hea2014_config, simulate_hea2014
from .data import PACKAGE_ROOT, read_targets

CONDITIONS = ('CrMnFeCoNi_293K', 'CrMnFeCoNi_200K', 'CrMnFeCoNi_77K')
ROOT = Path('runs/expanded_arrhenius_fit_20261110/hea2014_search_v2')
REFERENCE = Path('runs/literature_ct_v1_20261109/best')


def unique_valid_vectors(vectors):
    """One worker per numerical vector and cache path in a submission batch."""
    bounds = np.asarray(BOUNDS)
    seen = set()
    for vector in vectors:
        x = np.asarray(vector,float)
        if x.shape != (7,) or np.any(~np.isfinite(x)) or np.any(x<bounds[:,0]) or np.any(x>bounds[:,1]) or x[1]>=.95*x[0]:
            continue
        key = tuple(x.tolist())
        if key in seen: continue
        seen.add(key)
        yield x


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)


def worker(job):
    name, vector, setting, path = job
    def timeout(*_): raise TimeoutError('CT trajectory watchdog')
    prior = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, setting['wall_limit_s']+3)
    begin = time.monotonic()
    try:
        result = simulate_hea2014(name, vector, Settings(**setting))
    except Exception as exc:
        result = dict(status='worker_failure', error=f'{type(exc).__name__}: {exc}',
                      history=[], x=vector, settings=setting,
                      elapsed_s=time.monotonic()-begin)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prior)
    pack_rng(result, path)
    with gzip.open(path+'.tmp', 'wt') as f: json.dump(result, f)
    Path(path+'.tmp').replace(path)
    return result['status']


class Search:
    def __init__(self, root=ROOT, *, hours=3, maximum=150, workers=3):
        self.root = Path(root)
        self.cache = self.root/'cache'
        self.best = self.root/'best'
        self.cache.mkdir(parents=True, exist_ok=True)
        self.best.mkdir(exist_ok=True)
        self.ledger = self.root/'submissions.jsonl'
        self.start = time.monotonic()
        self.budget = hours*3600
        self.maximum = maximum
        self.count = 0
        self.workers = workers
        self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'))
        paths = [Path(__file__),Path(__file__).with_name('ct_adapter.py'),
                 Path(__file__).with_name('data.py'),
                 Path(__file__).parent.parent/'literature_ct'/'model.py',
                 Path(__file__).parent.parent/'literature_ct'/'materials.py',
                 Path(__file__).parent.parent/'literature_ct'/'objective.py',
                 Path(__file__).parent.parent/'ast2018'/'spatial.py',
                 PACKAGE_ROOT/'scripts'/'load_targets.py',
                 Path('Fracture_Fit_Complete_20261110.zip')]
        hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        self.digest = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
        self.plan = dict(started_UTC=datetime.now(timezone.utc).isoformat(),
                         package_root=str(PACKAGE_ROOT), source_hashes=hashes,
                         source_digest=self.digest, maximum_new_submissions=maximum,
                         elapsed_forward_wall_budget_s=self.budget, workers=workers,
                         search_settings=asdict(Settings(bins=128,group=256,K_step_MPa=4.,
                             maximum_steps=20000,wall_limit_s=90.)),
                         parameter_names=NAMES,bounds=BOUNDS,
                         material='CrMnFeCoNi 2014; three independent temperatures',
                         model='native signed spatial state, CT work and total-J observer',
                         numerical_warning='short-segment plastic work varies with grid; selected vectors require 256-bin replay')
        if not (self.root/'plan.json').exists(): atomic_json(self.root/'plan.json',self.plan)

    def log(self, event):
        event['UTC'] = datetime.now(timezone.utc).isoformat()
        with self.ledger.open('a') as f:
            f.write(json.dumps(event)+'\n'); f.flush(); os.fsync(f.fileno())

    def remaining(self): return self.budget-(time.monotonic()-self.start)

    def evaluate(self, name, vectors, label, setting):
        cfg = hea2014_config(name)
        targets = read_targets(name)
        queue = []
        outcomes = []
        for x in unique_valid_vectors(vectors):
            descriptor = dict(condition=name,x=x.tolist(),settings=asdict(setting),
                              source_digest=self.digest,work_quadrature='point')
            key = hashlib.sha256(json.dumps(descriptor,sort_keys=True).encode()).hexdigest()[:24]
            path = self.cache/f'{key}.json.gz'
            if path.exists():
                result = load(path,expand=False)
                score = assess(result,targets) if result.get('history') else None
                outcomes.append(dict(key=key,x=x.tolist(),status=result['status'],assessment=score))
                continue
            if self.count>=self.maximum or self.remaining()<setting.wall_limit_s+30: break
            self.count += 1
            self.log(dict(event='submitted',key=key,label=label,**descriptor))
            queue.append((key,path,x.tolist()))
        # Bounded outstanding work: every submitted job is awaited and recorded.
        for offset in range(0,len(queue),self.workers):
            futures = {self.pool.submit(worker,(name,x,asdict(setting),str(path))):(key,path,x)
                       for key,path,x in queue[offset:offset+self.workers]}
            for future in as_completed(futures):
                key,path,x = futures[future]
                try:
                    future.result()
                    result = load(path,expand=False)
                    score = assess(result,targets) if result.get('history') else None
                    outcome = dict(key=key,x=x,status=result['status'],assessment=score)
                    outcomes.append(outcome)
                    self.log(dict(event='returned',key=key,label=label,condition=name,
                                  status=result['status'],elapsed_s=result['elapsed_s'],
                                  assessment=score,error=result.get('error')))
                except Exception as exc:
                    self.log(dict(event='worker_exception',key=key,label=label,
                                  condition=name,error=repr(exc)))
        return sorted(outcomes,key=lambda r:r['assessment']['rank'] if r['assessment'] else [3,1,1e99])

    def seed(self,name):
        old = {'CrMnFeCoNi_293K':'CrCoNi_293K',
               'CrMnFeCoNi_200K':'CrCoNi_198K',
               'CrMnFeCoNi_77K':'CrCoNi_77K'}[name]
        x = np.array(json.loads((REFERENCE/f'{old}.json').read_text())['selection']['x'])
        room = np.array(json.loads((REFERENCE/'CrCoNi_293K.json').read_text())['selection']['x'])
        seeds = [x,room]
        for floor in (-3.,-2.,-1.,1.,2.):
            z=x.copy();z[1]+=floor;seeds.append(z)
        for scale in (-.35,-.2,.2,.35):
            z=x.copy();z[2]+=scale;seeds.append(z)
        return seeds

    def fit(self,name,index):
        coarse = Settings(bins=128,group=256,K_step_MPa=4.,maximum_steps=20000,wall_limit_s=90.)
        rng = np.random.default_rng(20261110+index)
        found = self.evaluate(name,self.seed(name),'inherited_and_opening_profile',coarse)
        if not found: raise RuntimeError('No returned condition candidates')
        for stage in range(3):
            if self.remaining()<900 or self.count>=self.maximum: break
            ranked = [r for r in found if r['assessment']][:5]
            proposals=[]
            for j in range(10):
                z=np.array(ranked[j%len(ranked)]['x'])
                scales=np.array([5.,.65,.13,6.,.18,5.,.18])*(.65**stage)
                if stage==0:scales[3:]=0
                z=np.clip(z+rng.normal(size=7)*scales,np.asarray(BOUNDS)[:,0],np.asarray(BOUNDS)[:,1])
                proposals.append(z)
            found += self.evaluate(name,proposals,f'joint_stage_{stage}',coarse)
            found.sort(key=lambda r:r['assessment']['rank'] if r['assessment'] else [3,1,1e99])
            atomic_json(self.best/f'{name}.json',dict(config=hea2014_config(name),
                selection=found[0],candidates=found,independent_temperature=True))
            print(name,stage,found[0]['status'],found[0]['assessment']['rank'],flush=True)
        atomic_json(self.best/f'{name}.json',dict(config=hea2014_config(name),
            selection=found[0],candidates=found,independent_temperature=True))

    def confirm(self):
        fine = Settings(bins=256,group=128,K_step_MPa=2.,maximum_steps=20000,wall_limit_s=180.)
        summary={}
        for name in CONDITIONS:
            b=json.loads((self.best/f'{name}.json').read_text())
            selected=b['selection']
            rows=self.evaluate(name,[selected['x']],'unchanged_native_256',fine)
            summary[name]=rows[0] if rows else None
            atomic_json(self.root/'confirmations.json',summary)

    def run(self):
        try:
            for i,name in enumerate(CONDITIONS):self.fit(name,i)
            if len(list(self.best.glob('*.json')))==len(CONDITIONS):self.confirm()
            atomic_json(self.root/'FORWARD_COMPLETE.json',dict(elapsed_s=time.monotonic()-self.start,
                submissions=self.count,maximum=self.maximum,
                conditions_fitted=len(list(self.best.glob('*.json')))))
        finally:self.pool.shutdown(wait=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,default=ROOT)
    parser.add_argument('--hours',type=float,default=3.)
    parser.add_argument('--maximum',type=int,default=150)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    Search(args.run,hours=args.hours,maximum=args.maximum,workers=args.workers).run()
