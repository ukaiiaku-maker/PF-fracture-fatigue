"""Atomic accepted-state checkpoints for the CT coupled integrator.

No dynamic state class is pickled. Deterministic kernels are rebuilt from the
declared specimen/physics and checked by digest on restoration.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np

SCHEMA = 1
STATIC = {'p', 'c', 'dx', 'x', '_gnd_kernel', '_shield_kernel'}


def _encode(value):
    if isinstance(value,float) and not math.isfinite(value):
        return {'__nonfinite_float__':repr(value)}
    if isinstance(value,dict):
        return {k:_encode(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [_encode(v) for v in value]
    return value


def _decode(value):
    if isinstance(value,dict):
        if set(value)=={'__nonfinite_float__'}:
            if value['__nonfinite_float__'] not in ('inf','-inf','nan'):
                raise ValueError('invalid nonfinite checkpoint value')
            return float(value['__nonfinite_float__'])
        return {k:_decode(v) for k,v in value.items()}
    if isinstance(value,list):
        return [_decode(v) for v in value]
    return value


def digest(array):
    a = np.asarray(array)
    return hashlib.sha256(a.dtype.str.encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def capture_state(state):
    if getattr(state, 'ast_section', None) is not None:
        raise ValueError('section state is not supported by CT restart schema')
    fields = {}
    for key, value in state.__dict__.items():
        if key in STATIC:
            continue
        if isinstance(value, np.ndarray):
            fields[key] = {'kind':'array','dtype':value.dtype.str,'shape':value.shape,'value':value.tolist()}
        elif value is None or isinstance(value, (str, bool, int, float, np.integer, np.floating)):
            fields[key] = {'kind':'scalar','value':None if value is None else value.item() if hasattr(value,'item') else value}
        else:
            raise TypeError(f'unclassified mutable state field {key}: {type(value)}')
    return {'fields':fields,'field_names':sorted(state.__dict__),
            'static_digests':{k:digest(getattr(state,k)) for k in ('x','_gnd_kernel','_shield_kernel')}}


def restore_state(state, payload):
    current=set(state.__dict__)
    saved=set(payload['field_names'])
    if current-saved or saved-set(payload['fields'])-STATIC:
        raise ValueError('state schema differs from checkpoint')
    for key, expected in payload['static_digests'].items():
        if digest(getattr(state,key)) != expected:
            raise ValueError(f'deterministic kernel/grid mismatch: {key}')
    if set(payload['fields']) != saved-STATIC:
        raise ValueError('mutable state field set differs from checkpoint')
    for key, field in payload['fields'].items():
        if field['kind']=='array':
            value=np.asarray(field['value'],dtype=np.dtype(field['dtype']))
            if tuple(value.shape)!=tuple(field['shape']):
                raise ValueError(f'array shape mismatch: {key}')
            setattr(state,key,value)
        elif field['kind']=='scalar':
            setattr(state,key,field['value'])
        else:
            raise ValueError(f'unknown state encoding: {key}')


def write_checkpoint(path, payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with gzip.open(temporary,'wt') as f:
        json.dump(_encode({'schema':SCHEMA,**payload}),f,allow_nan=False)
    with gzip.open(temporary,'rt') as f:
        check=_decode(json.load(f))
    if check['schema']!=SCHEMA or check['step_next']!=payload['step_next']:
        raise ArithmeticError('checkpoint roundtrip failed')
    os.replace(temporary,path)


def read_checkpoint(path):
    with gzip.open(path,'rt') as f:
        data=_decode(json.load(f))
    if data.get('schema')!=SCHEMA:
        raise ValueError('unsupported CT checkpoint schema')
    return data


def threshold_identity(values, *, seed, algorithm, n_events):
    if algorithm!='PCG64' or len(values)!=n_events:
        raise ValueError('threshold pool identity mismatch')
    return {'seed':int(seed),'algorithm':algorithm,'size':int(n_events),
            'dtype':np.asarray(values).dtype.str,'sha256':digest(values)}
