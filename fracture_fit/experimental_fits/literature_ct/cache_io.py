"""Lossless sharing of identical CRN threshold prefixes across trajectory caches."""
import argparse,functools,gzip,hashlib,json,os,uuid
from pathlib import Path
import numpy as np


@functools.lru_cache(maxsize=8)
def pool_values(path):
    with np.load(path,allow_pickle=False) as f:values=f['unit_exponential_thresholds']
    return values


def expand_rng(r,path):
    rng=r.get('rng',{});reference=rng.get('unit_exponential_thresholds_ref')
    if reference and 'unit_exponential_thresholds' not in rng:
        pool=pool_values(str(Path(path).parent/reference['relative_path']))
        if hashlib.sha256(pool.astype('<f8',copy=False).tobytes()).hexdigest()!=reference['array_sha256']:
            raise ArithmeticError('shared threshold pool checksum mismatch')
        rng['unit_exponential_thresholds']=pool[:reference['prefix_count']].tolist()
    return r


def pack_rng(r,path):
    rng=r.get('rng',{});prefix=rng.get('unit_exponential_thresholds')
    if prefix is None or len(prefix)<1024:return r
    # The model uses default_rng/PCG64. Prove equality before removing a byte;
    # unrecognized provenance stays inline rather than being approximated.
    if rng.get('bit_generator')!='PCG64':return r
    size=max(131072,1<<(len(prefix)-1).bit_length());seed=rng['seed']
    directory=Path(path).parent/'rng_threshold_pools';directory.mkdir(exist_ok=True)
    pool=directory/f'PCG64_seed{seed}_N{size}.npz'
    if not pool.exists():
        values=np.random.default_rng(seed).exponential(size=size)
        temporary=pool.with_name(pool.name+'.'+uuid.uuid4().hex+'.tmp')
        with temporary.open('wb') as f:np.savez_compressed(f,unit_exponential_thresholds=values)
        temporary.replace(pool)
    values=pool_values(str(pool))
    if not np.array_equal(np.asarray(prefix),values[:len(prefix)]):
        raise ArithmeticError('shared RNG pool differs from executed threshold sequence')
    rng['unit_exponential_thresholds_ref']=dict(relative_path=str(pool.relative_to(Path(path).parent)),
        prefix_count=len(prefix),array_sha256=hashlib.sha256(values.astype('<f8',copy=False).tobytes()).hexdigest())
    del rng['unit_exponential_thresholds']
    r['cache_storage_schema']=2
    return r


def load(path,expand=True):
    with gzip.open(path,'rt') as f:r=json.load(f)
    return expand_rng(r,path) if expand else r


def compact(root):
    root=Path(root);before=after=count=0
    for path in sorted((root/'cache').glob('*.json.gz')):
        r=load(path,expand=False)
        if 'unit_exponential_thresholds' not in r.get('rng',{}) or len(r['rng']['unit_exponential_thresholds'])<1024:continue
        original=r['rng']['unit_exponential_thresholds']
        before+=path.stat().st_size;pack_rng(r,path)
        if 'unit_exponential_thresholds_ref' not in r.get('rng',{}):continue
        temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
        with gzip.open(temporary,'wt') as f:json.dump(r,f)
        # Scientific payload round-trip is checked before the atomic replace.
        with gzip.open(temporary,'rt') as f:check=json.load(f)
        expand_rng(check,path)
        if check['rng']['unit_exponential_thresholds']!=original:raise ArithmeticError('cache compression round-trip failed')
        temporary.replace(path);after+=path.stat().st_size;count+=1
    return dict(compacted_files=count,before_bytes=before,after_bytes=after,
                bytes_saved=before-after,physics_changed=False,forward_calls=0,
                method='identical PCG64 prefixes shared in checksum-verified NPZ pools; histories unchanged')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args()
    r=compact(args.run)
    with (args.run/'cache_storage_ledger.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    print(json.dumps(r,indent=2))


if __name__=='__main__':main()
