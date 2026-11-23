"""Independent W and CuAl25 refits with the qualified projected bulk state."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..literature_ct.model import Settings
from ..literature_ct.objective import curve
from ..literature_ct_log_tail.materials_scaled import BOUNDS, NAMES
from .copper_seb_adapter import simulate_copper_main
from .cross_system_microstructure_screen import assess as assess_copper
from .cross_system_stateful_refit import assess as assess_w, grouped_observations
from .data import read_targets
from .other_poor_native_check import _targets
from .w2024_adapter import simulate_w2024, w2024_observed_curve

ROOT = Path("runs/expanded_arrhenius_logtail_20261111/projected_bulk_refit_20261120")
W_CONDITION = "W2024_fig13_recrystallized_RT"
CU_CONDITION = "tahtinen1998_CuAl25_IG0_D_unirradiated_LT_20C"
SEEDS = {
    "W": np.array([84.75748472374681, 13.788888170182423, .5238914592871096,
                   45.933058245063734, 1.2513398345336724, 18.248491359702655,
                   .7846149493565151, 0., -.5]),
    "CuAl25": np.array([114.55909007490507, 23.955686632965367,
                        1.3575216216925963, 50.76827782551498,
                        1.7180140513236402, 36.71246311225765,
                        .5838736903631985, 1.330094570811295,
                        .9046685704508513]),
}


def settings(case, fine=False):
    common = dict(group=128 if fine else 256, maximum_steps=120000 if fine else 60000,
                  wall_limit_s=1800. if fine else 900., seed=20261109,
                  initial_density_m2=1e12, initial_slip_radius_m=100e-9,
                  bulk_plasticity_mode="projected_bulk_same_pt_km",
                  bulk_bins=256 if fine else 128)
    if case == "W":
        return Settings(bins=128 if fine else 64, K_step_MPa=1. if fine else 2., **common)
    return Settings(bins=128 if fine else 64, K_step_MPa=2. if fine else 4., **common)


def simulate_case(case, x, setting, checkpoint_dir=None, resume_checkpoint=None):
    if case == "W":
        return simulate_w2024(W_CONDITION, x, setting,
                              opening_family="exp_log_tail_scaled",
                              checkpoint_dir=checkpoint_dir,
                              resume_checkpoint=resume_checkpoint)
    if checkpoint_dir is not None or resume_checkpoint is not None:
        raise ValueError("live checkpoints are wired only for the W adapter")
    return simulate_copper_main(CU_CONDITION, x, setting,
                                opening_family="exp_log_tail_scaled")


def _worker(case, x, settings_dict, path, checkpoint_dir=None, resume_checkpoint=None):
    try:
        result = simulate_case(case, x, Settings(**settings_dict),
                               checkpoint_dir, resume_checkpoint)
    except Exception as exc:
        result = dict(status="worker_failure", error=f"{type(exc).__name__}: {exc}",
                      history=[], x=list(map(float, x)), settings=settings_dict)
    with gzip.open(path, "wt") as stream:
        json.dump(result, stream, allow_nan=True)


def isolated(case, x, setting, path, checkpoint_dir=None, resume_checkpoint=None):
    path = Path(path); temporary = path.with_name(path.name + ".worker.gz")
    if temporary.exists(): temporary.unlink()
    context = mp.get_context("spawn")
    process = context.Process(target=_worker,
        args=(case, list(map(float, x)), asdict(setting), str(temporary),
              None if checkpoint_dir is None else str(checkpoint_dir),
              None if resume_checkpoint is None else str(resume_checkpoint)))
    process.start(); process.join(setting.wall_limit_s + 90.)
    if process.is_alive():
        process.terminate(); process.join(10.)
        if process.is_alive(): process.kill(); process.join(10.)
        return dict(status="numerical_wall_limit", error="hard worker watchdog",
                    history=[], x=list(map(float, x)), settings=asdict(setting))
    if not temporary.exists():
        return dict(status="worker_failure", error=f"worker exit {process.exitcode}",
                    history=[], x=list(map(float, x)), settings=asdict(setting))
    os.replace(temporary, path)
    with gzip.open(path, "rt") as stream: return json.load(stream)


def assessment(case, result):
    if not result.get("history"):
        return dict(full_support=False, support_fraction=0., cost=None,
                    status=result.get("status"), error=result.get("error"))
    if case == "W":
        observations = grouped_observations(W_CONDITION)
        value = assess_w(result, observations, "K_R_reported")
        if not value.get("full_support") and "expanded_config" in result:
            # Graded score for an unfinished run: the same cost on its
            # prospective curve (prospect.py, final mode). A run stopped by
            # the screen keeps its live verdict for audit.
            from .prospect import prospect
            graded = prospect(result["history"], result["expanded_config"],
                              observations, final=True)
            value["prospect"] = graded
            value["prospect_cost"] = graded["cost"]
            if result.get("prospect") is not None:
                value["screen_verdict"] = result["prospect"]
        return value
    return assess_copper(result, "CuAl25_20C")


def rank(value):
    if value.get("full_support") and value.get("cost") is not None:
        return (0, float(value["cost"]))
    support = 1. - float(value.get("support_fraction", value.get("support", 0.)))
    graded = value.get("prospect_cost")
    if graded is not None and np.isfinite(graded):
        # Unfinished runs ordered by prospective cost, not tied at support 0.
        return (1, float(graded), support)
    return (2, support)


def valid(x):
    x = np.asarray(x, float); bounds = np.asarray(BOUNDS, float)
    return (x.shape == (9,) and np.all(np.isfinite(x)) and
            np.all(x >= bounds[:, 0]) and np.all(x <= bounds[:, 1]) and x[1] < x[0])


def mechanism_candidates(seed):
    rows = [("seed", seed.copy())]
    for label, emission, glide, scale in (
        ("soft", 40., 25., .7), ("moderate", 40., 35., 1.1),
        ("blocked_1", 50., 50., 1.5), ("blocked_2", 55., 65., 1.9),
        ("blocked_3", 60., 80., 2.3), ("blocked_4", 70., 95., 2.5),
        ("low_emit_blocked", 40., 75., 2.5)):
        x = seed.copy(); x[3] = emission; x[5] = glide; x[6] = scale
        rows.append((label, x))
    return rows


def opening_candidates(best):
    rows=[]
    for delta in (-8., -4., 4., 8.):
        x=best.copy();x[0]+=delta;x[1]+=delta
        rows.append((f"opening_level_{delta:+g}",x))
    for delta in (-.25,.25):
        x=best.copy();x[2]+=delta;rows.append((f"opening_scale_{delta:+g}",x))
    for delta in (-.5,.5):
        x=best.copy();x[7]+=delta;rows.append((f"tail_slope_{delta:+g}",x))
    for delta in (-.35,.35):
        x=best.copy();x[8]+=delta;rows.append((f"tail_onset_{delta:+g}",x))
    return [(label,x) for label,x in rows if valid(x)]


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    os.replace(temporary,path)


def run_batch(case, candidates, setting, stage, workers, source_digest):
    folder=ROOT/case;cache=folder/"cache";cache.mkdir(parents=True,exist_ok=True)
    records=[];pending={}
    for label,x in candidates:
        if not valid(x):continue
        descriptor=dict(case=case,label=label,stage=stage,x=list(map(float,x)),
                        settings=asdict(setting),source_digest=source_digest,
                        opening_family="exp_log_tail_scaled")
        key=hashlib.sha256(json.dumps(descriptor,sort_keys=True).encode()).hexdigest()[:24]
        path=cache/f"{key}.json.gz"
        if path.exists():
            with gzip.open(path,"rt") as stream:result=json.load(stream)
            records.append(dict(key=key,path=str(path),cached=True,**descriptor,
                                status=result.get("status"),elapsed_s=result.get("elapsed_s"),
                                assessment=assessment(case,result)))
        else:pending[key]=(descriptor,path)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(isolated,case,d["x"],setting,path):(key,d,path)
                 for key,(d,path) in pending.items()}
        for future in as_completed(futures):
            key,d,path=futures[future];result=future.result()
            row=dict(key=key,path=str(path),cached=False,**d,status=result.get("status"),
                     elapsed_s=result.get("elapsed_s"),assessment=assessment(case,result))
            records.append(row)
            with (folder/"ledger.jsonl").open("a") as stream:
                stream.write(json.dumps(row,allow_nan=True)+"\n")
            print(case,stage,d["label"],rank(row["assessment"]),flush=True)
    records.sort(key=lambda row:rank(row["assessment"]))
    return records


def observed(case):
    if case=="W":
        rows=read_targets(W_CONDITION)
    else:rows=_targets("CuAl25_20C")
    return rows


def prediction(case,result):
    if case=="W":
        values=w2024_observed_curve(result);return values[:,0],values[:,1]
    return curve(result,"J_total_N_m")


def make_report(case, selected, confirmation, all_records):
    folder=ROOT/case
    with gzip.open(confirmation["path"],"rt") as stream:result=json.load(stream)
    rows=observed(case);xp,yp=prediction(case,result)
    scale=1e6 if case=="W" else 1e3
    ylabel="K (MPa sqrt(m))" if case=="W" else "J (kJ m$^{-2}$)"
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for curve_id in sorted({row["curve_id"] for row in rows}):
        subset=sorted((row for row in rows if row["curve_id"]==curve_id),
                      key=lambda row:row["crack_extension_m"])
        xo=np.asarray([row["crack_extension_m"] for row in subset])
        yo=np.asarray([row["value_SI"] for row in subset])
        pred=np.interp(xo,xp,yp)
        axes[0].plot(xo*1e3,yo/scale,"o",label=f"experiment {curve_id[-1]}")
        axes[1].plot(xo*1e3,(pred-yo)/scale,"o-")
    axes[0].plot(xp*1e3,yp/scale,"k-",label="projected-bulk fit")
    axes[0].set(xlabel="crack extension (mm)",ylabel=ylabel)
    axes[1].axhline(0,color="k",lw=.8)
    axes[1].set(xlabel="crack extension (mm)",ylabel=f"residual ({ylabel})")
    for axis in axes:axis.grid(alpha=.2);axis.legend(frameon=False)
    fig.tight_layout();fig.savefig(folder/"fit_and_residuals.png",dpi=200);plt.close(fig)

    history=result["history"]
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    a=np.asarray([h["extension_m"] for h in history])*1e3
    axes[0].plot(a,[h["J_pl_N_m"]/max(h["J_total_N_m"],1e-30) for h in history])
    axes[0].set(xlabel="crack extension (mm)",ylabel="plastic J / total J")
    axes[1].semilogy(a,np.maximum([h.get("bulk_retained_mean_m2",0.) for h in history],1.))
    axes[1].semilogy(a,np.maximum([h.get("bulk_mobile_mean_m2",0.) for h in history],1.),label="mobile")
    axes[1].set(xlabel="crack extension (mm)",ylabel="projected bulk density (m$^{-2}$)")
    axes[1].legend(frameon=False);fig.tight_layout()
    fig.savefig(folder/"mechanism_history.png",dpi=200);plt.close(fig)
    atomic_json(folder/"summary.json",dict(case=case,names=NAMES,bounds=BOUNDS,
        selected=selected,confirmation=confirmation,candidates=all_records,
        decision=("independent projected-bulk fit; no cross-temperature constraint; "
                  "conditional on scalar K-field and specimen mapping")))


def fit_case(case, workers, source_digest):
    coarse=settings(case,False);fine=settings(case,True);seed=SEEDS[case]
    first=run_batch(case,mechanism_candidates(seed),coarse,"mechanism",workers,source_digest)
    best=np.asarray(first[0]["x"],float)
    second=run_batch(case,opening_candidates(best),coarse,"opening",workers,source_digest)
    combined=sorted(first+second,key=lambda row:rank(row["assessment"]))
    selected=combined[0]
    confirmed=run_batch(case,[("selected_256",np.asarray(selected["x"]))],fine,
                        "confirmation",1,source_digest)[0]
    make_report(case,selected,confirmed,combined)
    return dict(case=case,selected=selected,confirmation=confirmed)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--cases",nargs="+",default=["W","CuAl25"])
    parser.add_argument("--workers",type=int,default=2);args=parser.parse_args()
    sources=[Path(__file__),Path(__file__).parents[1]/"literature_ct"/"model.py",
             Path(__file__).parents[1]/"literature_ct"/"projected_bulk.py",
             Path(__file__).with_name("copper_seb_adapter.py"),
             Path(__file__).with_name("w2024_adapter.py")]
    hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    digest=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    ROOT.mkdir(parents=True,exist_ok=True)
    atomic_json(ROOT/"plan.json",dict(cases=args.cases,independent_fits=True,
        projected_bulk_search_bins=128,confirmation_bins=256,
        opening_emission_glide_varied_together=True,source_hashes=hashes,
        source_digest=digest,parameter_names=NAMES,bounds=BOUNDS))
    outcomes=[]
    for case in args.cases:outcomes.append(fit_case(case,args.workers,digest))
    atomic_json(ROOT/"campaign_summary.json",outcomes)


if __name__=="__main__":main()
