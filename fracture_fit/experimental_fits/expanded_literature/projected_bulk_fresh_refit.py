"""Fresh independent W and CuAl25 projected-bulk refits.

No archived fitted vector enters candidate generation or ranking.  Each case
starts with a deterministic Latin-hypercube design over all nine declared
coordinates, then uses two successively narrower stateful searches and an
unchanged-parameter fine confirmation.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace, asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import qmc

from ..literature_ct.model import Settings
from ..literature_ct_log_tail.materials_scaled import BOUNDS, NAMES
from . import projected_bulk_refit as core


ROOT = Path("runs/expanded_arrhenius_logtail_20261111/"
            "projected_bulk_fresh_refit_20261120")
BOUNDS_ARRAY = np.asarray(BOUNDS, float)
SEARCH_SEEDS = {"W": 2026112001, "CuAl25": 2026112002}


# Runs-finish package (2026-11-21). Numerical: tip feedback error control,
# bracketed force fallback, force-coupled substeps (avalanche = load drop).
# Physics, authorized: shear-wave bound on glide. Validity stop: plastic
# load-line opening reaching the remaining ligament.
ROBUST = dict(feedback_error_rtol=1e-3, force_bracket_fallback=True,
              force_coupled_substeps=True, glide_speed_bound="shear_wave",
              ligament_opening_limit=True,
              # Checked retrospectively on the 56 completed W runs of the
              # 20261120 search (~300 prefixes each): for every run with
              # final cost <= 1.2 the prospect never exceeded the final
              # cost, so none finishing below 1.0 would have been stopped.
              prospect_reject_cost=1.0)

ROBUST_WALL_FACTOR = 5.

# A censored run (wall or step budget) whose live prospect still passes the
# screen is resumed from its live checkpoint with a fresh budget, at most
# this many times. Numerical censor only: the checkpoint carries the full
# Markov state, threshold pool and RNG state, so the continued trajectory is
# the uninterrupted one.
CONTINUATION_SEGMENTS = 3
CENSORED = ("numerical_wall_limit", "numerical_step_limit")


def settings(case: str, stage: str, robust: bool = False) -> Settings:
    """Numerical hierarchy; physics and observation operators are unchanged.

    ``robust=False`` reproduces the archived campaign settings exactly.
    """
    base = _settings(case, stage)
    if not robust:
        return base
    # Error-controlled tip integration made the best archived W vector 5.5x
    # slower (554 s vs ~100 s, same cost 0.060). The screen now ends
    # hopeless runs early, so the wall binds only on promising runs.
    return replace(base, **ROBUST, wall_limit_s=ROBUST_WALL_FACTOR * base.wall_limit_s)


def _settings(case: str, stage: str) -> Settings:
    if stage == "broad":
        common = dict(bins=32, group=512, maximum_steps=60000,
                      wall_limit_s=480. if case == "CuAl25" else 240.,
                      initial_density_m2=1e12, initial_slip_radius_m=100e-9,
                      bulk_plasticity_mode="projected_bulk_same_pt_km",
                      bulk_bins=64, seed=20261109)
        return Settings(K_step_MPa=8. if case == "CuAl25" else 4., **common)
    if stage == "refined":
        common = dict(bins=64, group=256, maximum_steps=90000,
                      wall_limit_s=1200. if case == "CuAl25" else 600.,
                      initial_density_m2=1e12, initial_slip_radius_m=100e-9,
                      bulk_plasticity_mode="projected_bulk_same_pt_km",
                      bulk_bins=128, seed=20261109)
        return Settings(K_step_MPa=4. if case == "CuAl25" else 2., **common)
    if stage == "confirmation":
        common = dict(bins=128, group=128, maximum_steps=120000,
                      wall_limit_s=1800., initial_density_m2=1e12,
                      initial_slip_radius_m=100e-9,
                      bulk_plasticity_mode="projected_bulk_same_pt_km",
                      bulk_bins=256, seed=20261109)
        return Settings(K_step_MPa=2. if case == "CuAl25" else 1., **common)
    raise ValueError(stage)


def fresh_lhs(case: str, count: int = 64):
    """Return a prior-vector-free, full-bound, reproducible broad design."""
    sampler = qmc.LatinHypercube(d=len(NAMES), seed=SEARCH_SEEDS[case])
    rows = []
    # Oversampling followed only by the constitutive G_floor < G0 constraint.
    for u in sampler.random(count * 3):
        x = BOUNDS_ARRAY[:, 0] + u * (BOUNDS_ARRAY[:, 1] - BOUNDS_ARRAY[:, 0])
        if x[1] < x[0]:
            rows.append((f"lhs_{len(rows):03d}", x))
        if len(rows) == count:
            break
    if len(rows) != count:
        raise RuntimeError("insufficient valid Latin-hypercube candidates")
    return rows


def refinement(pool, case: str, count: int, wave: int):
    """Generate a deterministic basin search only from this fresh campaign."""
    keep = min(8 if wave == 1 else 4, len(pool), count)
    rows = [(f"wave{wave}_incumbent_{j:02d}",
             np.asarray(pool[j]["x"], float).copy()) for j in range(keep)]
    rng = np.random.default_rng(SEARCH_SEEDS[case] + 100 * wave)
    # Fractions of the original declared bounds, not archived uncertainty.
    fractions = np.asarray([.10, .12, .10, .12, .12, .12, .12, .12, .12])
    if wave == 2:
        fractions *= .42
    span = BOUNDS_ARRAY[:, 1] - BOUNDS_ARRAY[:, 0]
    attempts = 0
    while len(rows) < count and attempts < 10000:
        parent = np.asarray(pool[attempts % keep]["x"], float)
        x = np.clip(parent + rng.normal(size=len(NAMES)) * fractions * span,
                    BOUNDS_ARRAY[:, 0], BOUNDS_ARRAY[:, 1])
        attempts += 1
        if not core.valid(x):
            continue
        if any(np.allclose(x, old, rtol=0., atol=1e-12) for _, old in rows):
            continue
        rows.append((f"wave{wave}_proposal_{len(rows)-keep:03d}", x))
    if len(rows) != count:
        raise RuntimeError(f"could not construct refinement wave {wave}")
    return rows


def source_digest():
    sources = [Path(__file__), Path(core.__file__),
               Path(core.__file__).parents[1] / "literature_ct" / "model.py",
               Path(core.__file__).parents[1] / "literature_ct" / "projected_bulk.py",
               Path(core.__file__).with_name("copper_seb_adapter.py"),
               Path(core.__file__).with_name("w2024_adapter.py"),
               Path(core.__file__).with_name("prospect.py"),
               # Tip integrator and material laws also determine results.
               Path(core.__file__).parents[1] / "ast2018" / "spatial.py",
               Path(core.__file__).parents[1] / "literature_ct" / "materials.py",
               Path(core.__file__).parents[1] / "literature_ct" / "unload_model.py",
               Path(core.__file__).parents[1] / "literature_ct_log_tail" / "materials.py",
               Path(core.__file__).parents[1] / "literature_ct_log_tail" / "materials_scaled.py"]
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sources}
    return hashes, hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def continuation_verdict(case, result, setting):
    """Prospect verdict if a censored run should be resumed, else None."""
    limit = getattr(setting, "prospect_reject_cost", None)
    live = result.get("live_checkpoint")
    if (case != "W" or limit is None or result.get("status") not in CENSORED
            or not live or not Path(live).exists() or not result.get("history")):
        return None
    from .cross_system_stateful_refit import grouped_observations
    from .prospect import prospect
    verdict = prospect(result["history"], result["expanded_config"],
                       grouped_observations(core.W_CONDITION))
    if verdict["cost"] is None or verdict["cost"] > float(limit):
        return None
    return verdict


def continued(case, x, setting, path, checkpoint_dir):
    """Run one candidate, resuming promising censored segments."""
    path = Path(path)
    current = setting
    result = core.isolated(case, x, current, path, checkpoint_dir=checkpoint_dir)
    segments = []
    while True:
        verdict = continuation_verdict(case, result, setting)
        segments.append(dict(status=result.get("status"),
                             elapsed_s=result.get("elapsed_s"),
                             rows=len(result.get("history") or []),
                             maximum_steps=current.maximum_steps,
                             live_prospect_cost=None if verdict is None else verdict["cost"]))
        if verdict is None or len(segments) > CONTINUATION_SEGMENTS:
            break
        if result["status"] == "numerical_step_limit":
            current = replace(current, maximum_steps=current.maximum_steps + setting.maximum_steps)
        result = core.isolated(case, x, current, path, checkpoint_dir=checkpoint_dir,
                               resume_checkpoint=result["live_checkpoint"])
    result["continuation"] = dict(
        segments=segments, resumed=len(segments) - 1,
        maximum_resumes=CONTINUATION_SEGMENTS,
        elapsed_total_s=float(sum(row["elapsed_s"] or 0. for row in segments)),
        policy="resume while censored and live prospect <= prospect_reject_cost")
    temporary = path.with_name(path.name + ".continued.gz")
    with gzip.open(temporary, "wt") as stream:
        json.dump(result, stream, allow_nan=True)
    os.replace(temporary, path)
    return result


def run_batch(case, candidates, setting, stage, workers, digest,
              origin="fresh_campaign_only"):
    folder = ROOT / case
    cache = folder / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    records, pending = [], {}
    for label, vector in candidates:
        x = np.asarray(vector, float)
        if not core.valid(x):
            continue
        descriptor = dict(case=case, label=label, stage=stage,
                          x=x.tolist(), settings=asdict(setting),
                          source_digest=digest,
                          opening_family="exp_log_tail_scaled",
                          candidate_origin=origin)
        resumable = case == "W" and setting.prospect_reject_cost is not None
        if resumable:
            descriptor["continuation_segments"] = CONTINUATION_SEGMENTS
        key = hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()[:24]
        path = cache / f"{key}.json.gz"
        if path.exists():
            with gzip.open(path, "rt") as stream:
                result = json.load(stream)
            records.append(dict(key=key, path=str(path), cached=True,
                                status=result.get("status"),
                                elapsed_s=_elapsed(result),
                                assessment=core.assessment(case, result),
                                **descriptor))
        else:
            pending[key] = descriptor, path
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def launch(row, path):
            if "continuation_segments" in row:
                return continued(case, row["x"], setting, path,
                                 path.with_name(path.name.split(".")[0] + ".ckpt"))
            return core.isolated(case, row["x"], setting, path)
        futures = {pool.submit(launch, row, path):
                   (key, row, path) for key, (row, path) in pending.items()}
        for future in as_completed(futures):
            key, descriptor, path = futures[future]
            result = future.result()
            record = dict(key=key, path=str(path), cached=False,
                          status=result.get("status"),
                          elapsed_s=_elapsed(result),
                          resumed=(result.get("continuation") or {}).get("resumed", 0),
                          assessment=core.assessment(case, result),
                          **descriptor)
            records.append(record)
            with (folder / "ledger.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            print(case, stage, descriptor["label"], core.rank(record["assessment"]),
                  flush=True)
    records.sort(key=lambda row: core.rank(row["assessment"]))
    core.atomic_json(folder / f"{stage}.json", records)
    return records


def _elapsed(result):
    total = (result.get("continuation") or {}).get("elapsed_total_s")
    return result.get("elapsed_s") if total is None else total


def plot_case(case, confirmation, summary):
    folder = ROOT / case
    with gzip.open(confirmation["path"], "rt") as stream:
        result = json.load(stream)
    rows = core.observed(case)
    xp, yp = core.prediction(case, result)
    scale = 1e6 if case == "W" else 1e3
    ylabel = "K (MPa sqrt(m))" if case == "W" else "J (kJ m$^{-2}$)"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for curve_id in sorted({row["curve_id"] for row in rows}):
        subset = sorted((row for row in rows if row["curve_id"] == curve_id),
                        key=lambda row: row["crack_extension_m"])
        xo = np.asarray([row["crack_extension_m"] for row in subset])
        yo = np.asarray([row["value_SI"] for row in subset])
        pred = np.interp(xo, xp, yp)
        axes[0].plot(xo * 1e3, yo / scale, "o", label=f"experiment {curve_id[-1]}")
        axes[1].plot(xo * 1e3, (pred - yo) / scale, "o-")
    axes[0].plot(xp * 1e3, yp / scale, "k-", label=("seeded" if summary.get("archived_vectors_used") else "fresh") + " projected-bulk fit")
    axes[0].set(xlabel="crack extension (mm)", ylabel=ylabel)
    axes[1].axhline(0, color="k", lw=.8)
    axes[1].set(xlabel="crack extension (mm)", ylabel=f"residual ({ylabel})")
    axes[0].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(folder / "fit_and_residuals.png", dpi=200)
    plt.close(fig)

    history = result["history"]
    extension = np.asarray([row["extension_m"] for row in history]) * 1e3
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(extension, [row["J_pl_N_m"] /
        max(row["J_total_N_m"], 1e-30) for row in history])
    axes[0].set(xlabel="crack extension (mm)", ylabel="plastic J / total J")
    axes[1].semilogy(extension, np.maximum(
        [row.get("bulk_retained_mean_m2", 0.) for row in history], 1.),
        label="retained")
    axes[1].semilogy(extension, np.maximum(
        [row.get("bulk_mobile_mean_m2", 0.) for row in history], 1.),
        label="mobile")
    axes[1].set(xlabel="crack extension (mm)",
                ylabel="projected bulk density (m$^{-2}$)")
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(folder / "mechanism_history.png", dpi=200)
    plt.close(fig)

    # Machine-readable curve and state record for independent plotting/audit.
    with (folder / "confirmed_curve.csv").open("w", newline="") as stream:
        fields = sorted({key for row in history for key in row})
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(history)
    core.atomic_json(folder / "summary.json", summary)


def seed_pool(case, campaigns, per_campaign):
    """Best ranked vectors of earlier campaigns (seeded mode; provenance kept)."""
    pool = []
    for root in campaigns:
        # A campaign root, or a JSON list of {label, x, cost, full_support}
        # (e.g. a profile around an archived vector).
        source = Path(root) if Path(root).is_file() else Path(root) / case / "refined_wave2.json"
        rows = json.loads(source.read_text())
        for row in rows:
            row.setdefault("assessment", dict(full_support=row.get("full_support"),
                                              cost=row.get("cost")))
        rows = sorted(rows, key=lambda row: core.rank(row["assessment"]))
        for row in rows[:per_campaign]:
            x = np.asarray(row["x"], float)
            if not core.valid(x):
                raise ValueError(f"seed {row['label']} from {source} is outside the bounds")
            if any(np.allclose(x, old["x"], rtol=0., atol=1e-12) for old in pool):
                continue
            pool.append(dict(x=x.tolist(), source=str(source), label=row["label"],
                             archived_cost=row["assessment"].get("cost"),
                             archived_rank=list(core.rank(row["assessment"]))))
    # Archived costs come from differing settings; the seeds are re-run as
    # wave-1 incumbents and every later choice uses the new results only.
    pool.sort(key=lambda row: (row["archived_rank"][0], row["archived_rank"][1]))
    return pool


def fit_case(case, workers, digest, robust=False, seeds=None):
    if seeds:
        broad = None
        origin = "seeded_from_archived_campaigns"
        wave1 = run_batch(case, refinement(seeds, case, 32, 1),
                          settings(case, "refined", robust), "refined_wave1",
                          workers, digest, origin)
    else:
        origin = "fresh_campaign_only"
        broad = run_batch(case, fresh_lhs(case), settings(case, "broad", robust),
                          "broad", workers, digest)
        wave1 = run_batch(case, refinement(broad, case, 32, 1),
                          settings(case, "refined", robust), "refined_wave1", workers, digest)
    wave2 = run_batch(case, refinement(wave1, case, 24, 2),
                      settings(case, "refined", robust), "refined_wave2", workers, digest,
                      origin)
    selected = wave2[0]
    confirmation = run_batch(case,
        [("selected_unchanged_256", np.asarray(selected["x"], float))],
        settings(case, "confirmation", robust), "confirmation", 1, digest, origin)[0]
    summary = dict(case=case, independent_fit=not seeds, fresh_refit=not seeds,
        archived_vectors_used=bool(seeds), seeds=seeds or [],
        parameter_names=NAMES, bounds=BOUNDS,
        search_counts=dict(broad=0 if broad is None else len(broad),
                           refined_wave1=len(wave1), refined_wave2=len(wave2)),
        robust_settings=bool(robust),
        selected=selected, confirmation=confirmation,
        decision=(("Seeded refinement from the best vectors of earlier campaigns "
                   "(listed in seeds), re-run and ranked under these settings only; "
                   "no cross-material constraint or fitted shielding multiplier.")
                  if seeds else
                  ("Fresh broad-to-refined projected-bulk fit; no archived vector, "
                   "cross-material constraint, or fitted shielding multiplier.")))
    plot_case(case, confirmation, summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=["W", "CuAl25"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--robust", action="store_true",
                        help="runs-finish package plus prospect screen")
    parser.add_argument("--seed-campaigns", nargs="+", default=None,
                        help="seeded mode: earlier campaign roots (or JSON vector lists) whose best vectors "
                             "start the refinement (replaces the broad stage)")
    parser.add_argument("--seeds-per-campaign", type=int, default=3)
    parser.add_argument("--root", default=None,
                        help="campaign folder (default: the archived 20261120 root)")
    args = parser.parse_args()
    global ROOT
    if args.root is not None:
        ROOT = Path(args.root)
    if (args.robust or args.seed_campaigns) and args.root is None:
        raise SystemExit("--robust/--seed-campaigns require a new --root; "
                         "the archived ledger is not mixed")
    seeds = {case: seed_pool(case, args.seed_campaigns, args.seeds_per_campaign)
             for case in args.cases} if args.seed_campaigns else {}
    hashes, digest = source_digest()
    ROOT.mkdir(parents=True, exist_ok=True)
    core.atomic_json(ROOT / "plan.json", dict(
        cases=args.cases, independent_fits=not seeds, fresh_refit=not seeds,
        archived_vectors_used=bool(seeds), seeds=seeds,
        continuation_segments=CONTINUATION_SEGMENTS if args.robust else 0,
        broad_design=("none: seeded refinement" if seeds else "64-point Latin hypercube"),
        refined_design="32-point basin search then 24-point tighter search",
        confirmation="unchanged vector; 256 bulk cells and 128 tip cells",
        parameter_names=NAMES, bounds=BOUNDS, robust_settings=bool(args.robust),
        search_seeds=SEARCH_SEEDS, source_hashes=hashes, source_digest=digest))
    outcomes = []
    for case in args.cases:
        outcomes.append(fit_case(case, args.workers, digest, args.robust,
                                 seeds.get(case)))
        core.atomic_json(ROOT / "campaign_summary.json", outcomes)


if __name__ == "__main__":
    main()
