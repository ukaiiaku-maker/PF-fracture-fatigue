"""State-aware native refits for representative poorly fitted systems.

The measured curve remains the objective.  Plastic-state metrics are written
beside (not added to) that objective so an opening-controlled numerical fit
cannot be mistaken for identification of the microstructure evolution.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..literature_ct.cache_io import load, pack_rng
from ..literature_ct.model import Settings
from ..literature_ct.objective import curve
from ..literature_ct_log_tail.materials_scaled import BOUNDS, NAMES
from .aa2090_adapter import simulate_aa2090
from .cross_system_state_evolution_audit import summarize_history
from .data import read_targets, spacing_weights
from .stateful_inverse_math import pivot_tail_proposal
from .w2024_adapter import simulate_w2024, w2024_observed_curve


ROOT = Path("runs/expanded_arrhenius_logtail_20261111/stateful_cross_system_20261120")
CASES = {
    "AA2090_p25C": {
        "condition": "AA2090_T81_LT_p25C",
        "seed": Path("runs/expanded_arrhenius_logtail_20261111/other_poor_native_check_20261113/"
                     "cache/36a917c29385e70b4b9793bf.json.gz"),
        "observable": "J_total",
    },
    "W_recrystallized_RT": {
        "condition": "W2024_fig13_recrystallized_RT",
        "seed": Path("runs/expanded_arrhenius_logtail_20261111/w2024/near_zero_tail/"
                     "W2024_fig13_recrystallized_RT/cache/5aacf5b14ffe26e39ef99402.json.gz"),
        "observable": "K_R_reported",
    },
}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def in_bounds(x):
    x = np.asarray(x, float)
    bounds = np.asarray(BOUNDS, float)
    return (x.shape == (9,) and np.all(np.isfinite(x)) and
            np.all(x >= bounds[:, 0]) and np.all(x <= bounds[:, 1]) and x[1] < x[0])


def grouped_observations(condition):
    rows = read_targets(condition)
    return {
        label: sorted((row for row in rows if row["curve_id"] == label),
                      key=lambda row: row["crack_extension_m"])
        for label in sorted({row["curve_id"] for row in rows})
    }


def prediction(result, observable):
    if observable == "J_total":
        return curve(result, "J_total_N_m")
    if observable == "K_R_reported":
        values = w2024_observed_curve(result)
        return values[:, 0], values[:, 1]
    raise ValueError(observable)


def assess(result, observations, observable):
    history = result.get("history") or []
    if not history:
        return {"full_support": False, "support_fraction": 0.0, "cost": None,
                "restoration": 1e6, "curves": [], "error": result.get("error")}
    xp, yp = prediction(result, observable)
    required = max(row["crack_extension_m"] for rows in observations.values() for row in rows)
    support = min(float(xp[-1] / required), 1.0)
    complete = result.get("status") == "complete" and support >= 1.0 - 1e-8
    metrics = []
    terms = []
    for label, rows in observations.items():
        x = np.asarray([row["crack_extension_m"] for row in rows])
        y = np.asarray([row["value_SI"] for row in rows])
        included = x <= xp[-1]
        if not np.any(included):
            metrics.append({"curve": label, "points": len(rows), "supported_points": 0})
            continue
        pred = np.interp(x[included], xp, yp)
        selected = [row for row, keep in zip(rows, included) if keep]
        weights = np.asarray(spacing_weights(selected), float)
        weights /= weights.sum()
        mean = max(float(np.sum(weights * np.abs(y[included]))), 1e-30)
        residual = pred - y[included]
        rms = float(np.sqrt(np.sum(weights * residual ** 2)) / mean)
        rise = float(((pred[-1] - pred[0]) - (y[included][-1] - y[included][0])) / mean)
        centered = residual - float(weights @ residual)
        shape = float(np.sqrt(np.sum(weights * centered ** 2)) / mean)
        term = rms ** 2 + .35 * rise ** 2 + .5 * shape ** 2
        terms.append(term)
        metrics.append({"curve": label, "points": len(rows),
                        "supported_points": int(sum(included)),
                        "full_support": bool(complete and np.all(included)),
                        "rms_over_mean": rms, "rise_error_over_mean": rise,
                        "shape_rms_over_mean": shape,
                        "measured_first": float(y[0]), "measured_last": float(y[-1]),
                        "predicted_first": float(pred[0]),
                        "predicted_last_supported": float(pred[-1])})
    state = summarize_history(history)
    return {"full_support": bool(complete), "support_fraction": support,
            "cost": float(np.mean(terms)) if complete and terms else None,
            "restoration": float(1.0 - support), "curves": metrics,
            "state": state, "status": result.get("status")}


def rank(assessment):
    if assessment["full_support"]:
        return (0, float(assessment["cost"]))
    return (1, float(assessment["restoration"]))


def simulate(case, vector, settings):
    condition = case["condition"]
    if case["observable"] == "J_total":
        return simulate_aa2090(condition, vector, settings,
                               opening_family="exp_log_tail_scaled")
    return simulate_w2024(condition, vector, settings,
                          opening_family="exp_log_tail_scaled")


def _simulate_worker(case, vector, settings_dict, output_path):
    """Process boundary makes the wall limit enforceable inside SciPy roots."""
    try:
        result = simulate(case, vector, Settings(**settings_dict))
    except Exception as exc:
        result = {"status": "worker_failure", "error": f"{type(exc).__name__}: {exc}",
                  "history": [], "x": list(map(float, vector)), "settings": settings_dict}
    with gzip.open(output_path, "wt") as stream:
        json.dump(result, stream)


def isolated_simulate(case, vector, settings, output_path):
    """Run one native trajectory with a hard, fail-closed process watchdog."""
    output_path = Path(output_path)
    if output_path.exists(): output_path.unlink()
    context = mp.get_context("spawn")
    process = context.Process(target=_simulate_worker,
        args=(case, list(map(float, vector)), asdict(settings), str(output_path)))
    process.start()
    process.join(float(settings.wall_limit_s) + 30.)
    if process.is_alive():
        process.terminate(); process.join(10.)
        if process.is_alive(): process.kill(); process.join(10.)
        return {"status": "numerical_wall_limit",
                "error": "isolated native worker exceeded hard wall limit",
                "history": [], "x": list(map(float, vector)), "settings": asdict(settings),
                "hard_watchdog_terminated": True}
    if not output_path.exists():
        return {"status": "worker_failure",
                "error": f"isolated native worker exited {process.exitcode} without result",
                "history": [], "x": list(map(float, vector)), "settings": asdict(settings)}
    with gzip.open(output_path, "rt") as stream:
        return json.load(stream)


def candidate_pool(seed, seed_result):
    """Opening, emission and glide/release moves; no fitted state multiplier."""
    seed = np.asarray(seed, float)
    pool = [("seed", seed.copy())]
    # Put the coupled microstructure moves before the wider opening sweep so a
    # bounded run cannot spend its entire budget on opening-level corrections.
    for emission, glide in ((10., 5.), (20., 10.), (30., 15.),
                            (35., 25.), (40., 25.), (40., 35.), (45., 35.)):
        x = seed.copy(); x[3] = emission; x[5] = glide
        pool.append((f"emission_{emission:g}_glide_{glide:g}", x))
    for value in (10., 20., 30., 35., 40., 45., 50.):
        x = seed.copy(); x[3] = value
        pool.append((f"emission_{value:g}", x))
    for value in (5., 10., 15., 25., 35., 45.):
        x = seed.copy(); x[5] = value
        pool.append((f"glide_release_{value:g}", x))
    for delta in (-2., -1., 1., 2., -4., 4., -8., 8.):
        x = seed.copy(); x[[0, 1]] += delta
        pool.append((f"opening_level_{delta:+g}", x))
    history = seed_result.get("history") or []
    stresses = np.asarray([row.get("cleavage_effective_stress_Pa", 0.) for row in history])
    positive = stresses[stresses > 0]
    if len(positive):
        pivot = float(np.median(positive))
        domain = np.linspace(0., float(np.max(positive)) * 1.1, 100)
        early = seed_result["material"]["cleavage"]["early"]
        for tail in (.25, .6, 1., 2.):
            try:
                x = pivot_tail_proposal(seed, pivot, tail, pivot, BOUNDS,
                    exp_a=early["exp_a"], exp_n=early["exp_n"],
                    domain_stress_Pa=domain)
            except ValueError:
                continue
            pool.append((f"pivot_tail_{tail:g}", x))
    unique = []
    seen = set()
    for label, x in pool:
        key = tuple(np.round(x, 12))
        if in_bounds(x) and key not in seen:
            unique.append((label, x)); seen.add(key)
    return unique


def local_pool(best):
    best = np.asarray(best, float)
    pool = []
    for delta in (-.5, -.25, .25, .5):
        x = best.copy(); x[[0, 1]] += delta
        pool.append((f"local_opening_{delta:+g}", x))
    for index, name, deltas in ((3, "emission", (-2., -1., 1., 2.)),
                                (5, "glide", (-4., -2., 2., 4.))):
        for delta in deltas:
            x = best.copy(); x[index] += delta
            pool.append((f"local_{name}_{delta:+g}", x))
    return [(label, x) for label, x in pool if in_bounds(x)]


class Evaluator:
    def __init__(self, root, case, observations, maximum):
        self.root = Path(root); self.case = case; self.observations = observations
        self.maximum = maximum; self.calls = 0; self.records = []
        (self.root / "cache").mkdir(parents=True, exist_ok=True)

    def evaluate(self, vector, settings, stage, label):
        descriptor = {"condition": self.case["condition"], "x": list(map(float, vector)),
                      "settings": asdict(settings), "opening_family": "exp_log_tail_scaled"}
        key = hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()[:24]
        path = self.root / "cache" / f"{key}.json.gz"
        if path.exists():
            result = load(path, expand=False); cached = True
        else:
            if self.calls >= self.maximum:
                return None
            self.calls += 1; cached = False
            started = time.monotonic()
            worker_path = path.with_name(path.name + ".worker.gz")
            result = isolated_simulate(self.case, vector, settings, worker_path)
            if worker_path.exists(): worker_path.unlink()
            result["cross_system_wall_s"] = time.monotonic() - started
            pack_rng(result, path)
            temp = path.with_name(path.name + ".tmp")
            with gzip.open(temp, "wt") as stream: json.dump(result, stream)
            os.replace(temp, path)
        assessment = assess(result, self.observations, self.case["observable"])
        record = {"key": key, "path": str(path), "stage": stage, "label": label,
                  "x": list(map(float, vector)), "status": result.get("status"),
                  "assessment": assessment, "rank": rank(assessment), "cached": cached,
                  "elapsed_s": result.get("elapsed_s", result.get("cross_system_wall_s"))}
        self.records.append(record)
        atomic_json(self.root / "records.json", self.records)
        print(stage, label, record["status"], "support",
              round(assessment["support_fraction"], 3), "cost", assessment["cost"],
              "dormant", assessment.get("state", {}).get(
                  "plasticity_dormant_by_audit_definition"), flush=True)
        return record


def write_outputs(root, case, observations, summary):
    """Write measured/predicted curves, residuals, and mechanism histories."""
    fine = summary.get("unchanged_128")
    selected = fine if fine and fine["assessment"]["full_support"] else summary["best_coarse"]
    result = load(selected["path"], expand=False)
    xp, yp = prediction(result, case["observable"])
    residuals = []
    fig, axis = plt.subplots(figsize=(7, 5))
    for label, rows in observations.items():
        x = np.asarray([row["crack_extension_m"] for row in rows])
        y = np.asarray([row["value_SI"] for row in rows])
        pred = np.interp(x, xp, yp)
        axis.plot(x * 1e3, y, "o", label=f"measured {label}")
        for row, value in zip(rows, pred):
            residuals.append({"curve": label, "point_id": row["point_id"],
                              "extension_m": row["crack_extension_m"],
                              "measured": row["value_SI"], "predicted": float(value),
                              "residual": float(value - row["value_SI"])})
    axis.plot(xp * 1e3, yp, "k-", label="selected unchanged native")
    axis.set_xlabel(r"Crack extension $\Delta a$ (mm)")
    axis.set_ylabel("J (N/m)" if case["observable"] == "J_total" else r"K (Pa$\sqrt{m}$)")
    axis.grid(alpha=.25); axis.legend(fontsize=7); fig.tight_layout()
    fig.savefig(Path(root) / "prediction_and_residuals.png", dpi=180); plt.close(fig)
    with (Path(root) / "residuals.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=residuals[0].keys())
        writer.writeheader(); writer.writerows(residuals)
    h = result["history"]
    x = np.asarray([row["extension_m"] for row in h]) * 1e3
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for axis, key, scale, label in zip(
            axes.flat,
            ("radius_m", "shielding_pre_MPa_sqrt_m", "J_pl_N_m", "rho_retained_sum_m2"),
            (1e9, 1., 1e-3, 1.),
            ("Tip radius (nm)", r"Shielding (MPa$\sqrt{m}$)",
             r"Plastic J (kJ/m$^2$)", r"Retained density (m$^{-2}$)")):
        axis.plot(x, [row[key] * scale for row in h])
        axis.set_xlabel(r"Crack extension $\Delta a$ (mm)"); axis.set_ylabel(label)
        axis.grid(alpha=.25)
    fig.savefig(Path(root) / "mechanism_histories.png", dpi=180); plt.close(fig)
    a = selected["assessment"]
    state = a.get("state", {})
    report = [f"# {summary['case']} state-aware native refit", "",
        f"- Status: {selected['status']} with full support = {a['full_support']}.",
        f"- Selected cost: {a['cost']}.",
        f"- Plasticity dormant: {state.get('plasticity_dormant_by_audit_definition')}.",
        f"- Peak plastic-J fraction: {state.get('Jpl_fraction_peak')}.",
        f"- Peak shielding/K fraction: {state.get('shielding_over_K_peak')}.",
        f"- Initial/end/minimum radius (nm): {state.get('radius_initial_nm')} / "
        f"{state.get('radius_end_nm')} / {state.get('radius_minimum_nm')}.",
        f"- Decision: {summary['decision']}.", "",
        "The experimental curve defines the objective. State activity is reported",
        "separately and was not rewarded by an artificial penalty or multiplier.", ""]
    (Path(root) / "REPORT.md").write_text("\n".join(report))


def run(name, root=ROOT, maximum=28, fine_wall_s=600., fine_k_step_MPa=1.,
        confirm_only=False):
    case = CASES[name]
    root = Path(root) / name
    root.mkdir(parents=True, exist_ok=True)
    seed_result = load(case["seed"], expand=False)
    seed = np.asarray(seed_result["x"], float)
    observations = grouped_observations(case["condition"])
    old = Settings(**seed_result["settings"])
    coarse = replace(old, bins=64, group=min(old.group, 128), K_step_MPa=max(old.K_step_MPa, 2.),
                     wall_limit_s=min(old.wall_limit_s, 300.), maximum_steps=min(old.maximum_steps, 60000))
    fine = replace(coarse, bins=128, group=min(coarse.group, 128),
                   K_step_MPa=float(fine_k_step_MPa), wall_limit_s=float(fine_wall_s),
                   maximum_steps=max(coarse.maximum_steps, 120000))
    atomic_json(root / "plan.json", {"case": name, **case, "seed": str(case["seed"]),
        "names": NAMES, "bounds": BOUNDS, "coarse": asdict(coarse), "fine": asdict(fine),
        "maximum_new_calls": maximum, "confirm_only": bool(confirm_only),
        "selection": "experimental curve cost; state feedback reported separately",
        "mechanism_rule": "opening-only fit is not called microstructure identification"})
    evaluator = Evaluator(root, case, observations, maximum)
    if confirm_only:
        prior = json.loads((root / "summary.json").read_text())
        best = prior["best_coarse"]
        fine_record = evaluator.evaluate(best["x"], fine, "confirmation",
                                         f"unchanged_128_wall_{fine.wall_limit_s:g}s")
        summary = {"case": name, "condition": case["condition"],
                   "new_calls": evaluator.calls, "best_coarse": best,
                   "unchanged_128": fine_record,
                   "decision": ("mechanism-supported candidate" if fine_record and
                       fine_record["assessment"].get("state", {}).get(
                           "plasticity_dormant_by_audit_definition") is False else
                       "opening-controlled candidate; plastic evolution not identified")}
        atomic_json(root / "summary.json", summary)
        write_outputs(root, case, observations, summary)
        return summary
    for label, vector in candidate_pool(seed, seed_result):
        if evaluator.calls >= max(1, maximum - 9): break
        evaluator.evaluate(vector, coarse, "coarse", label)
    complete = [row for row in evaluator.records if row["assessment"]["full_support"]]
    if complete:
        best = min(complete, key=lambda row: row["assessment"]["cost"])
        for label, vector in local_pool(best["x"]):
            if evaluator.calls >= maximum - 1: break
            evaluator.evaluate(vector, coarse, "local", label)
        complete = [row for row in evaluator.records if row["assessment"]["full_support"]]
        best = min(complete, key=lambda row: row["assessment"]["cost"])
        fine_record = evaluator.evaluate(best["x"], fine, "confirmation", "unchanged_128")
    else:
        best = min(evaluator.records, key=lambda row: row["rank"])
        fine_record = None
    selected_for_decision = (fine_record if fine_record and
                             fine_record["assessment"]["full_support"] else best)
    summary = {"case": name, "condition": case["condition"], "new_calls": evaluator.calls,
               "best_coarse": best, "unchanged_128": fine_record,
               "decision": ("mechanism-supported candidate" if selected_for_decision["assessment"].get("state", {}).get(
                   "plasticity_dormant_by_audit_definition") is False else
                   "opening-controlled candidate; plastic evolution not identified")}
    atomic_json(root / "summary.json", summary)
    write_outputs(root, case, observations, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--maximum", type=int, default=28)
    parser.add_argument("--fine-wall-s", type=float, default=600.)
    parser.add_argument("--fine-k-step-MPa", type=float, default=1.)
    parser.add_argument("--confirm-only", action="store_true")
    args = parser.parse_args()
    run(args.case, args.root, args.maximum, args.fine_wall_s,
        args.fine_k_step_MPa, args.confirm_only)
