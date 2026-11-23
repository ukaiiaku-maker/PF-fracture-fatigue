"""Audit whether saved fracture fits actually use evolving tip plasticity.

This is deliberately an observation-only tool.  It reads complete native
spatial 1-D trajectories and reports state evolution separately from curve
fit quality.  It does not reinterpret a barrier vector or add a bulk law.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_CASES = {
    "A516 0 C (poor curvature)": Path(
        "runs/expanded_arrhenius_logtail_20261111/a516_emission40_fine_20261114/"
        "cache/57cdc4f6e42b8aa90dc2a291.json.gz"),
    "AA2090 +25 C (wrong trend)": Path(
        "runs/expanded_arrhenius_logtail_20261111/other_poor_native_check_20261113/"
        "cache/36a917c29385e70b4b9793bf.json.gz"),
    "CuAl25 20 C (low curve)": Path(
        "runs/expanded_arrhenius_logtail_20261111/"
        "cross_system_microstructure_fine128_20261114/"
        "cache/9d9a797adbca7cafb93feb95.json.gz"),
    "W RT (flat response)": Path(
        "runs/expanded_arrhenius_logtail_20261111/w2024/near_zero_tail/"
        "W2024_fig13_recrystallized_RT/cache/5aacf5b14ffe26e39ef99402.json.gz"),
    "CrMnFeCoNi 293 K (good control)": Path(
        "runs/expanded_arrhenius_logtail_20261111/hea2014/matched_controls/"
        "CrMnFeCoNi_293K/f3a8c1ec18080d2eed71322c.json.gz"),
}


def _finite(history, key, default=0.0):
    return np.asarray([
        float(row.get(key, default)) if np.isfinite(float(row.get(key, default))) else default
        for row in history
    ])


def summarize_history(history):
    """Return dimensionless feedback measures and dimensional state ranges."""
    if len(history) < 2:
        raise ValueError("a state audit needs at least two history rows")
    ext = _finite(history, "extension_m")
    j = _finite(history, "J_total_N_m")
    jpl = _finite(history, "J_pl_N_m")
    kel = _finite(history, "K_el_MPa_sqrt_m")
    shield = _finite(history, "shielding_pre_MPa_sqrt_m")
    radius = _finite(history, "radius_m")
    upl = _finite(history, "plastic_loadline_m")
    actuator = _finite(history, "actuator_m")
    mobile = _finite(history, "rho_mobile_sum_m2")
    retained = _finite(history, "rho_retained_sum_m2")
    line = _finite(history, "total_line_per_m")
    active = ext > max(float(ext[-1]), 0.0) * 1e-8
    if not np.any(active):
        active = np.arange(len(ext)) > 0
    radius0 = float(radius[0])
    j_fraction = np.divide(np.abs(jpl), np.maximum(np.abs(j), 1e-30))
    upl_fraction = np.divide(np.abs(upl), np.maximum(np.abs(actuator), 1e-30))
    shield_fraction = np.divide(np.abs(shield), np.maximum(np.abs(kel), 1e-30))
    max_feedback = max(float(np.max(j_fraction[active])),
                       float(np.max(upl_fraction[active])),
                       float(np.max(shield_fraction[active])))
    radius_change = abs(float(radius[-1]) - radius0) / max(abs(radius0), 1e-30)
    # "Dormant" is descriptive, not a constitutive acceptance gate.  It means
    # the recorded plastic work/displacement/shielding channels all remain
    # below one percent. Radius is classified separately: in several failed
    # fits it changes dramatically by sharpening toward its lower bound while
    # plastic blunting and shielding remain negligible.
    dormant = bool(max_feedback < 1e-2)
    return {
        "extension_um": float(ext[-1] * 1e6),
        "J_end_kJ_m2": float(j[-1] / 1e3),
        "Jpl_end_kJ_m2": float(jpl[-1] / 1e3),
        "Jpl_fraction_end": float(j_fraction[-1]),
        "Jpl_fraction_peak": float(np.max(j_fraction[active])),
        "plastic_loadline_end_um": float(upl[-1] * 1e6),
        "plastic_actuator_fraction_end": float(upl_fraction[-1]),
        "plastic_actuator_fraction_peak": float(np.max(upl_fraction[active])),
        "shielding_initial_MPa_sqrt_m": float(shield[0]),
        "shielding_end_MPa_sqrt_m": float(shield[-1]),
        "shielding_peak_abs_MPa_sqrt_m": float(np.max(np.abs(shield))),
        "shielding_over_K_peak": float(np.max(shield_fraction[active])),
        "radius_initial_nm": float(radius0 * 1e9),
        "radius_end_nm": float(radius[-1] * 1e9),
        "radius_peak_nm": float(np.max(radius) * 1e9),
        "radius_minimum_nm": float(np.min(radius) * 1e9),
        "radius_relative_change": float(radius_change),
        "radius_evolves_without_material_feedback": bool(dormant and radius_change >= 5e-2),
        "mobile_initial_m2": float(mobile[0]),
        "mobile_end_m2": float(mobile[-1]),
        "mobile_peak_m2": float(np.max(mobile)),
        "retained_initial_m2": float(retained[0]),
        "retained_end_m2": float(retained[-1]),
        "retained_peak_m2": float(np.max(retained)),
        "line_initial_per_m": float(line[0]),
        "line_end_per_m": float(line[-1]),
        "line_peak_per_m": float(np.max(line)),
        "max_recorded_feedback_fraction": float(max_feedback),
        "plasticity_dormant_by_audit_definition": dormant,
    }


def load_case(path):
    with gzip.open(path, "rt") as stream:
        result = json.load(stream)
    if result.get("status") != "complete":
        raise ValueError(f"{path}: trajectory is {result.get('status')!r}, not complete")
    history = result.get("history") or []
    summary = summarize_history(history)
    summary.update(status=result["status"], path=str(path), vector=result.get("x"))
    return result, summary


def _plot(cases, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for name, result in cases.items():
        h = result["history"]
        x = _finite(h, "extension_m") * 1e6
        axes[0, 0].plot(x, _finite(h, "J_pl_N_m") /
                        np.maximum(_finite(h, "J_total_N_m"), 1e-30), label=name)
        axes[0, 1].plot(x, _finite(h, "shielding_pre_MPa_sqrt_m"), label=name)
        axes[1, 0].plot(x, _finite(h, "radius_m") * 1e9, label=name)
        axes[1, 1].plot(x, _finite(h, "rho_mobile_sum_m2") +
                        _finite(h, "rho_retained_sum_m2"), label=name)
    labels = ((r"$J_{pl}/J$", "Plastic-work contribution"),
              (r"Shielding (MPa$\sqrt{m}$)", "Signed tip shielding"),
              ("Tip radius (nm)", "Blunting state"),
              (r"Summed density (m$^{-2}$)", "Mobile + retained content"))
    for ax, (ylabel, title) in zip(axes.flat, labels):
        ax.set_xlabel(r"Crack extension $\Delta a$ ($\mu$m)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=.25)
    axes[1, 1].set_yscale("log")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def write_audit(output_dir, case_paths=DEFAULT_CASES):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = {}
    rows = []
    for name, path in case_paths.items():
        result, row = load_case(path)
        row = {"case": name, **row}
        rows.append(row)
        cases[name] = result
    fields = ["case"] + [key for key in rows[0] if key != "case"]
    with (output_dir / "state_evolution_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "state_evolution_metrics.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n")
    _plot(cases, output_dir / "state_evolution_comparison.png")
    dormant = [row["case"] for row in rows if row["plasticity_dormant_by_audit_definition"]]
    active = [row["case"] for row in rows if not row["plasticity_dormant_by_audit_definition"]]
    report = [
        "# Cross-system native tip-state audit", "",
        "This audit reads complete saved spatial 1-D trajectories. It does not refit",
        "parameters and does not introduce a bulk-plasticity correction.", "",
        "## Result", "",
        f"- Dormant by the declared diagnostic definition: {', '.join(dormant) or 'none'}.",
        f"- Measurably active: {', '.join(active) or 'none'}.",
        "- Dormant means all recorded plastic-work, plastic-displacement, and",
        "  shielding feedback fractions stay below 1%. Radius evolution is",
        "  classified separately, because sharpening toward a radius floor is not",
        "  evidence of plastic blunting. This is a diagnostic label, not a fit gate.",
        "- A changing density alone is not evidence that plasticity controls the",
        "  resistance curve; the force/work and shielding channels are reported",
        "  separately for that reason.", "",
        "## Interpretation", "",
        "A barrier-only improvement in a dormant case is not evidence that the",
        "microstructure evolution has been identified. Such a candidate must be",
        "reported as an opening-controlled fit unless an unchanged-parameter state",
        "ablation demonstrates material feedback. Bulk hardening/storage should be",
        "tested as a separate model family, using the existing production kinetics",
        "and a qualified CT work/shielding mapping, rather than hidden in a fitted",
        "constant or shielding multiplier.", "",
        "See `state_evolution_metrics.csv` and `state_evolution_comparison.png`.", "",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(report))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_audit(args.output)


if __name__ == "__main__":
    main()
