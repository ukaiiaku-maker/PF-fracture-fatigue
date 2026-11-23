#!/usr/bin/env python3
"""Load the literature targets without importing Ast-specific data assumptions."""
from collections import Counter
import csv
import json
from pathlib import Path

ROOT = (Path(__file__).resolve().parents[2] / 'runs/literature_ct_v1_20261109'
        / 'input/Fracture_Fit_Starter_20261109')


def read_targets(condition_id=None, include_screened_out=False, root=None):
    with ((Path(root) if root is not None else ROOT) / "data/fit_targets_SI.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    result = []
    for r in rows:
        r["default_include"] = r["default_include"].lower() == "true"
        if condition_id is not None and r["condition_id"] != condition_id:
            continue
        if not include_screened_out and not r["default_include"]:
            continue
        for key in ("temperature_K", "crack_extension_m", "value_SI", "digitization_halfwidth_x_m", "digitization_halfwidth_y_SI"):
            r[key] = float(r[key])
        result.append(r)
    return result


def spacing_weights(rows):
    """Normalized extension-interval weights; duplicate x values share a cell.

    Apply separately per plotted trace, then give each trace equal condition
    weight. These are sampling weights, not inverse experimental variances.
    Onset-only repeated-x rows need their separately documented onset treatment.
    """
    if not rows:
        return []
    xs = [float(r["crack_extension_m"]) for r in rows]
    unique = sorted(set(xs))
    if len(unique) == 1:
        return [1 / len(xs)] * len(xs)
    edges = [unique[0]] + [(a+b)/2 for a, b in zip(unique, unique[1:])] + [unique[-1]]
    widths = {x: edges[i+1] - edges[i] for i, x in enumerate(unique)}
    repeats = Counter(xs)
    norm = unique[-1] - unique[0]
    return [widths[x] / repeats[x] / norm for x in xs]


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT,
        help='bulk starter-package directory containing data/ (not an Ast data directory)')
    args=parser.parse_args()
    all_rows = read_targets(include_screened_out=True,root=args.root)
    selected = read_targets(root=args.root)
    print(json.dumps({
        "all_identifiable_marker_rows": len(all_rows),
        "default_selected_rows": len(selected),
        "conditions": dict(Counter(r["condition_id"] for r in selected)),
        "units": sorted({r["observable"] + ": " + r["SI_unit"] for r in selected}),
        "note": "Selection is a digitization/declared-screen mask, not certification of physical-model applicability.",
    }, indent=2))
