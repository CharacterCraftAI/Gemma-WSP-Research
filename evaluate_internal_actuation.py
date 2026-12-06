"""Measure how edits change the high-low separation along a fixed direction.

Inputs are batch-mean residual arrays from p4_residual_extract (rows 0..n-1 are
high-class texts, rows n..2n-1 are low-class texts). For each edited arm the
script reports the increase in the projection gap over the control, with a
paired bootstrap that resamples texts independently within each class.
Arms are processed in the order given and share one random generator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", type=Path, required=True, help="NPZ with the direction")
    parser.add_argument("--direction-key", required=True)
    parser.add_argument("--control", type=Path, required=True, help="Control activations .npy")
    parser.add_argument("--arm", action="append", required=True, metavar="NAME=PATH.npy")
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    n = args.per_class
    rng = np.random.default_rng(args.seed)
    direction = np.load(args.direction)[args.direction_key]
    control = np.load(args.control) @ direction
    if control.shape[0] != 2 * n:
        raise SystemExit(f"expected {2 * n} rows, got {control.shape[0]}")
    gap = float(control[:n].mean() - control[n:].mean())
    pooled = np.sqrt((control[:n].var(ddof=1) + control[n:].var(ddof=1)) / 2)
    out: dict = {
        "direction": f"{args.direction}::{args.direction_key}",
        "bootstrap": {"samples": args.bootstrap, "seed": args.seed},
        "control_gap": gap,
        "control_cohens_d": float(gap / pooled),
        "arms": {},
    }
    for spec in args.arm:
        name, _, path = spec.partition("=")
        edited = np.load(path) @ direction
        d_high, d_low = edited[:n] - control[:n], edited[n:] - control[n:]
        increase = float(d_high.mean() - d_low.mean())
        boots = np.array([
            d_high[rng.integers(0, n, n)].mean() - d_low[rng.integers(0, n, n)].mean()
            for _ in range(args.bootstrap)
        ])
        lo, hi = (float(x) for x in np.quantile(boots, [0.025, 0.975]))
        out["arms"][name] = {
            "gap_increase": increase,
            "relative_increase": increase / gap,
            "gap_increase_ci95": [lo, hi],
            "relative_ci95": [lo / gap, hi / gap],
            "high_shift": float(d_high.mean()),
            "low_shift": float(d_low.mean()),
            "positive_bootstrap_fraction": float((boots > 0).mean()),
        }
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
