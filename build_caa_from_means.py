"""Build normalized CAA directions from batch residual-mean extractions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator else 0.0


def effect_size(high: np.ndarray, low: np.ndarray) -> float:
    high_var = float(high.var(ddof=1))
    low_var = float(low.var(ddof=1))
    pooled = np.sqrt(((high.size - 1) * high_var + (low.size - 1) * low_var) / (high.size + low.size - 2))
    return float((high.mean() - low.mean()) / pooled) if pooled else 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build CAA directions from extracted residual means")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--trait", default="neuroticism")
    parser.add_argument("--compare-directions", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    prompts = manifest.get("prompts") or manifest.get("batch") or manifest.get("items")
    if not isinstance(prompts, list):
        raise SystemExit("manifest does not contain a prompt list")
    ids = [item.get("id") for item in prompts]
    if not all(isinstance(item, str) for item in ids):
        raise SystemExit("manifest prompt IDs are missing")
    high_indices = [index for index, item in enumerate(ids) if "-high-" in item]
    low_indices = [index for index, item in enumerate(ids) if "-low-" in item]
    if not high_indices or len(high_indices) != len(low_indices):
        raise SystemExit("expected equal nonempty high and low prompt groups")

    comparison: dict[str, np.ndarray] = {}
    if args.compare_directions:
        loaded = np.load(args.compare_directions, allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            try:
                comparison = {key: np.asarray(loaded[key], dtype=np.float32) for key in loaded.files}
            finally:
                loaded.close()
        else:
            comparison = {args.compare_directions.stem: np.asarray(loaded, dtype=np.float32)}

    arrays: dict[str, np.ndarray[Any, Any]] = {}
    layer_reports: dict[str, Any] = {}
    directions: dict[str, np.ndarray] = {}
    for layer in manifest.get("layers", []):
        file_name = layer.get("file")
        requested_layer = layer.get("requested_layer")
        if not isinstance(file_name, str) or not isinstance(requested_layer, int):
            raise SystemExit("manifest layer entry is malformed")
        values = np.load(args.manifest.parent / file_name, allow_pickle=False)
        if values.ndim != 2 or values.shape[0] != len(ids) or not np.isfinite(values).all():
            raise SystemExit(f"invalid activation array {file_name}: {values.shape}")
        high = values[high_indices]
        low = values[low_indices]
        high_mean = high.mean(axis=0, dtype=np.float64).astype(np.float32)
        low_mean = low.mean(axis=0, dtype=np.float64).astype(np.float32)
        raw_direction = high_mean - low_mean
        raw_norm = float(np.linalg.norm(raw_direction))
        if raw_norm == 0:
            raise SystemExit(f"zero direction at layer {requested_layer}")
        direction = np.ascontiguousarray(raw_direction / raw_norm, dtype=np.float32)
        high_scores = high @ direction
        low_scores = low @ direction
        key = f"{args.trait}_{requested_layer}"
        directions[key] = direction
        arrays[key] = direction
        arrays[f"{key}_high_mean"] = high_mean
        arrays[f"{key}_low_mean"] = low_mean
        layer_reports[str(requested_layer)] = {
            "source_file": file_name,
            "n_high": len(high_indices),
            "n_low": len(low_indices),
            "raw_direction_norm": raw_norm,
            "high_projection_mean": float(high_scores.mean()),
            "low_projection_mean": float(low_scores.mean()),
            "projection_gap": float(high_scores.mean() - low_scores.mean()),
            "cohens_d": effect_size(high_scores, low_scores),
            "comparison_cosines": {
                name: cosine(direction, other)
                for name, other in comparison.items()
                if other.shape == direction.shape
            },
        }

    cross_layer = {}
    names = list(directions)
    for index, left_name in enumerate(names):
        for right_name in names[index + 1 :]:
            cross_layer[f"{left_name}__{right_name}"] = cosine(
                directions[left_name], directions[right_name]
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **arrays)
    report = {
        "format": "gemma-wsp.caa-directions",
        "format_version": 1,
        "manifest": str(args.manifest.resolve()),
        "trait": args.trait,
        "layers": layer_reports,
        "cross_layer_cosines": cross_layer,
        "output": str(args.output.resolve()),
        "selection_note": "Directions were estimated on the same contrast texts used for projection diagnostics; use separate prompts for confirmation.",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
