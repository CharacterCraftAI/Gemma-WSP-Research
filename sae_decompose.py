"""Decompose a residual direction through an E4B SAE decoder dictionary."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_vector(path: Path, key: str | None) -> np.ndarray:
    loaded = np.load(path, allow_pickle=False)
    try:
        if isinstance(loaded, np.lib.npyio.NpzFile):
            if key is None:
                if len(loaded.files) != 1:
                    raise ValueError("select an NPZ array with --direction-key")
                key = loaded.files[0]
            if key not in loaded.files:
                raise ValueError(f"key {key!r} not found; choices: {loaded.files}")
            value = np.asarray(loaded[key], dtype=np.float32)
        else:
            if key is not None:
                raise ValueError("--direction-key is only valid for NPZ input")
            value = np.asarray(loaded, dtype=np.float32)
    finally:
        if isinstance(loaded, np.lib.npyio.NpzFile):
            loaded.close()
    if value.ndim != 1 or not np.isfinite(value).all():
        raise ValueError("direction must be a finite rank-one array")
    norm = float(np.linalg.norm(value))
    if norm == 0:
        raise ValueError("direction has zero norm")
    return np.ascontiguousarray(value / norm, dtype=np.float32)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator else 0.0


def parse_ks(value: str) -> list[int]:
    result = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not result or result[0] <= 0:
        raise argparse.ArgumentTypeError("ks must contain positive integers")
    return result


def hypergeometric_tail(observed: int, population: int, successes: int, draws: int) -> float:
    """Return P[X >= observed] for a hypergeometric random variable."""
    upper = min(successes, draws)
    lower = max(observed, 0, draws - (population - successes))
    if lower > upper:
        return 0.0
    denominator = math.lgamma(population + 1) - math.lgamma(draws + 1) - math.lgamma(population - draws + 1)
    probabilities = []
    for count in range(lower, upper + 1):
        log_probability = (
            math.lgamma(successes + 1)
            - math.lgamma(count + 1)
            - math.lgamma(successes - count + 1)
            + math.lgamma(population - successes + 1)
            - math.lgamma(draws - count + 1)
            - math.lgamma(population - successes - draws + count + 1)
            - denominator
        )
        probabilities.append(math.exp(log_probability))
    return min(1.0, math.fsum(probabilities))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build sparse SAE reconstructions of a causal direction")
    parser.add_argument("--sae", type=Path, required=True, help="SAE weights safetensors")
    parser.add_argument("--direction", type=Path, required=True, help="Direction NPY/NPZ")
    parser.add_argument("--direction-key", help="NPZ direction key")
    parser.add_argument("--ks", type=parse_ks, default=parse_ks("8,32,128"))
    parser.add_argument(
        "--matryoshka-prefixes",
        type=parse_ks,
        default=parse_ks("2048,16384"),
        help="Feature-index prefixes tested for enrichment",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output NPZ with sparse reconstructions")
    parser.add_argument("--report", type=Path, required=True, help="Output JSON report")
    parser.add_argument("--top-n", type=int, default=32)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.sae.is_file() or not args.direction.is_file():
        raise SystemExit("SAE and direction files must exist")
    if args.top_n <= 0:
        raise SystemExit("--top-n must be positive")

    direction = load_vector(args.direction, args.direction_key)
    with safe_open(args.sae, framework="np") as handle:
        tensor_names = handle.keys()
        if "W_dec" not in tensor_names:
            raise SystemExit("SAE has no W_dec tensor")
        decoder = np.asarray(handle.get_tensor("W_dec"), dtype=np.float32)
    if decoder.ndim != 2 or decoder.shape[1] != direction.size:
        raise SystemExit(f"decoder shape {decoder.shape} is incompatible with direction {direction.shape}")

    row_norms = np.linalg.norm(decoder, axis=1)
    normalized_projection = (decoder @ direction) / np.maximum(row_norms, 1e-12)
    ranking = np.argsort(np.abs(normalized_projection))[::-1]

    arrays: dict[str, np.ndarray[Any, Any]] = {"dense": direction}
    reconstructions: dict[str, Any] = {}
    for k in args.ks:
        if k > decoder.shape[0]:
            raise SystemExit(f"k={k} exceeds SAE width {decoder.shape[0]}")
        indices = ranking[:k]
        basis = decoder[indices].T
        coefficients, residuals, rank, singular_values = np.linalg.lstsq(
            basis.astype(np.float64), direction.astype(np.float64), rcond=None
        )
        reconstruction = np.asarray(basis @ coefficients, dtype=np.float32)
        reconstruction_norm = float(np.linalg.norm(reconstruction))
        unit_reconstruction = reconstruction / reconstruction_norm if reconstruction_norm else reconstruction
        arrays[f"k{k}_indices"] = indices.astype(np.int64)
        arrays[f"k{k}_coefficients"] = coefficients.astype(np.float32)
        arrays[f"k{k}_reconstruction"] = reconstruction
        arrays[f"k{k}_unit"] = np.asarray(unit_reconstruction, dtype=np.float32)
        reconstructions[str(k)] = {
            "cosine": cosine(direction, reconstruction),
            "reconstruction_norm": reconstruction_norm,
            "least_squares_rank": int(rank),
            "least_squares_residual_sum": float(residuals.sum()) if residuals.size else 0.0,
            "smallest_singular_value": float(singular_values[-1]),
            "indices": indices.tolist(),
            "coefficients": coefficients.tolist(),
        }

    prefix_enrichment: dict[str, Any] = {}
    for prefix in args.matryoshka_prefixes:
        if prefix > decoder.shape[0]:
            raise SystemExit(f"Matryoshka prefix {prefix} exceeds SAE width {decoder.shape[0]}")
        rows = {}
        for k in args.ks:
            indices = ranking[:k]
            observed = int(np.count_nonzero(indices < prefix))
            expected = k * prefix / decoder.shape[0]
            rows[str(k)] = {
                "observed": observed,
                "expected": expected,
                "enrichment": observed / expected if expected else None,
                "hypergeometric_tail_p": hypergeometric_tail(
                    observed, decoder.shape[0], prefix, k
                ),
            }
        prefix_enrichment[str(prefix)] = rows

    top_count = min(args.top_n, decoder.shape[0])
    top_features = [
        {
            "feature": int(index),
            "cosine": float(normalized_projection[index]),
            "decoder_norm": float(row_norms[index]),
        }
        for index in ranking[:top_count]
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **arrays)
    report = {
        "format": "gemma-wsp.sae-direction-decomposition",
        "format_version": 1,
        "sae": {
            "path": str(args.sae.resolve()),
            "sha256": sha256_file(args.sae),
            "decoder_shape": list(decoder.shape),
            "decoder_norm_min": float(row_norms.min()),
            "decoder_norm_median": float(np.median(row_norms)),
            "decoder_norm_max": float(row_norms.max()),
        },
        "direction": {
            "path": str(args.direction.resolve()),
            "key": args.direction_key,
            "size": int(direction.size),
        },
        "top_features": top_features,
        "reconstructions": reconstructions,
        "matryoshka_prefix_enrichment": prefix_enrichment,
        "output": str(args.output.resolve()),
        "caveat": "Adjacent-layer exploratory decomposition; rebuild the causal direction at the SAE hook layer for confirmatory use.",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
