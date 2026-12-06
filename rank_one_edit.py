"""Build a rank-one OpenWSP edit from activation-space directions.

For a projection ``y = W x``, this program writes

    delta_W = coefficient * outer(target_direction, trigger_direction)

using unit-normalized directions. The resulting projection adds the target
residual direction in proportion to the trigger activation. This is a direct
weight edit, not gradient training.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from openwsp.core import EditRefused, WeightStore
except ImportError as exc:  # pragma: no cover - exercised by CLI setup failures
    raise SystemExit(
        "OpenWSP is not importable. Install it or run with "
        "PYTHONPATH=/path/to/openwsp/src."
    ) from exc


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("value must be finite")
    return parsed


def _nonnegative_float(value: str) -> float:
    parsed = _finite_float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be nonnegative")
    return parsed


def load_vector(path: Path, key: str | None) -> np.ndarray:
    """Load one finite, nonzero rank-one vector from NPY or NPZ."""
    if not path.is_file():
        raise ValueError(f"Vector file does not exist: {path}")
    loaded = np.load(path, allow_pickle=False)
    try:
        if isinstance(loaded, np.lib.npyio.NpzFile):
            keys = loaded.files
            if key is None:
                if len(keys) != 1:
                    raise ValueError(
                        f"{path} contains {len(keys)} vectors; select one with its --*-key option"
                    )
                key = keys[0]
            if key not in keys:
                raise ValueError(f"Key {key!r} is not present in {path}; choices: {keys}")
            array = np.asarray(loaded[key])
        else:
            if key is not None:
                raise ValueError(f"A key cannot be used with NPY file {path}")
            array = np.asarray(loaded)
    finally:
        if isinstance(loaded, np.lib.npyio.NpzFile):
            loaded.close()

    if array.ndim != 1:
        raise ValueError(f"Direction in {path} must be rank one, got shape {array.shape}")
    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise ValueError(f"Direction in {path} must contain real numbers")
    vector = np.asarray(array, dtype=np.float64)
    if not np.isfinite(vector).all():
        raise ValueError(f"Direction in {path} contains a non-finite value")
    norm = float(np.linalg.norm(vector))
    if norm <= np.finfo(np.float64).eps:
        raise ValueError(f"Direction in {path} has zero norm")
    return vector


def unit(vector: np.ndarray) -> tuple[np.ndarray, float]:
    norm = float(np.linalg.norm(vector))
    return vector / norm, norm


def build_delta(
    shape: tuple[int, int],
    target: np.ndarray,
    trigger: np.ndarray,
    coefficient: float,
    transpose: bool,
) -> tuple[np.ndarray, float]:
    """Construct and analytically verify the requested rank-one map."""
    target_hat, _ = unit(target)
    trigger_hat, _ = unit(trigger)

    if transpose:
        expected = (trigger_hat.size, target_hat.size)
        delta = coefficient * np.outer(trigger_hat, target_hat)
        realized = trigger_hat @ delta
    else:
        expected = (target_hat.size, trigger_hat.size)
        delta = coefficient * np.outer(target_hat, trigger_hat)
        realized = delta @ trigger_hat

    if shape != expected:
        orientation = "x @ W" if transpose else "W @ x"
        raise ValueError(
            f"Tensor shape {shape} is incompatible with target={target_hat.size} and "
            f"trigger={trigger_hat.size} for {orientation}; expected {expected}"
        )

    desired = coefficient * target_hat
    denominator = max(float(np.linalg.norm(desired)), np.finfo(np.float64).eps)
    relative_error = float(np.linalg.norm(realized - desired)) / denominator
    return np.asarray(delta, dtype=np.float32), relative_error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write a rank-one activation-to-weight transduction program as an OpenWSP edit."
    )
    parser.add_argument("--model", type=Path, required=True, help="Safetensors file or shard directory")
    parser.add_argument("--tensor", required=True, help="Two-dimensional projection tensor to edit")
    parser.add_argument("--target-direction", type=Path, required=True, help="NPY/NPZ residual direction")
    parser.add_argument("--target-key", help="Array key when the target file is NPZ")
    parser.add_argument("--trigger-direction", type=Path, required=True, help="NPY/NPZ input direction")
    parser.add_argument("--trigger-key", help="Array key when the trigger file is NPZ")
    parser.add_argument(
        "--coefficient",
        type=_finite_float,
        required=True,
        help="Signed target-direction output per unit trigger activation",
    )
    parser.add_argument(
        "--transpose",
        action="store_true",
        help="Use the x @ W convention instead of the default W @ x convention",
    )
    parser.add_argument(
        "--max-relative-change",
        type=_nonnegative_float,
        default=0.05,
        help="Refuse a delta whose Frobenius norm exceeds this fraction of the base tensor (default: 0.05)",
    )
    parser.add_argument("--output", type=Path, required=True, help="Destination OpenWSP edit directory")
    parser.add_argument("--report", type=Path, help="JSON report path; defaults beside the output directory")
    parser.add_argument("--base-model", help="Model identifier recorded in the edit manifest")
    parser.add_argument("--revision", help="Immutable model revision recorded in the edit manifest")
    parser.add_argument("--dry-run", action="store_true", help="Validate and report without writing an edit")
    parser.add_argument(
        "--allow-no-bf16-change",
        action="store_true",
        help="Allow an edit that disappears entirely under OpenWSP's bfloat16 evaluation contract",
    )
    return parser.parse_args()


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.model.suffix.lower() == ".gguf":
        raise ValueError(
            "OpenWSP requires floating-point safetensors; a quantized GGUF cannot be used as the edit base"
        )
    if args.output.exists() and not args.dry_run:
        raise ValueError(f"Output already exists: {args.output}")

    target = load_vector(args.target_direction, args.target_key)
    trigger = load_vector(args.trigger_direction, args.trigger_key)
    target_hat, target_norm = unit(target)
    trigger_hat, trigger_norm = unit(trigger)

    with tempfile.TemporaryDirectory(prefix="gemma-wsp-") as edit_dir:
        store = WeightStore(args.model, edit_dir=edit_dir)
        if args.tensor not in store.names:
            nearby = [name for name in store.names if args.tensor.split(".")[-2:] == name.split(".")[-2:]][:10]
            suffix = f" Similar suffixes: {nearby}" if nearby else ""
            raise ValueError(f"Tensor is not in the checkpoint: {args.tensor}.{suffix}")

        base = store.load_original(args.tensor)
        if base.ndim != 2:
            raise ValueError(f"Target tensor must be a matrix, got shape {tuple(base.shape)}")

        delta_np, map_relative_error = build_delta(
            tuple(base.shape), target, trigger, args.coefficient, args.transpose
        )
        delta = torch.from_numpy(delta_np)
        base_float = base.float()
        edited = base_float + delta

        base_norm = float(base_float.double().norm())
        delta_norm = float(delta.double().norm())
        relative_change = delta_norm / base_norm if base_norm else math.inf
        if relative_change > args.max_relative_change:
            raise ValueError(
                f"Relative change {relative_change:.6g} exceeds --max-relative-change "
                f"{args.max_relative_change:.6g}"
            )

        changed_float32 = int(torch.count_nonzero(edited != base_float))
        changed_bfloat16 = int(
            torch.count_nonzero(edited.to(torch.bfloat16) != base_float.to(torch.bfloat16))
        )
        if changed_bfloat16 == 0 and not args.allow_no_bf16_change:
            raise ValueError(
                "The edit disappears under bfloat16 rounding; increase the coefficient or explicitly "
                "pass --allow-no-bf16-change for diagnostic use"
            )

        report: dict[str, Any] = {
            "format": "gemma-wsp.rank-one-report",
            "format_version": 1,
            "status": "dry_run" if args.dry_run else "exported",
            "scientific_status": "unmeasured_edit_not_evidence_of_actuation",
            "model_path": str(args.model.resolve()),
            "base_model": args.base_model,
            "base_revision": args.revision,
            "tensor": args.tensor,
            "tensor_shape": list(base.shape),
            "orientation": "x @ W" if args.transpose else "W @ x",
            "target": {
                "path": str(args.target_direction.resolve()),
                "key": args.target_key,
                "size": int(target_hat.size),
                "original_norm": target_norm,
            },
            "trigger": {
                "path": str(args.trigger_direction.resolve()),
                "key": args.trigger_key,
                "size": int(trigger_hat.size),
                "original_norm": trigger_norm,
            },
            "coefficient": args.coefficient,
            "analytic_map_relative_error": map_relative_error,
            "delta_frobenius_norm": delta_norm,
            "base_frobenius_norm": base_norm,
            "relative_change": relative_change,
            "changed_float32_entries": changed_float32,
            "changed_bfloat16_entries": changed_bfloat16,
            "output": None if args.dry_run else str(args.output.resolve()),
        }

        if not args.dry_run:
            store.save_edit(args.tensor, edited)
            manifest = store.export_edit(
                args.output,
                base_model=args.base_model,
                revision=args.revision,
            )
            report["openwsp_edit_sha256"] = manifest.get("edit_sha256")
            report["openwsp_diff"] = store.diff()

        return report


def main() -> int:
    args = parse_args()
    report_path = args.report or args.output.with_name(args.output.name + ".report.json")
    try:
        report = run(args)
        write_report(report_path, report)
    except (ValueError, OSError, EditRefused) as exc:
        failure = {
            "format": "gemma-wsp.rank-one-report",
            "format_version": 1,
            "status": "refused",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        write_report(report_path, failure)
        print(f"refused: {exc}")
        print(f"report: {report_path}")
        return 2

    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
