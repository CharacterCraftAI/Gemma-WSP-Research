"""Apply a selective weight-space program to one quantized GGUF tensor.

The editor dequantizes one projection, applies either a directional-gain or an
explicit rank-one update, requantizes that tensor with llama.cpp's native ggml
implementation, and copies all other tensor payloads unchanged.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import sys
import tempfile
from math import prod
from pathlib import Path
from typing import Any

import numpy as np

try:
    import gguf
except ImportError as exc:
    raise SystemExit(
        "The llama.cpp gguf Python package is required. Add llama.cpp/gguf-py to "
        "PYTHONPATH and install numpy plus pyyaml."
    ) from exc

C_FLOAT_P = ctypes.POINTER(ctypes.c_float)
VIRTUAL_FIELDS = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"}


def finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("value must be finite")
    return parsed


def positive_float(value: str) -> float:
    parsed = finite_float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def unit_interval_float(value: str) -> float:
    parsed = positive_float(value)
    if parsed > 1:
        raise argparse.ArgumentTypeError("value must be at most 1")
    return parsed


def positive_int_pair(value: str) -> tuple[int, int]:
    parts = value.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("value must be ROWS,COLUMNS")
    try:
        parsed = tuple(int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must contain integers") from exc
    if any(item <= 0 for item in parsed):
        raise argparse.ArgumentTypeError("both dimensions must be positive")
    return parsed


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_vector(path: Path, key: str | None) -> np.ndarray:
    if not path.is_file():
        raise ValueError(f"Vector file does not exist: {path}")
    loaded = np.load(path, allow_pickle=False)
    try:
        if isinstance(loaded, np.lib.npyio.NpzFile):
            keys = loaded.files
            if key is None:
                if len(keys) != 1:
                    raise ValueError(f"{path} contains {len(keys)} arrays; select one with --target-key")
                key = keys[0]
            if key not in keys:
                raise ValueError(f"Key {key!r} not found in {path}; choices: {keys}")
            array = np.asarray(loaded[key])
        else:
            if key is not None:
                raise ValueError("--target-key/--trigger-key can only be used with an NPZ file")
            array = np.asarray(loaded)
    finally:
        if isinstance(loaded, np.lib.npyio.NpzFile):
            loaded.close()

    if array.ndim != 1 or np.iscomplexobj(array) or not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"Direction must be a real rank-one array, got shape={array.shape}, dtype={array.dtype}")
    result = np.ascontiguousarray(array, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Direction contains non-finite values")
    norm = float(np.linalg.norm(result))
    if norm <= np.finfo(np.float32).eps:
        raise ValueError("Direction has zero norm")
    return result / norm


def squared_norm(array: np.ndarray) -> float:
    return float(np.sum(array * array, dtype=np.float64))


def dot(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sum(left * right, dtype=np.float64))


def array_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float | None]:
    diff = candidate - reference
    ref_sq = squared_norm(reference)
    diff_sq = squared_norm(diff)
    return {
        "reference_norm": math.sqrt(ref_sq),
        "difference_norm": math.sqrt(diff_sq),
        "relative_difference": math.sqrt(diff_sq / ref_sq) if ref_sq else None,
        "rmse": math.sqrt(diff_sq / diff.size),
        "max_abs_difference": float(np.max(np.abs(diff))),
    }


def effect_metrics(intended: np.ndarray, effective: np.ndarray) -> dict[str, float | None]:
    intended_sq = squared_norm(intended)
    effective_sq = squared_norm(effective)
    if intended_sq == 0:
        return {
            "intended_norm": 0.0,
            "effective_norm": math.sqrt(effective_sq),
            "cosine": None,
            "projection_scale": None,
            "orthogonal_noise_norm": math.sqrt(effective_sq),
            "error_norm": math.sqrt(effective_sq),
            "error_relative_to_intended": None,
        }
    cross = dot(intended, effective)
    projection_scale = cross / intended_sq
    projected_sq = projection_scale * projection_scale * intended_sq
    orthogonal_sq = max(0.0, effective_sq - projected_sq)
    error_sq = squared_norm(effective - intended)
    return {
        "intended_norm": math.sqrt(intended_sq),
        "effective_norm": math.sqrt(effective_sq),
        "cosine": cross / math.sqrt(intended_sq * effective_sq) if effective_sq else 0.0,
        "projection_scale": projection_scale,
        "orthogonal_noise_norm": math.sqrt(orthogonal_sq),
        "error_norm": math.sqrt(error_sq),
        "error_relative_to_intended": math.sqrt(error_sq / intended_sq),
    }


class NativeQuantizer:
    def __init__(self, library: Path):
        if not library.is_file():
            raise ValueError(f"libggml does not exist: {library}")
        self.library_path = library.resolve()
        self.lib = ctypes.CDLL(str(self.library_path))
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.lib.ggml_quantize_chunk.argtypes = (
            ctypes.c_int,
            C_FLOAT_P,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            C_FLOAT_P,
        )
        self.lib.ggml_quantize_requires_imatrix.restype = ctypes.c_bool
        self.lib.ggml_quantize_requires_imatrix.argtypes = (ctypes.c_int,)

    def quantize(self, data: np.ndarray, qtype: gguf.GGMLQuantizationType) -> np.ndarray:
        source = np.ascontiguousarray(data, dtype=np.float32)
        if source.ndim < 1:
            raise ValueError("Cannot quantize a scalar tensor")
        if self.lib.ggml_quantize_requires_imatrix(qtype.value):
            raise ValueError(f"{qtype.name} requires an importance matrix; this editor will not invent one")
        output_shape = gguf.quant_shape_to_byte_shape(source.shape, qtype)
        output = np.empty(output_shape, dtype=np.uint8, order="C")
        written = self.lib.ggml_quantize_chunk(
            qtype.value,
            source.ctypes.data_as(C_FLOAT_P),
            output.ctypes.data_as(ctypes.c_void_p),
            0,
            prod(source.shape[:-1]) if source.ndim > 1 else 1,
            source.shape[-1],
            ctypes.cast(0, C_FLOAT_P),
        )
        if written != output.nbytes:
            raise RuntimeError(f"ggml wrote {written} bytes; expected {output.nbytes}")
        return output


def fixed_q4_k_quantize(original: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Choose Q4_K codes nearest to target while preserving each original codebook.

    Keeping d, dmin, scales, and minima fixed guarantees an identity edit is
    byte-identical and confines changes to the four-bit value codes.
    """
    qtype = gguf.GGMLQuantizationType.Q4_K
    expected_shape = gguf.quant_shape_from_byte_shape(original.shape, qtype)
    if tuple(target.shape) != tuple(expected_shape):
        raise ValueError(f"Q4_K target shape {target.shape} does not match {expected_shape}")

    encoded = np.ascontiguousarray(original, dtype=np.uint8)
    blocks = encoded.reshape((-1, 144))
    target_groups = np.ascontiguousarray(target, dtype=np.float32).reshape((-1, 8, 32))
    if blocks.shape[0] != target_groups.shape[0]:
        raise ValueError("Q4_K block count does not match target tensor")

    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    dmin = blocks[:, 2:4].copy().view(np.float16).astype(np.float32)
    packed_scales = blocks[:, 4:16].reshape((-1, 3, 4))
    scale_low, min_low, high_bits = np.split(packed_scales, 3, axis=1)
    scales = np.concatenate(
        [scale_low & 0x3F, (high_bits & 0x0F) | ((scale_low >> 2) & 0x30)], axis=2
    ).reshape((-1, 8))
    minima = np.concatenate(
        [min_low & 0x3F, (high_bits >> 4) | ((min_low >> 2) & 0x30)], axis=2
    ).reshape((-1, 8))

    packed_codes = blocks[:, 16:].reshape((-1, 4, 32))
    old_codes = np.stack([packed_codes & 0x0F, packed_codes >> 4], axis=2).reshape((-1, 8, 32))
    steps = (d * scales.astype(np.float32)).reshape((-1, 8, 1))
    offsets = (dmin * minima.astype(np.float32)).reshape((-1, 8, 1))

    code_values = old_codes.astype(np.float32)
    np.divide(target_groups + offsets, steps, out=code_values, where=steps != 0)
    new_codes = np.clip(np.rint(code_values), 0, 15).astype(np.uint8)
    new_codes = np.where(steps != 0, new_codes, old_codes)
    code_pairs = new_codes.reshape((-1, 4, 2, 32))
    repacked_codes = code_pairs[:, :, 0, :] | (code_pairs[:, :, 1, :] << np.uint8(4))

    result = blocks.copy()
    result[:, 16:] = repacked_codes.reshape((-1, 128))
    return result.reshape(encoded.shape)


def copy_metadata(reader: gguf.GGUFReader, writer: gguf.GGUFWriter) -> None:
    writer.data_alignment = int(reader.alignment)
    for name, field in reader.fields.items():
        if name in VIRTUAL_FIELDS or name == gguf.Keys.General.ARCHITECTURE:
            continue
        if not field.types:
            raise ValueError(f"Metadata field has no type: {name}")
        value_type = field.types[0]
        subtype = field.types[-1] if value_type == gguf.GGUFValueType.ARRAY else None
        value = field.contents()
        if value_type == gguf.GGUFValueType.ARRAY and len(value) == 0:
            raise ValueError(f"Cannot safely rewrite empty metadata array: {name}")
        writer.add_key_value(name, value, value_type, sub_type=subtype)


def semantic_metadata(reader: gguf.GGUFReader) -> dict[str, tuple[tuple[str, ...], Any]]:
    result: dict[str, tuple[tuple[str, ...], Any]] = {}
    for name, field in reader.fields.items():
        if name in VIRTUAL_FIELDS:
            continue
        result[name] = (tuple(item.name for item in field.types), field.contents())
    return result


def validate_rewrite(
    source: gguf.GGUFReader,
    candidate_path: Path,
    edited_name: str,
    expected_edited_payload: np.ndarray,
    expected_edited_type: gguf.GGMLQuantizationType,
) -> dict[str, Any]:
    candidate = gguf.GGUFReader(candidate_path, "r")
    if candidate.byte_order != source.byte_order:
        raise ValueError("Output byte order differs from input")
    if int(candidate.alignment) != int(source.alignment):
        raise ValueError("Output alignment differs from input")
    if semantic_metadata(candidate) != semantic_metadata(source):
        raise ValueError("Output metadata differs semantically from input")
    if len(candidate.tensors) != len(source.tensors):
        raise ValueError("Output tensor count differs from input")

    unchanged_bytes = 0
    unchanged_tensors = 0
    for original, rewritten in zip(source.tensors, candidate.tensors, strict=True):
        if original.name != rewritten.name:
            raise ValueError(f"Tensor order/name mismatch: {original.name} != {rewritten.name}")
        if not np.array_equal(original.shape, rewritten.shape):
            raise ValueError(f"Tensor shape mismatch for {original.name}")
        if original.name == edited_name:
            if rewritten.tensor_type != expected_edited_type:
                raise ValueError(
                    f"Edited tensor type mismatch: {rewritten.tensor_type.name} != {expected_edited_type.name}"
                )
            if rewritten.n_bytes != expected_edited_payload.nbytes:
                raise ValueError("Edited tensor byte-size does not match its payload")
            if not np.array_equal(rewritten.data, expected_edited_payload):
                raise ValueError("Edited tensor payload does not match the requested update")
        else:
            if original.tensor_type != rewritten.tensor_type:
                raise ValueError(f"Tensor type mismatch for {original.name}")
            if original.n_bytes != rewritten.n_bytes:
                raise ValueError(f"Tensor byte-size mismatch for {original.name}")
            if not np.array_equal(original.data, rewritten.data):
                raise ValueError(f"Unchanged tensor payload changed: {original.name}")
            unchanged_bytes += original.n_bytes
            unchanged_tensors += 1

    return {
        "unchanged_tensor_count": unchanged_tensors,
        "unchanged_payload_bytes_verified": unchanged_bytes,
        "edited_payload_verified": True,
        "metadata_semantically_equal": True,
        "tensor_order_equal": True,
    }


def write_rewrite(
    source: gguf.GGUFReader,
    destination: Path,
    edited_name: str,
    edited_payload: np.ndarray,
    edited_type: gguf.GGMLQuantizationType,
) -> dict[str, Any]:
    architecture_field = source.get_field(gguf.Keys.General.ARCHITECTURE)
    if architecture_field is None:
        raise ValueError("GGUF has no general.architecture field")
    architecture = architecture_field.contents()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)
    temporary.unlink()

    writer = gguf.GGUFWriter(temporary, arch=architecture, endianess=source.endianess)
    try:
        copy_metadata(source, writer)
        for tensor in source.tensors:
            is_edited = tensor.name == edited_name
            payload = edited_payload if is_edited else tensor.data
            payload_type = edited_type if is_edited else tensor.tensor_type
            writer.add_tensor(
                tensor.name,
                payload,
                raw_dtype=payload_type,
                tensor_endianess=source.endianess,
            )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=False)
        writer.close()
        validation = validate_rewrite(
            source, temporary, edited_name, edited_payload, edited_type
        )
        os.replace(temporary, destination)
        return validation
    except Exception:
        writer.close()
        temporary.unlink(missing_ok=True)
        raise


def rewire_bipartite_support(
    selected_indices: np.ndarray,
    n_rows: int,
    n_columns: int,
    generator: np.random.Generator,
) -> tuple[np.ndarray, dict[str, int]]:
    """Apply one successful degree-preserving double-edge swap per edge."""
    rows = np.asarray(selected_indices // n_columns, dtype=np.int64).copy()
    columns = np.asarray(selected_indices % n_columns, dtype=np.int64).copy()
    edge_set = {int(value) for value in selected_indices}
    target_swaps = int(selected_indices.size)
    successful = 0
    attempts = 0
    max_attempts = target_swaps * 10
    while successful < target_swaps and attempts < max_attempts:
        attempts += 1
        first = int(generator.integers(0, selected_indices.size))
        second = int(generator.integers(0, selected_indices.size))
        if first == second:
            continue
        row_first, row_second = int(rows[first]), int(rows[second])
        column_first, column_second = int(columns[first]), int(columns[second])
        if row_first == row_second or column_first == column_second:
            continue
        old_first = row_first * n_columns + column_first
        old_second = row_second * n_columns + column_second
        new_first = row_first * n_columns + column_second
        new_second = row_second * n_columns + column_first
        if new_first in edge_set or new_second in edge_set:
            continue
        edge_set.remove(old_first)
        edge_set.remove(old_second)
        edge_set.add(new_first)
        edge_set.add(new_second)
        columns[first], columns[second] = column_second, column_first
        successful += 1
    if successful != target_swaps:
        raise RuntimeError(
            f"Degree rewiring completed {successful} of {target_swaps} required swaps "
            f"after {attempts} attempts"
        )
    rewired = rows * n_columns + columns
    return rewired, {
        "target_successful_swaps": target_swaps,
        "successful_swaps": successful,
        "attempted_swaps": attempts,
    }


def factor_stratified_support(
    dense_delta: np.ndarray,
    top_indices: np.ndarray,
    n_strata: int,
    generator: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Relocate support while preserving row/column energy-stratum counts."""
    n_rows, n_columns = dense_delta.shape
    if n_strata > min(n_rows, n_columns):
        raise ValueError("Mask strata exceed a tensor dimension")
    row_energy = np.sum(dense_delta * dense_delta, axis=1, dtype=np.float64)
    column_energy = np.sum(dense_delta * dense_delta, axis=0, dtype=np.float64)

    def rank_strata(energy: np.ndarray) -> np.ndarray:
        order = np.argsort(energy, kind="stable")
        result = np.empty(energy.size, dtype=np.int64)
        result[order] = np.minimum(
            np.arange(energy.size, dtype=np.int64) * n_strata // energy.size,
            n_strata - 1,
        )
        return result

    row_strata = rank_strata(row_energy)
    column_strata = rank_strata(column_energy)
    top_rows = top_indices // n_columns
    top_columns = top_indices % n_columns
    top_cells = row_strata[top_rows] * n_strata + column_strata[top_columns]
    cell_counts = np.bincount(top_cells, minlength=n_strata * n_strata).reshape(
        n_strata, n_strata
    )
    row_groups = [np.flatnonzero(row_strata == index) for index in range(n_strata)]
    column_groups = [
        np.flatnonzero(column_strata == index) for index in range(n_strata)
    ]
    pieces = []
    for row_stratum in range(n_strata):
        rows = row_groups[row_stratum]
        for column_stratum in range(n_strata):
            count = int(cell_counts[row_stratum, column_stratum])
            if count == 0:
                continue
            columns = column_groups[column_stratum]
            cell_size = int(rows.size * columns.size)
            if count > cell_size:
                raise RuntimeError("Stratified support count exceeds cell capacity")
            offsets = generator.choice(cell_size, size=count, replace=False)
            chosen_rows = rows[offsets // columns.size]
            chosen_columns = columns[offsets % columns.size]
            pieces.append(chosen_rows * n_columns + chosen_columns)
    selected = np.concatenate(pieces).astype(np.int64, copy=False)
    if selected.size != top_indices.size or np.unique(selected).size != selected.size:
        raise RuntimeError("Factor-stratified support did not preserve unique support size")
    return selected, {
        "n_strata": n_strata,
        "support_counts_by_row_column_stratum": cell_counts.tolist(),
    }


def value_multiset_sha256(values: np.ndarray, absolute: bool = False) -> str:
    normalized = np.abs(values) if absolute else values
    ordered = np.sort(np.ascontiguousarray(normalized, dtype=np.float32))
    return hashlib.sha256(ordered.tobytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Selectively edit and requantize one projection in a GGUF checkpoint."
    )
    parser.add_argument("--input", type=Path, required=True, help="Source GGUF")
    parser.add_argument("--output", type=Path, required=True, help="New GGUF; source is never overwritten")
    parser.add_argument("--tensor", required=True, help="GGUF tensor name, such as blk.20.ffn_down.weight")
    parser.add_argument("--target-direction", type=Path, required=True, help="Residual direction NPY/NPZ")
    parser.add_argument("--target-key", help="NPZ key for the target direction")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--gain",
        type=finite_float,
        help="Multiply the selected output direction already present in W by this factor",
    )
    mode.add_argument(
        "--coefficient",
        type=finite_float,
        help="Add coefficient * outer(target, trigger); requires --trigger-direction",
    )
    parser.add_argument("--trigger-direction", type=Path, help="Projection-input NPY/NPZ direction")
    parser.add_argument("--trigger-key", help="NPZ key for the trigger direction")
    parser.add_argument(
        "--requantization",
        choices=("auto", "promote-f32", "fixed-q4-k", "native"),
        default="auto",
        help="Promote the edited tensor to F32, preserve Q4_K codebooks, or use native requantization",
    )
    parser.add_argument(
        "--libggml",
        type=Path,
        default=Path("vendor/llama.cpp/build/bin/libggml.so"),
        help="Native libggml built from the vendored llama.cpp checkout",
    )
    parser.add_argument(
        "--delta-mask-fraction",
        "--delta-top-fraction",
        dest="delta_mask_fraction",
        type=unit_interval_float,
        default=1.0,
        help="Keep this fraction of intended delta entries (default: 1.0)",
    )
    parser.add_argument(
        "--delta-mask-selection",
        choices=("top", "bottom", "random", "row", "column", "block", "cartesian"),
        default="top",
        help="Select retained delta entries globally or by structured regions",
    )
    parser.add_argument(
        "--delta-mask-seed",
        type=int,
        help="Required deterministic seed for random selection or stochastic transform",
    )
    parser.add_argument(
        "--delta-mask-transform",
        choices=(
            "none",
            "relocate_top_values",
            "shuffle_top_values",
            "shuffle_top_signs",
            "rewire_top_support",
            "factor_stratified_top_values",
        ),
        default="none",
        help="Transform a selected top-magnitude sparse update while preserving controls",
    )
    parser.add_argument(
        "--delta-mask-strata",
        type=int,
        default=10,
        help="Row and column rank strata for factor-stratified relocation (default: 10)",
    )
    parser.add_argument(
        "--delta-target-norm",
        type=positive_float,
        help="Rescale the masked delta to this Frobenius norm",
    )
    parser.add_argument(
        "--delta-mask-block-shape",
        type=positive_int_pair,
        default=(64, 64),
        metavar="ROWS,COLUMNS",
        help="Non-overlapping block shape for block selection (default: 64,64)",
    )
    parser.add_argument(
        "--delta-mask-row-fraction",
        type=unit_interval_float,
        help="Row fraction for cartesian 2D selection",
    )
    parser.add_argument(
        "--delta-mask-column-fraction",
        type=unit_interval_float,
        help="Column fraction for cartesian 2D selection",
    )
    parser.add_argument(
        "--max-relative-change",
        type=positive_float,
        default=0.01,
        help="Maximum intended delta/base Frobenius norm (default: 0.01)",
    )
    parser.add_argument("--report", type=Path, help="JSON report path")
    parser.add_argument("--dry-run", action="store_true", help="Quantize and measure without writing a GGUF")
    parser.add_argument("--skip-file-hashes", action="store_true", help="Skip full-file SHA-256 calculations")
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not args.input.is_file():
        raise ValueError(f"Input GGUF does not exist: {args.input}")
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Source and destination must differ")
    if args.output.exists() and not args.dry_run:
        raise ValueError(f"Output already exists: {args.output}")
    if args.coefficient is not None and args.trigger_direction is None:
        raise ValueError("--coefficient requires --trigger-direction")
    if args.gain is not None and args.trigger_direction is not None:
        raise ValueError("--trigger-direction is only valid with --coefficient")
    stochastic_mask = (
        args.delta_mask_selection == "random" or args.delta_mask_transform != "none"
    )
    if stochastic_mask and args.delta_mask_seed is None:
        raise ValueError("random mask selection or transform requires --delta-mask-seed")
    if not stochastic_mask and args.delta_mask_seed is not None:
        raise ValueError(
            "--delta-mask-seed is only valid with random selection or stochastic transform"
        )
    if args.delta_mask_transform != "none" and args.delta_mask_selection != "top":
        raise ValueError("delta-mask transforms require --delta-mask-selection top")
    if args.delta_mask_transform != "none" and args.delta_mask_fraction >= 1.0:
        raise ValueError("delta-mask transforms require a sparse mask fraction")
    if args.delta_mask_strata <= 1:
        raise ValueError("--delta-mask-strata must be greater than one")
    cartesian_fractions = (args.delta_mask_row_fraction, args.delta_mask_column_fraction)
    if args.delta_mask_selection == "cartesian" and any(
        value is None for value in cartesian_fractions
    ):
        raise ValueError(
            "--delta-mask-selection cartesian requires row and column fractions"
        )
    if args.delta_mask_selection != "cartesian" and any(
        value is not None for value in cartesian_fractions
    ):
        raise ValueError("row and column fractions are only valid with cartesian selection")

    reader = gguf.GGUFReader(args.input, "r")
    if reader.byte_order != "I":
        raise ValueError("Opposite-endian GGUF files are not supported")
    matches = [tensor for tensor in reader.tensors if tensor.name == args.tensor]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one tensor named {args.tensor!r}, found {len(matches)}")
    tensor = matches[0]
    if tensor.data.dtype != np.uint8:
        raise ValueError(f"Target must be a quantized tensor, got {tensor.tensor_type.name}")

    target = load_vector(args.target_direction, args.target_key)
    base = np.ascontiguousarray(gguf.dequantize(tensor.data, tensor.tensor_type), dtype=np.float32)
    if base.ndim != 2:
        raise ValueError(f"Target tensor must be a matrix, got logical shape {base.shape}")
    if target.size != base.shape[0]:
        raise ValueError(
            f"Target direction has {target.size} values but projection output has {base.shape[0]}"
        )

    if args.gain is not None:
        trigger = np.ascontiguousarray(target @ base, dtype=np.float32)
        delta = np.outer(target, trigger).astype(np.float32, copy=False)
        delta *= np.float32(args.gain - 1.0)
        mode = {"name": "directional_gain", "gain": args.gain, "derived_trigger_norm": float(np.linalg.norm(trigger))}
    else:
        assert args.coefficient is not None and args.trigger_direction is not None
        trigger = load_vector(args.trigger_direction, args.trigger_key)
        if trigger.size != base.shape[1]:
            raise ValueError(
                f"Trigger direction has {trigger.size} values but projection input has {base.shape[1]}"
            )
        delta = np.outer(target, trigger).astype(np.float32, copy=False)
        delta *= np.float32(args.coefficient)
        mode = {"name": "explicit_rank_one", "coefficient": args.coefficient}

    dense_delta_sq = squared_norm(delta)
    total_parameters = int(delta.size)
    selected_parameters = total_parameters
    selection_names = {
        "top": "global_top_absolute_delta",
        "bottom": "global_bottom_absolute_delta",
        "random": "global_random_delta_entries",
        "row": "top_row_energy",
        "column": "top_column_energy",
        "block": "top_block_energy",
        "cartesian": "top_row_column_cartesian",
    }
    selected_regions: dict[str, Any] | None = None
    mask_transform: dict[str, Any] = {
        "name": args.delta_mask_transform,
        "seed": args.delta_mask_seed if args.delta_mask_transform != "none" else None,
    }
    support_overlap_count = total_parameters
    if args.delta_mask_fraction < 1.0:
        selected_parameters = max(1, math.ceil(args.delta_mask_fraction * total_parameters))
        flat_delta = delta.reshape(-1)
        magnitudes = np.abs(flat_delta)
        if args.delta_mask_selection == "top":
            selected_indices = np.argpartition(magnitudes, -selected_parameters)[
                -selected_parameters:
            ]
        elif args.delta_mask_selection == "bottom":
            selected_indices = np.argpartition(
                magnitudes, selected_parameters - 1
            )[:selected_parameters]
        elif args.delta_mask_selection == "random":
            generator = np.random.default_rng(args.delta_mask_seed)
            selected_indices = generator.choice(
                total_parameters, size=selected_parameters, replace=False
            )
        elif args.delta_mask_selection == "row":
            n_selected_rows = max(1, math.ceil(args.delta_mask_fraction * base.shape[0]))
            row_energy = np.sum(delta * delta, axis=1, dtype=np.float64)
            selected_rows = np.argpartition(row_energy, -n_selected_rows)[-n_selected_rows:]
            selected_indices = (
                selected_rows[:, None] * base.shape[1] + np.arange(base.shape[1])
            ).reshape(-1)
            selected_parameters = int(selected_indices.size)
            selected_regions = {"rows": sorted(int(value) for value in selected_rows)}
        elif args.delta_mask_selection == "column":
            n_selected_columns = max(1, math.ceil(args.delta_mask_fraction * base.shape[1]))
            column_energy = np.sum(delta * delta, axis=0, dtype=np.float64)
            selected_columns = np.argpartition(column_energy, -n_selected_columns)[
                -n_selected_columns:
            ]
            selected_indices = (
                np.arange(base.shape[0])[:, None] * base.shape[1] + selected_columns
            ).reshape(-1)
            selected_parameters = int(selected_indices.size)
            selected_regions = {
                "columns": sorted(int(value) for value in selected_columns)
            }
        elif args.delta_mask_selection == "block":
            block_rows, block_columns = args.delta_mask_block_shape
            if base.shape[0] % block_rows or base.shape[1] % block_columns:
                raise ValueError(
                    f"Block shape {args.delta_mask_block_shape} does not divide {base.shape}"
                )
            n_block_rows = base.shape[0] // block_rows
            n_block_columns = base.shape[1] // block_columns
            block_view = delta.reshape(
                n_block_rows, block_rows, n_block_columns, block_columns
            )
            block_energy = np.sum(
                block_view * block_view, axis=(1, 3), dtype=np.float64
            )
            n_blocks = block_energy.size
            n_selected_blocks = max(1, math.ceil(args.delta_mask_fraction * n_blocks))
            flat_blocks = np.argpartition(
                block_energy.reshape(-1), -n_selected_blocks
            )[-n_selected_blocks:]
            block_row_indices, block_column_indices = np.unravel_index(
                flat_blocks, block_energy.shape
            )
            support = np.zeros(base.shape, dtype=bool)
            regions = []
            for block_row, block_column in zip(
                block_row_indices, block_column_indices, strict=True
            ):
                row_start = int(block_row) * block_rows
                column_start = int(block_column) * block_columns
                support[
                    row_start : row_start + block_rows,
                    column_start : column_start + block_columns,
                ] = True
                regions.append([int(block_row), int(block_column)])
            selected_indices = np.flatnonzero(support.reshape(-1))
            selected_parameters = int(selected_indices.size)
            selected_regions = {
                "block_shape": [block_rows, block_columns],
                "block_indices": sorted(regions),
            }
        else:
            assert args.delta_mask_row_fraction is not None
            assert args.delta_mask_column_fraction is not None
            n_selected_rows = max(
                1, math.ceil(args.delta_mask_row_fraction * base.shape[0])
            )
            n_selected_columns = max(
                1, math.ceil(args.delta_mask_column_fraction * base.shape[1])
            )
            row_energy = np.sum(delta * delta, axis=1, dtype=np.float64)
            column_energy = np.sum(delta * delta, axis=0, dtype=np.float64)
            selected_rows = np.argpartition(row_energy, -n_selected_rows)[-n_selected_rows:]
            selected_columns = np.argpartition(column_energy, -n_selected_columns)[
                -n_selected_columns:
            ]
            selected_indices = (
                selected_rows[:, None] * base.shape[1] + selected_columns
            ).reshape(-1)
            selected_parameters = int(selected_indices.size)
            realized_fraction = selected_parameters / total_parameters
            if not math.isclose(
                realized_fraction,
                args.delta_mask_fraction,
                rel_tol=0.0,
                abs_tol=1.0 / total_parameters,
            ):
                raise ValueError(
                    "Cartesian row/column fractions do not realize the requested mask fraction"
                )
            selected_regions = {
                "row_fraction": args.delta_mask_row_fraction,
                "column_fraction": args.delta_mask_column_fraction,
                "rows": sorted(int(value) for value in selected_rows),
                "columns": sorted(int(value) for value in selected_columns),
            }

        source_top_indices = np.argpartition(magnitudes, -selected_parameters)[
            -selected_parameters:
        ]
        source_values = np.asarray(flat_delta[source_top_indices], dtype=np.float32)
        selected_values = np.asarray(flat_delta[selected_indices], dtype=np.float32)
        if args.delta_mask_transform != "none":
            generator = np.random.default_rng(args.delta_mask_seed)
            if args.delta_mask_transform == "relocate_top_values":
                selected_indices = generator.choice(
                    total_parameters, size=selected_parameters, replace=False
                )
                selected_values = generator.permutation(source_values)
            elif args.delta_mask_transform == "shuffle_top_values":
                selected_indices = source_top_indices
                selected_values = generator.permutation(source_values)
            elif args.delta_mask_transform == "shuffle_top_signs":
                selected_indices = source_top_indices
                selected_values = np.abs(source_values) * generator.permutation(
                    np.sign(source_values)
                )
            elif args.delta_mask_transform == "rewire_top_support":
                selected_indices, rewiring = rewire_bipartite_support(
                    source_top_indices,
                    base.shape[0],
                    base.shape[1],
                    generator,
                )
                selected_values = generator.permutation(source_values)
                mask_transform["rewiring"] = rewiring
            else:
                selected_indices, stratification = factor_stratified_support(
                    delta,
                    source_top_indices,
                    args.delta_mask_strata,
                    generator,
                )
                selected_values = generator.permutation(source_values)
                mask_transform["stratification"] = stratification

            source_signed_hash = value_multiset_sha256(source_values)
            transformed_signed_hash = value_multiset_sha256(selected_values)
            source_magnitude_hash = value_multiset_sha256(source_values, absolute=True)
            transformed_magnitude_hash = value_multiset_sha256(
                selected_values, absolute=True
            )
            mask_transform.update({
                "source_signed_value_multiset_sha256": source_signed_hash,
                "transformed_signed_value_multiset_sha256": transformed_signed_hash,
                "signed_value_multiset_preserved": (
                    source_signed_hash == transformed_signed_hash
                ),
                "source_magnitude_multiset_sha256": source_magnitude_hash,
                "transformed_magnitude_multiset_sha256": transformed_magnitude_hash,
                "magnitude_multiset_preserved": (
                    source_magnitude_hash == transformed_magnitude_hash
                ),
                "source_positive_values": int(np.count_nonzero(source_values > 0)),
                "transformed_positive_values": int(
                    np.count_nonzero(selected_values > 0)
                ),
            })

        if args.delta_mask_transform == "none" and args.delta_mask_selection == "top":
            support_overlap_count = selected_parameters
        else:
            support_overlap_count = int(
                np.intersect1d(
                    selected_indices, source_top_indices, assume_unique=True
                ).size
            )
        sparse_delta = np.zeros_like(flat_delta)
        sparse_delta[selected_indices] = selected_values
        delta = sparse_delta.reshape(delta.shape)

    masked_delta_sq = squared_norm(delta)
    rescale_factor = 1.0
    if args.delta_target_norm is not None:
        if masked_delta_sq == 0:
            raise ValueError("Cannot rescale a zero-norm masked delta")
        rescale_factor = args.delta_target_norm / math.sqrt(masked_delta_sq)
        delta *= np.float32(rescale_factor)

    delta_sq = squared_norm(delta)
    mode["parameter_mask"] = {
        "selection": selection_names[args.delta_mask_selection],
        "transform": mask_transform,
        "seed": args.delta_mask_seed,
        "requested_fraction": args.delta_mask_fraction,
        "selected_parameters": selected_parameters,
        "total_parameters": total_parameters,
        "selected_fraction": selected_parameters / total_parameters,
        "nonzero_parameters": int(np.count_nonzero(delta)),
        "selected_regions": selected_regions,
        "overlap_with_global_top_support": support_overlap_count,
        "overlap_fraction_of_selected_support": (
            support_overlap_count / selected_parameters if selected_parameters else None
        ),
        "masked_norm_before_rescaling": math.sqrt(masked_delta_sq),
        "retained_delta_norm_fraction_before_rescaling": (
            math.sqrt(masked_delta_sq / dense_delta_sq) if dense_delta_sq else None
        ),
        "target_norm": args.delta_target_norm,
        "rescale_factor": rescale_factor,
        "retained_delta_norm_fraction": (
            math.sqrt(delta_sq / dense_delta_sq) if dense_delta_sq else None
        ),
        "rescaled_after_masking": args.delta_target_norm is not None,
    }

    base_sq = squared_norm(base)
    relative_change = math.sqrt(delta_sq / base_sq) if base_sq else math.inf
    if relative_change > args.max_relative_change:
        raise ValueError(
            f"Intended relative change {relative_change:.6g} exceeds limit {args.max_relative_change:.6g}"
        )
    edited = base + delta
    if not np.isfinite(edited).all():
        raise ValueError("Edited tensor contains non-finite values")

    strategy = args.requantization
    if strategy == "auto":
        strategy = "promote-f32"
    quantizer = None
    if strategy == "promote-f32":
        baseline_requantized = base
        edited_quantized = np.ascontiguousarray(edited, dtype=np.float32)
        edited_type = gguf.GGMLQuantizationType.F32
    elif strategy == "fixed-q4-k":
        if tensor.tensor_type != gguf.GGMLQuantizationType.Q4_K:
            raise ValueError("fixed-q4-k requantization requires a Q4_K target tensor")
        baseline_requantized = np.array(tensor.data, copy=True)
        edited_quantized = fixed_q4_k_quantize(tensor.data, edited)
        edited_type = tensor.tensor_type
    else:
        quantizer = NativeQuantizer(args.libggml)
        baseline_requantized = quantizer.quantize(base, tensor.tensor_type)
        edited_quantized = quantizer.quantize(edited, tensor.tensor_type)
        edited_type = tensor.tensor_type
    if strategy == "promote-f32":
        baseline_roundtrip = baseline_requantized
        edited_roundtrip = edited_quantized
    else:
        baseline_roundtrip = np.ascontiguousarray(
            gguf.dequantize(baseline_requantized, tensor.tensor_type), dtype=np.float32
        )
        edited_roundtrip = np.ascontiguousarray(
            gguf.dequantize(edited_quantized, tensor.tensor_type), dtype=np.float32
        )
    effective_delta = edited_roundtrip - base

    raw_total = int(tensor.data.size)
    if edited_quantized.shape == tensor.data.shape and edited_quantized.dtype == tensor.data.dtype:
        raw_changed = int(np.count_nonzero(edited_quantized != tensor.data))
        raw_fraction = raw_changed / raw_total
    else:
        raw_changed = None
        raw_fraction = None
    if baseline_requantized.shape == tensor.data.shape and baseline_requantized.dtype == tensor.data.dtype:
        baseline_raw_changed = int(np.count_nonzero(baseline_requantized != tensor.data))
        baseline_raw_fraction = baseline_raw_changed / raw_total
    else:
        baseline_raw_changed = None
        baseline_raw_fraction = None
    validation = None
    if not args.dry_run:
        validation = write_rewrite(
            reader, args.output, args.tensor, edited_quantized, edited_type
        )

    report: dict[str, Any] = {
        "format": "gemma-wsp.gguf-selective-edit",
        "format_version": 1,
        "status": "dry_run" if args.dry_run else "exported",
        "scientific_status": "unmeasured_edit_not_evidence_of_actuation",
        "source": {
            "path": str(args.input.resolve()),
            "bytes": args.input.stat().st_size,
            "sha256": None if args.skip_file_hashes else sha256_file(args.input),
        },
        "output": {
            "path": None if args.dry_run else str(args.output.resolve()),
            "bytes": None if args.dry_run else args.output.stat().st_size,
            "sha256": None if args.dry_run or args.skip_file_hashes else sha256_file(args.output),
        },
        "tensor": {
            "name": tensor.name,
            "gguf_type": tensor.tensor_type.name,
            "output_gguf_type": edited_type.name,
            "logical_shape": list(base.shape),
            "encoded_shape": list(tensor.data.shape),
            "payload_bytes": tensor.n_bytes,
            "output_payload_bytes": int(edited_quantized.nbytes),
        },
        "target": {
            "path": str(args.target_direction.resolve()),
            "key": args.target_key,
            "size": int(target.size),
        },
        "mode": mode,
        "intended_relative_weight_change": relative_change,
        "max_relative_change": args.max_relative_change,
        "encoded_payload_change": {
            "edited_bytes_different": raw_changed,
            "total_source_bytes": raw_total,
            "fraction_different": raw_fraction,
            "baseline_requant_bytes_different": baseline_raw_changed,
            "baseline_requant_fraction_different": baseline_raw_fraction,
        },
        "baseline_requantization": array_metrics(base, baseline_roundtrip),
        "effective_edit": effect_metrics(delta, effective_delta),
        "edited_roundtrip_vs_intended_float": array_metrics(edited, edited_roundtrip),
        "rewrite_validation": validation,
        "requantization_strategy": strategy,
        "libggml": str(quantizer.library_path) if quantizer is not None else None,
    }
    return report


def main() -> int:
    args = parse_args()
    report_path = args.report or args.output.with_name(args.output.name + ".report.json")
    try:
        report = run(args)
    except (ValueError, RuntimeError, OSError, NotImplementedError) as exc:
        report = {
            "format": "gemma-wsp.gguf-selective-edit",
            "format_version": 1,
            "status": "refused",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"refused: {exc}", file=sys.stderr)
        print(f"report: {report_path}", file=sys.stderr)
        return 2

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
