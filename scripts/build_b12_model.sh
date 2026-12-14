#!/usr/bin/env bash
# Build one Experiment B1.2 checkpoint.
# Usage: scripts/build_b12_model.sh MODEL_NAME
# Set REPORT_DIR=results for the original recorded run; defaults to results/rebuild.
source "$(dirname "$0")/common.sh"

BASE=models/gemma-4-e4b-it-P4-Q4_K_M.gguf
DIRECTION=results/p4-neuroticism-caa-layers-21-35.npz
NAME="${1:-}"
REPORT_DIR="${REPORT_DIR:-results/rebuild}"
[ -n "$NAME" ] || { echo "usage: $0 MODEL_NAME" >&2; exit 2; }
[ -f "$BASE" ] || { echo "missing $BASE; run scripts/download_models.sh" >&2; exit 1; }
mkdir -p "$REPORT_DIR"

mask_args=()
case "$NAME" in
  p4-n35-dense-gain-8-mask03-f32)
    mask_args=(--delta-mask-fraction 0.03 --delta-mask-selection top) ;;
  p4-n35-dense-gain-8-mask02-f32)
    mask_args=(--delta-mask-fraction 0.02 --delta-mask-selection top) ;;
  p4-n35-dense-gain-8-mask005-f32)
    mask_args=(--delta-mask-fraction 0.005 --delta-mask-selection top) ;;
  p4-n35-dense-gain-8-mask001-f32)
    mask_args=(--delta-mask-fraction 0.001 --delta-mask-selection top) ;;
  p4-n35-dense-gain-8-random05-seed12345-f32)
    mask_args=(--delta-mask-fraction 0.05 --delta-mask-selection random --delta-mask-seed 12345) ;;
  p4-n35-dense-gain-8-random05-normtop05-seed12345-f32)
    mask_args=(--delta-mask-fraction 0.05 --delta-mask-selection random --delta-mask-seed 12345 --delta-target-norm 9.02333357149193) ;;
  p4-n35-dense-gain-8-random05-seed23456-f32)
    mask_args=(--delta-mask-fraction 0.05 --delta-mask-selection random --delta-mask-seed 23456) ;;
  p4-n35-dense-gain-8-random05-normtop05-seed23456-f32)
    mask_args=(--delta-mask-fraction 0.05 --delta-mask-selection random --delta-mask-seed 23456 --delta-target-norm 9.02333357149193) ;;
  p4-n35-dense-gain-8-random05-seed34567-f32)
    mask_args=(--delta-mask-fraction 0.05 --delta-mask-selection random --delta-mask-seed 34567) ;;
  p4-n35-dense-gain-8-random05-normtop05-seed34567-f32)
    mask_args=(--delta-mask-fraction 0.05 --delta-mask-selection random --delta-mask-seed 34567 --delta-target-norm 9.02333357149193) ;;
  p4-n35-dense-gain-8-random05-seed45678-f32)
    mask_args=(--delta-mask-fraction 0.05 --delta-mask-selection random --delta-mask-seed 45678) ;;
  p4-n35-dense-gain-8-random05-normtop05-seed45678-f32)
    mask_args=(--delta-mask-fraction 0.05 --delta-mask-selection random --delta-mask-seed 45678 --delta-target-norm 9.02333357149193) ;;
  p4-n35-dense-gain-8-random05-seed56789-f32)
    mask_args=(--delta-mask-fraction 0.05 --delta-mask-selection random --delta-mask-seed 56789) ;;
  p4-n35-dense-gain-8-random05-normtop05-seed56789-f32)
    mask_args=(--delta-mask-fraction 0.05 --delta-mask-selection random --delta-mask-seed 56789 --delta-target-norm 9.02333357149193) ;;
  p4-n35-dense-gain-8-row05-f32)
    mask_args=(--delta-mask-fraction 0.05 --delta-mask-selection row) ;;
  p4-n35-dense-gain-8-column05-f32)
    mask_args=(--delta-mask-fraction 0.05 --delta-mask-selection column) ;;
  p4-n35-dense-gain-8-block64x64-05-f32)
    mask_args=(--delta-mask-fraction 0.05 --delta-mask-selection block --delta-mask-block-shape 64,64) ;;
  p4-n35-dense-gain-8-cartesian20x25-05-f32)
    mask_args=(--delta-mask-fraction 0.05 --delta-mask-selection cartesian --delta-mask-row-fraction 0.20 --delta-mask-column-fraction 0.25) ;;
  *) echo "unknown B1.2 model name: $NAME" >&2; exit 2 ;;
esac

OUTPUT="models/$NAME.gguf"
[ ! -e "$OUTPUT" ] || { echo "skip $NAME (exists)"; exit 0; }
python3 gguf_wsp.py --input "$BASE" --output "$OUTPUT" \
  --tensor blk.35.ffn_down.weight --target-direction "$DIRECTION" \
  --target-key neuroticism_35 --gain 8 --requantization promote-f32 \
  --max-relative-change 0.3 "${mask_args[@]}" \
  --report "$REPORT_DIR/$NAME.json" >/dev/null
echo "built $NAME"
