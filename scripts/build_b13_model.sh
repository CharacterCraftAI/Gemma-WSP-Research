#!/usr/bin/env bash
# Build one Experiment B1.3 magnitude-preserving control checkpoint.
# Usage: scripts/build_b13_model.sh MODEL_NAME
# Set REPORT_DIR=results for the original recorded run; defaults to results/rebuild.
source "$(dirname "$0")/common.sh"

BASE=models/gemma-4-e4b-it-P4-Q4_K_M.gguf
DIRECTION=results/p4-neuroticism-caa-layers-21-35.npz
NAME="${1:-}"
REPORT_DIR="${REPORT_DIR:-results/rebuild}"
[ -n "$NAME" ] || { echo "usage: $0 MODEL_NAME" >&2; exit 2; }
[ -f "$BASE" ] || { echo "missing $BASE; run scripts/download_models.sh" >&2; exit 1; }
mkdir -p "$REPORT_DIR"

pattern='^p4-n35-dense-gain-8-top05-(relocate|shuffle-values|shuffle-signs|rewire|factor-stratified)-s(71001|71002|71003)-f32$'
if [[ ! "$NAME" =~ $pattern ]]; then
  echo "unknown B1.3 model name: $NAME" >&2
  exit 2
fi
family="${BASH_REMATCH[1]}"
seed="${BASH_REMATCH[2]}"
case "$family" in
  relocate) transform=relocate_top_values ;;
  shuffle-values) transform=shuffle_top_values ;;
  shuffle-signs) transform=shuffle_top_signs ;;
  rewire) transform=rewire_top_support ;;
  factor-stratified) transform=factor_stratified_top_values ;;
esac

OUTPUT="models/$NAME.gguf"
[ ! -e "$OUTPUT" ] || { echo "skip $NAME (exists)"; exit 0; }
python3 gguf_wsp.py --input "$BASE" --output "$OUTPUT" \
  --tensor blk.35.ffn_down.weight --target-direction "$DIRECTION" \
  --target-key neuroticism_35 --gain 8 --requantization promote-f32 \
  --max-relative-change 0.3 --delta-mask-fraction 0.05 \
  --delta-mask-selection top --delta-mask-transform "$transform" \
  --delta-mask-seed "$seed" --delta-mask-strata 10 \
  --report "$REPORT_DIR/$NAME.json" >/dev/null
echo "built $NAME"
