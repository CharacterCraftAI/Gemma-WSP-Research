#!/usr/bin/env bash
# Build the two-layer Experiment B2 pilot models.
#
# The distributed arm assigns equal Frobenius norm to layer 21 and layer 35.
# Their concatenated update norm equals the layer-35-only gain-8 update norm:
# 11.2840471064 / sqrt(2) = 7.9790262282 per layer.
# Measured unit-gain delta norms are 2.0548265018 (L21) and 1.6120067295
# (L35), giving gains 4.8830656610 and 5.9497474683.
#
# Usage: scripts/build_b2_models.sh [control|single35|distributed]
source "$(dirname "$0")/common.sh"

BASE=models/gemma-4-e4b-it-P4-Q4_K_M.gguf
DIRECTION=results/p4-neuroticism-caa-layers-21-35.npz
ONLY="${1:-}"
mkdir -p results/rebuild

build_arm() {  # label gain21 gain35
  local label="$1" gain21="$2" gain35="$3"
  [ -z "$ONLY" ] || [ "$ONLY" = "$label" ] || return 0
  local output="models/p4-b2-${label}-l21-l35-f32.gguf"
  [ ! -e "$output" ] || { echo "skip $label (exists)"; return 0; }
  local intermediate
  intermediate="$(mktemp -u "models/.p4-b2-${label}-l21.XXXXXX.gguf")"
  trap 'rm -f "$intermediate"' RETURN

  python3 gguf_wsp.py --input "$BASE" --output "$intermediate" \
    --tensor blk.21.ffn_down.weight --target-direction "$DIRECTION" \
    --target-key neuroticism_21 --gain "$gain21" --requantization promote-f32 \
    --max-relative-change 0.3 --skip-file-hashes \
    --report "results/rebuild/p4-b2-${label}-stage-l21.json" >/dev/null

  python3 gguf_wsp.py --input "$intermediate" --output "$output" \
    --tensor blk.35.ffn_down.weight --target-direction "$DIRECTION" \
    --target-key neuroticism_35 --gain "$gain35" --requantization promote-f32 \
    --max-relative-change 0.3 --skip-file-hashes \
    --report "results/rebuild/p4-b2-${label}-stage-l35.json" >/dev/null

  rm -f "$intermediate"
  trap - RETURN
  echo "built p4-b2-${label}-l21-l35-f32"
}

# Both tensors are F32 in every arm, keeping storage type and kernels matched.
build_arm control 1.0 1.0
build_arm single35 1.0 8.0
build_arm distributed 4.883065660958438 5.949747468305833
