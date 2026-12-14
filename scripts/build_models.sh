#!/usr/bin/env bash
# Rebuild every edited checkpoint from the pinned base GGUF (~5.4 GB each).
# Usage: scripts/build_models.sh            # all twenty-seven
#        scripts/build_models.sh p4-n35-dense-gain-8-f32   # one, by output name
# Reports are written to results/rebuild/ so committed reports are not overwritten.
source "$(dirname "$0")/common.sh"
BASE=models/gemma-4-e4b-it-P4-Q4_K_M.gguf
[ -f "$BASE" ] || { echo "missing $BASE; run scripts/download_models.sh" >&2; exit 1; }
mkdir -p results/rebuild
ONLY="${1:-}"
CAA21_35=results/p4-neuroticism-caa-layers-21-35.npz
MLX=inputs/e4b_mlx_directions.npz

build() {  # name tensor direction key gain max_rel [fraction] [selection] [seed] [target_norm]
  [ -z "$ONLY" ] || [ "$ONLY" = "$1" ] || return 0
  [ ! -f "models/$1.gguf" ] || { echo "skip $1 (exists)"; return 0; }
  local mask_args=(
    --delta-mask-fraction "${7:-1.0}"
    --delta-mask-selection "${8:-top}"
  )
  [ -z "${9:-}" ] || mask_args+=(--delta-mask-seed "$9")
  [ -z "${10:-}" ] || mask_args+=(--delta-target-norm "${10}")
  python3 gguf_wsp.py --input "$BASE" --output "models/$1.gguf" --tensor "$2" \
    --target-direction "$3" --target-key "$4" --gain "$5" --requantization promote-f32 \
    --max-relative-change "$6" "${mask_args[@]}" \
    --report "results/rebuild/$1.json" > /dev/null
  echo "built $1"
}

# Early layer-20 series: published MLX direction and its layer-21 SAE top-32 reconstruction
build neuroticism-control-promoted-f32     blk.20.ffn_down.weight $MLX neuroticism_20 1.00 0.01
build neuroticism-gain-1.05-f32            blk.20.ffn_down.weight $MLX neuroticism_20 1.05 0.01
build neuroticism-gain-1.20-f32            blk.20.ffn_down.weight $MLX neuroticism_20 1.20 0.01
build neuroticism-gain-1.40-f32            blk.20.ffn_down.weight $MLX neuroticism_20 1.40 0.01
build neuroticism-sae21-k32-gain-1.20-f32  blk.20.ffn_down.weight results/neuroticism-20-via-sae21.npz k32_unit 1.20 0.01

# Exact-layer series: P4-specific layer-35 direction (CAA) and its SAE-35 top-32 reconstruction
build p4-n35-control-promoted-f32          blk.35.ffn_down.weight $CAA21_35 neuroticism_35 1.00 0.01
build p4-n35-dense-gain-1.20-f32           blk.35.ffn_down.weight $CAA21_35 neuroticism_35 1.20 0.01
build p4-n35-sae-k32-gain-1.20-f32         blk.35.ffn_down.weight results/p4-neuroticism-35-sae35.npz k32_unit 1.20 0.01
build p4-n35-sae-k32-gain-8-f32            blk.35.ffn_down.weight results/p4-neuroticism-35-sae35.npz k32_unit 8 0.3
build p4-n35-sae-k128-gain-8-f32           blk.35.ffn_down.weight results/p4-neuroticism-35-sae35.npz k128_unit 8 0.3
build p4-n35-dense-gain-8-f32              blk.35.ffn_down.weight $CAA21_35 neuroticism_35 8 0.3
build p4-n35-dense-gain-neg6-f32           blk.35.ffn_down.weight $CAA21_35 neuroticism_35 -6 0.5
build p4-n35-random-gain-8-f32             blk.35.ffn_down.weight results/random_direction_seed777.npz random_unit 8 0.5

# Dose series (same direction, tensor and control as above)
build p4-n35-dense-gain-2-f32              blk.35.ffn_down.weight $CAA21_35 neuroticism_35 2 0.5
build p4-n35-dense-gain-4-f32              blk.35.ffn_down.weight $CAA21_35 neuroticism_35 4 0.5
build p4-n35-dense-gain-6-f32              blk.35.ffn_down.weight $CAA21_35 neuroticism_35 6 0.5
build p4-n35-dense-gain-12-f32             blk.35.ffn_down.weight $CAA21_35 neuroticism_35 12 0.5

# Additional random-direction controls (seeds 778 and 779)
build p4-n35-random778-gain-8-f32          blk.35.ffn_down.weight results/random_direction_seed778.npz random_unit 8 0.5
build p4-n35-random779-gain-8-f32          blk.35.ffn_down.weight results/random_direction_seed779.npz random_unit 8 0.5

# Experiment B1: globally retain the largest-magnitude entries of the dense gain-8 update.
# The 100% arm is p4-n35-dense-gain-8-f32 above.
build p4-n35-dense-gain-8-mask50-f32        blk.35.ffn_down.weight $CAA21_35 neuroticism_35 8 0.3 0.50
build p4-n35-dense-gain-8-mask25-f32        blk.35.ffn_down.weight $CAA21_35 neuroticism_35 8 0.3 0.25
build p4-n35-dense-gain-8-mask10-f32        blk.35.ffn_down.weight $CAA21_35 neuroticism_35 8 0.3 0.10
build p4-n35-dense-gain-8-mask05-f32        blk.35.ffn_down.weight $CAA21_35 neuroticism_35 8 0.3 0.05

# Experiment B1.1: location and norm controls for the top-5% magnitude mask.
# Random arms use the same mask (seed 12345); only the second is norm-matched.
build p4-n35-dense-gain-8-random05-seed12345-f32       blk.35.ffn_down.weight $CAA21_35 neuroticism_35 8 0.3 0.05 random 12345
build p4-n35-dense-gain-8-random05-normtop05-seed12345-f32 blk.35.ffn_down.weight $CAA21_35 neuroticism_35 8 0.3 0.05 random 12345 9.02333357149193
build p4-n35-dense-gain-8-bottom05-f32                  blk.35.ffn_down.weight $CAA21_35 neuroticism_35 8 0.3 0.05 bottom
build p4-n35-dense-gain-8-mask01-f32                    blk.35.ffn_down.weight $CAA21_35 neuroticism_35 8 0.3 0.01 top
