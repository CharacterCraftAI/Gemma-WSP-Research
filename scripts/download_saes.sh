#!/usr/bin/env bash
# Download the E4B SAE weights (3 x 1.3 GB) at the pinned revision and verify hashes.
source "$(dirname "$0")/common.sh"
REV=bb8e6b333def5cf2667f2cd4b9e67258dae7029b
declare -A SHA=(
  [7]=06b09d665db88829b68dc7fa8964ff6f29728deab03341cbe431266339fd9d78
  [21]=f1c87e68fe279441bb70ab96ff55b0a4138f2025b6b95b756fd03b68fa2229a4
  [35]=fc7b23ee28936968813ac5b5c31b9a66279c318283bb499ab893f5d93a0889cf
)
for L in 7 21 35; do
  D="saes/gemma-4-e4b/btk-mat-layer-$L-k-100"
  mkdir -p "$D"
  curl -fL --continue-at - \
    "https://huggingface.co/decoderesearch/gemma-4-saes/resolve/$REV/gemma-4-e4b/btk-mat-layer-$L-k-100/sae_weights.safetensors" \
    -o "$D/sae_weights.safetensors"
  check_sha256 "$D/sae_weights.safetensors" "${SHA[$L]}"
done
