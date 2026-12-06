# saes/

Sparse autoencoders from [`decoderesearch/gemma-4-saes`](https://huggingface.co/decoderesearch/gemma-4-saes), pinned to revision `bb8e6b333def5cf2667f2cd4b9e67258dae7029b`. **Weights are not stored in git** (3 × 1.34 GB). This directory holds each SAE's `cfg.json` and `runner_cfg.json` plus `MANIFEST.json` with weight hashes.

```bash
scripts/download_saes.sh     # downloads and hash-verifies into this layout
```

| SAE | Layer | Width | Weight SHA-256 |
|---|---:|---:|---|
| `gemma-4-e4b/btk-mat-layer-7-k-100` | 7 | 65,536 | `06b09d66…89d78` |
| `gemma-4-e4b/btk-mat-layer-21-k-100` | 21 | 65,536 | `f1c87e68…229a4` |
| `gemma-4-e4b/btk-mat-layer-35-k-100` | 35 | 65,536 | `fc7b23ee…889cf` |

Each `sae_weights.safetensors` has `W_enc [2560, 65536]`, `W_dec [65536, 2560]`, `b_enc`, `b_dec`, `threshold` (float32).

## Facts that matter for use

- Trained on `google/gemma-4-E4B` (the base model, not an instruction-tuned or fine-tuned one) at hook `model.language_model.layers.N`, on the Pile. P4 is a fine-tune quantized to Q4_K_M, so activations are off-distribution. A third-party report ([atawfeek/gemma-4-e4b-it-saes](https://huggingface.co/atawfeek/gemma-4-e4b-it-saes)) says these base-model E4B SAEs reconstruct instruction-tuned activations very poorly (negative held-out variance explained). We did not reproduce that check. **Reconstruction quality on P4 activations has not been measured here**; this study only uses decoder-row geometry.
- Architecture: Matryoshka BatchTopK training (`k=100`, prefixes 2,048 / 16,384 / 65,536) exported with JumpReLU thresholds. Decoder rows are unit norm. No activation normalization; `apply_b_dec_to_input=true`.
- `sparsity.safetensors` files were not copied.
- The repository's model card does not state a license in the text we read. Check it before redistribution.

## Identity caveat

The sibling study's feature IDs came from a local "Feature Studio" SAE (65k JumpReLU) whose weights are unavailable. The top-15 controller IDs from that study have zero overlap with the top-32 set computed here, so the two dictionaries should not be assumed identical.
