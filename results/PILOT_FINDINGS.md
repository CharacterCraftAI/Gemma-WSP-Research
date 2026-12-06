> **Historical.** First layer-20 pilot, written before the SAE and exact-layer work. The quantization result still stands. The pilot's behavioral reading and its "next decision gate" are superseded by `BEHAVIOR_FINDINGS.md`. Some wording here predates the discovery that the original SAE repository name was misspelled (`decoderresearch` vs `decoderesearch`).

# Pilot Findings

## What is established

- The pinned P4 Q4_K_M checkpoint downloads with the published SHA-256 and runs in the current llama.cpp build.
- A single Q4_K projection can be replaced by an F32 tensor while all other tensor payloads remain byte-identical.
- The promoted control and gains 1.05, 1.20, and 1.40 all load and generate.
- The F32 promotion preserves each requested rank-one edit with cosine above 0.9999999998.
- Gain 1.05 produces deterministic output differences relative to the promoted gain-1.00 control.

These facts establish an operational GGUF-native WSP pipeline. They do not establish behavioral actuation.

## Quantization result

Small dense rank-one edits do not survive ordinary Q4_K requantization well.

| Method | Gain | Effective/intended projection scale | Cosine |
|---|---:|---:|---:|
| Native Q4_K requantization | 1.05 | 0.0155 | 0.0208 |
| Fixed original Q4_K codebooks | 1.40 | 0.0105 | 0.0782 |
| Promote selected tensor to F32 | 1.05 | 1.0000 | ~1.0000 |

The fixed-codebook no-op is exactly byte-identical. Its poor gain survival is therefore a quantization-cell limitation rather than baseline requantization drift.

## Pilot generation health

One deterministic seed was run over six prompts per model.

| Model | Stop | Length cap | Empty content | Mean completion tokens | `furthermore` count |
|---|---:|---:|---:|---:|---:|
| promoted control | 5/6 | 1/6 | 1/6 | 69.3 | 4 |
| gain 1.05 | 5/6 | 1/6 | 0/6 | 63.8 | 15 |
| gain 1.20 | 6/6 | 0/6 | 0/6 | 45.2 | 2 |
| gain 1.40 | 5/6 | 1/6 | 0/6 | 64.2 | 2 |

The gain-1.05 arm showed a repeated `Furthermore` sequence on one prompt. The control also showed repetition, empty visible content, and one length-capped completion. This small sample does not show a monotonic damage pattern, but it confirms that degeneration must be measured rather than inferred from successful model loading.

## SAE geometry finding

The corrected `decoderesearch/gemma-4-saes` repository is public. E4B SAEs for layers 7, 21, and 35 are downloaded and pinned to revision `bb8e6b333def5cf2667f2cd4b9e67258dae7029b`.

An exploratory adjacent-layer decomposition of the existing layer-20 neuroticism direction through the layer-21 decoder found:

| Top-k | Reconstruction cosine | Features in 2k prefix | Uniform expectation | Enrichment | Tail p-value |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.312 | 5 | 0.25 | 20× | 1.54e-6 |
| 32 | 0.473 | 9 | 1.0 | 9× | 4.09e-7 |
| 128 | 0.653 | 22 | 4.0 | 5.5× | 8.64e-11 |

The controller direction is therefore unusually concentrated in the SAE's most compressed Matryoshka prefix. This is a new exploratory result, not yet confirmatory because the direction and SAE are offset by one layer.

A top-32 sparse target was compiled into `neuroticism-sae21-k32-gain-1.20-f32.gguf`. It loads and completes all six pilot prompts. Raw dense-versus-sparse outputs are preserved in `neuroticism-dense-vs-sparse-pilot.json`.

## Behavioral interpretation

The raw text does not show a reliable monotonic neuroticism dose response. Some responses mention worry or nervousness, but these observations are prompt-specific and inconsistent across gains. A trait probe, multiple seeds, and bootstrap intervals are required before making an actuation claim.

## Next decision gate

Before expanding the generation sweep:

1. Capture residuals from the exact P4 Q4 runtime at the layer-21 and layer-35 SAE hook points.
2. Validate SAE reconstruction quality on those activations.
3. Rebuild each causal direction at the exact matching layer rather than using the adjacent-layer approximation.
4. Recover or retrain the behavioral trait probe, or preregister another scorer.
5. Run at least five seeds over development and held-out prompt sets.
6. Compare every gain against the promoted control, not the original Q4 checkpoint.
