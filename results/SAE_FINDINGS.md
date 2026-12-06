> **Scope.** These are decoder-geometry results from public SAEs trained on the base model, plus internal-actuation measurements on the contrast texts. The held-out replication is in `p4-n35-heldout-internal-actuation.json`; behavioral results are in `BEHAVIOR_FINDINGS.md`.
>
> **Validity caveat.** SAE reconstruction quality on P4 activations was never measured. A third-party report says these base-model E4B SAEs reconstruct instruction-tuned activations very poorly. The feature-level numbers below (prefix enrichment, top-k cosines) describe where a *direction* falls relative to decoder rows and should not be read as evidence that the SAE features are faithful P4 features.

# SAE and Exact-Layer Findings

## Artifact identity

The corrected public repository is `decoderesearch/gemma-4-saes`, pinned here at revision:

```text
bb8e6b333def5cf2667f2cd4b9e67258dae7029b
```

Downloaded E4B SAEs:

| Layer | SAE weight SHA-256 |
|---:|---|
| 7 | `06b09d665db88829b68dc7fa8964ff6f29728deab03341cbe431266339fd9d78` |
| 21 | `f1c87e68fe279441bb70ab96ff55b0a4138f2025b6b95b756fd03b68fa2229a4` |
| 35 | `fc7b23ee28936968813ac5b5c31b9a66279c318283bb499ab893f5d93a0889cf` |

Each decoder has shape `[65536, 2560]` with unit-norm rows. The training configuration identifies these as Matryoshka BatchTopK SAEs with prefixes 2,048, 16,384, and 65,536. The exported inference configuration presents JumpReLU weights with no activation normalization and `apply_b_dec_to_input=true`.

This public SAE is usable, but exact identity with the SAE behind the earlier local Feature Studio results remains unresolved. The published old layer-35 top-15 controller feature IDs have zero overlap with the new exact P4 layer-35 top-32 set. Retraining can permute feature IDs, but if the files were literally identical, this overlap should not disappear.

## Exact P4 residual extraction

`p4_residual_extract` captures SAE module outputs directly from the surviving P4 GGUF. It maps SAE module output layer N to llama.cpp layer input N+1.

The first 50 high- and first 50 low-neuroticism contrast texts were processed in one model load. The extractor skipped BOS and averaged each text's remaining token residuals.

Artifacts:

- `p4-neuroticism-first-50-caa-means-layers-21-35.json`
- `p4-neuroticism-first-50-caa-means-layers-21-35.sae-output-layer-21.llama-input-22.npy`
- `p4-neuroticism-first-50-caa-means-layers-21-35.sae-output-layer-35.llama-input-36.npy`
- `p4-neuroticism-caa-layers-21-35.npz`

## Layerwise geometry

Both exact-layer directions strongly separate the construction texts:

| Layer | Cohen's d | High-low projection gap |
|---:|---:|---:|
| 21 | 2.51 | 10.68 |
| 35 | 2.89 | 17.12 |

The layer-21 direction has cosine `0.302` with the earlier MLX layer-20 neuroticism direction. The exact layer-21 and layer-35 P4 directions have cosine only `0.008`.

This indicates a substantial layerwise basis change: the same high/low behavior is linearly separable at both layers, but not by one stable residual vector.

## Matching-layer SAE decomposition

| Layer | Top-8 cosine | Top-32 cosine | Top-128 cosine |
|---:|---:|---:|---:|
| 21 | 0.474 | 0.617 | 0.760 |
| 35 | 0.628 | 0.756 | 0.822 |

Matching the direction and SAE layer materially improves reconstruction. The earlier adjacent layer-20 direction through SAE-21 reached only 0.473 at top 32 and 0.653 at top 128.

## Matryoshka-prefix concentration

The causal directions are heavily concentrated in the most compressed 2,048-feature prefix:

| Layer | Top-k | Observed in 2k prefix | Uniform expectation | Enrichment | Hypergeometric tail p |
|---:|---:|---:|---:|---:|---:|
| 21 | 8 | 7 | 0.25 | 28× | 2.24e-10 |
| 21 | 32 | 24 | 1 | 24× | 5.46e-30 |
| 21 | 128 | 68 | 4 | 17× | 4.56e-67 |
| 35 | 8 | 7 | 0.25 | 28× | 2.24e-10 |
| 35 | 32 | 26 | 1 | 26× | 4.76e-34 |
| 35 | 128 | 63 | 4 | 15.75× | 1.94e-59 |

This is the clearest new mechanistic result so far. The neuroticism controller geometry is not spread uniformly over the 65k dictionary. It is disproportionately represented in the SAE's smallest, most compressed feature core at two independently trained layers.

## Exact-layer WSP checkpoints

Two layer-35 gain-1.20 checkpoints were built:

| Target | File | SHA-256 |
|---|---|---|
| Dense exact P4 CAA | `models/p4-n35-dense-gain-1.20-f32.gguf` | `83a327f147e55fff7abb40e2534b48c3399cba553431ed4589abc326adc16f47` |
| SAE top-32 reconstruction | `models/p4-n35-sae-k32-gain-1.20-f32.gguf` | `38adae7045ec52bccdcb23da0a628abcb2bb7c95e9a27c3aaee82cc31519e418` |

Both preserve the requested rank-one edit with cosine effectively 1.0 and leave the other 719 tensor payloads unchanged.

The six-prompt pilot in `p4-n35-dense-vs-sparse-pilot.json` confirms both models load and alter generation, but it is too small and noisy to establish behavioral actuation.

## Internal actuation result

A matching layer-35 gain-1.00 promoted control was built to remove storage-kernel confounding. The same 100 contrast texts were then reprocessed through the control, dense, and SAE top-32 checkpoints. Projection onto the original P4 layer-35 direction gave:

| Model | High-low projection gap | Increase vs control | Relative increase | Paired bootstrap 95% CI |
|---|---:|---:|---:|---:|
| promoted control | 17.1233 | — | — | — |
| dense gain 1.20 | 17.7590 | +0.6357 | +3.71% | [0.5468, 0.7195] |
| SAE top-32 gain 1.20 | 17.4563 | +0.3330 | +1.94% | [0.2846, 0.3795] |

All 10,000 bootstrap replicates were positive for both edits. The dense edit preserved more internal actuation, while the sparse top-32 controller retained roughly half of the increase with only 32 SAE directions.

This establishes increased **internal representational actuation** under the construction contrast set. It does not yet establish increased expressed neuroticism in generated text because the direction and measurement use the same texts and the behavioral probe is unavailable. Full values are in `p4-n35-internal-actuation.json`.

## Required confirmation

1. Validate SAE reconstruction on held-out token-level P4 activations, not only direction geometry.
2. Build directions from a development contrast split and evaluate them on separate texts.
3. Recover or replace the behavioral trait probe.
4. Run multiple generation seeds and bootstrap slope intervals.
5. Compare every edit against the matching promoted-tensor control.
