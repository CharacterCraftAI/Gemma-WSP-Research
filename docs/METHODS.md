# Methods

Every claim here is tied to a file in `results/`. Numbers are copied from those files.

## 1. Why a GGUF-native editor

OpenWSP stores edits as diffs against floating-point safetensors and verifies base tensors by hash. The studied checkpoint exists only as `gemma-4-e4b-it-P4-Q4_K_M.gguf` (SHA-256 `0866945cb718a70c852a202214d9dd1990bb25db5f1b7188cc644f2708894a44`). Its tensor mix is 336 Q4_K, 44 Q6_K, 339 F32 and 1 F16 across 720 tensors. The architecture is `gemma4` with 42 blocks, residual width 2,560 and feed-forward width 10,240.

`gguf_wsp.py` therefore edits the GGUF directly, using the `gguf` Python package that ships with llama.cpp.

## 2. The quantization finding

A rank-one edit of a few tenths of a percent of a tensor's norm is smaller than one Q4_K quantization step. We measured how much of a requested edit survives (target: `blk.20.ffn_down.weight`, MLX layer-20 direction):

| Method | Gain | Fraction of intended projection that survives | Cosine(intended, effective) |
|---|---:|---:|---:|
| Native llama.cpp Q4_K requantization | 1.05 | 0.0155 | 0.021 |
| Fixed original Q4_K codebooks (only 4-bit codes change) | 1.40 | 0.0105 | 0.078 |
| Promote the one tensor to F32 | 1.05 | 1.0000 | > 0.9999999999 |

Raw reports: `results/neuroticism-gain-*-dry-run.json`, `results/neuroticism-gain-*-fixed-dry-run.json`, `results/neuroticism-gain-1.05-f32-dry-run.json`. The fixed-codebook no-op (gain 1.00) is byte-identical to the source, so the loss comes from quantization-cell size and not from requantization drift.

**Chosen method: selective F32 promotion** (`--requantization promote-f32`, the default). One tensor is dequantized with `gguf.dequantize`, edited in float32, and stored as F32. The output is about 90 MB larger (a 14.7 MB Q4_K tensor becomes a 104.9 MB F32 tensor). Every build verifies, after rewrite, that metadata is semantically equal, tensor order and shapes match, and all other tensor payloads (5,304,719,528 bytes across 719 tensors) are byte-identical.

### Matched promoted control

Promotion alone changes the storage type and therefore the matrix-multiply kernel. A gain-1.00 build of the same tensor (`*-control-promoted-f32.gguf`) contains exactly the dequantized Q4 values and no edit. **All comparisons are edited-vs-promoted-control**, never edited-vs-original-Q4. In an early pilot the promoted control already produced different deterministic text than the original Q4 model.

## 3. The edit: directional gain

For a projection `y = W x` (W of shape `[2560, 10240]` for `ffn_down`) and a unit direction `d` in output space:

```
W' = W + (g − 1) · d · (dᵀ W)      so that      dᵀ W' = g · dᵀ W
```

This multiplies the component of the projection's output along `d` by `g` and is exactly rank one. It needs no separately captured trigger. `gguf_wsp.py --coefficient C --trigger-direction t` instead adds `C · d · tᵀ` for an explicit trigger `t`; that mode was implemented and tested only on synthetic data and was not used for any reported result.

Safety rails: `--max-relative-change` bounds `‖ΔW‖_F / ‖W‖_F` (default 0.01; raised explicitly to 0.3–0.5 for the gain-8, −6 and random builds). Non-finite values, shape changes, GGUF byte-order mismatches and empty metadata arrays are refused. The source file is never written; output goes to a temp file and is renamed only after validation.

### Known approximation

In Gemma 4's graph (`src/models/gemma4.cpp`), `ffn_down` output (`ffn_out`) passes through `ffn_post_norm`, an RMS norm with per-channel weights, before being added to the residual stream. Directions in this study were measured **after** that point (the residual stream) and applied **before** it (the `ffn_down` output). Consequences:

- The edit does not add `d` to the residual; it rescales one pre-norm component, and the RMS normalization and per-channel weights then remap it.
- The reported "internal actuation" is therefore an empirical effect, not a derived one.
- A principled fix would map `d` through the post-norm weights and the RMS scale. This was not done.

The random-direction and sign-reversal controls (`results/BEHAVIOR_FINDINGS.md`) show the effect is direction-specific despite this mismatch.

## 4. Layer conventions

| Name | Meaning |
|---|---|
| SAE module output layer `N` | Output of Hugging Face module `model.language_model.layers.N`; SAE hook point |
| llama.cpp layer input `N+1` | The same tensor, captured by `p4_residual_extract` |
| GGUF `blk.N.ffn_down.weight` | Down projection inside block N, whose output joins the residual stream (after `ffn_post_norm`) before block N's output |

All "layer 21" and "layer 35" results use SAE output layer N, captured at llama input N+1, and edit `blk.N.*`. The older MLX directions are labeled layer 15/20 by the sibling study and were captured differently (see below).

## 5. Direction (CAA) construction

1. `p4_residual_extract --batch-input … --sae-module-output-layers 21,35` runs each text through the pinned GGUF, drops the first (BOS) token row, and averages the remaining token residuals per text.
2. `build_caa_from_means.py` takes the high-minus-low difference of class means and normalizes it. Each text has equal weight.

Construction set: `neuroticism.high[0:50]` and `neuroticism.low[0:50]` from `inputs/caa_contrast_texts.json`. Held-out set: indices 100–149 (never used to build a direction). Projection diagnostics in `results/p4-neuroticism-caa-layers-21-35.json` use the construction texts and are in-sample.

**Differences from the sibling study:** the original MLX directions were built on an abliterated base plus LoRA adapters at layers 15 and 20, and unit-normalized in the same way. Their cosine with the new P4 layer-21 direction is 0.302.

## 6. SAE decomposition

`sae_decompose.py` ranks decoder rows by |cosine| with the direction, takes the top-k rows, and solves least squares to reconstruct the direction. It reports reconstruction cosine, and counts how many top-k features lie in the first 2,048 and 16,384 features (the Matryoshka prefixes) against the uniform expectation, with an exact hypergeometric tail p-value.

SAE facts (`saes/MANIFEST.json`): 65,536 features, decoder rows unit norm, no activation normalization, `apply_b_dec_to_input=true`. Decomposition uses decoder geometry only; it does not run the SAE encoder on activations, so reconstruction quality on real P4 activations (variance explained) has **not** been validated.

**Why "top-k by cosine" and not a sparse-coding solve:** it matches the sibling study's feature-ranking style and is cheap. It is not optimal; a greedy or lasso solve could reach higher cosine at the same k.

### Experiment A sparse-direction comparison

The layer-35 `k32_unit` and `k128_unit` reconstructions were each used as `d` in the same directional-gain equation at gain 8. This tests whether a direction represented by fewer SAE decoder components preserves behavioral actuation. It does not create a sparse weight delta. For every arm, `d(dᵀW)` is a rank-one matrix that generally has nonzero values throughout the selected tensor, and F32 promotion stores the full 104,857,600-byte payload.

Edit size is measured against the same dequantized base tensor using both `‖ΔW‖_F` and `‖ΔW‖_F / ‖W‖_F`. The dense, top-32, and top-128 gain-8 delta norms were 11.2840, 11.0646, and 10.9766, respectively. Thus the SAE reconstructions reduced delta norm by only 1.9% and 2.7%, not by factors of 32 or 128. Full results are in `results/EXPERIMENT_A_FINDINGS.md`.

### Experiment B1 sparse-parameter comparison

Experiment B1 starts from the dense layer-35 gain-8 delta and retains a fixed fraction of entries selected globally by absolute magnitude:

```text
ΔW_sparse = M ⊙ ΔW_dense
```

`gguf_wsp.py --delta-top-fraction F` keeps exactly `ceil(F · ΔW.size)` entries. Retained values are not rescaled. The report records selected and nonzero parameter counts, the realized fraction, and the fraction of the dense delta norm retained.

The tested fractions were 100%, 50%, 25%, 10%, and 5%. They modify 26,214,400, 13,107,200, 6,553,600, 2,621,440, and 1,310,720 logical tensor entries. The corresponding retained delta norms were 100.0%, 99.5%, 96.5%, 88.2%, and 80.0%. All checkpoints still store the complete selected tensor as F32, so this is parameter-update sparsity rather than checkpoint storage compression. Full results are in `results/EXPERIMENT_B1_FINDINGS.md`.

### Experiment B1.1 mask-location controls

The editor also supports `--delta-mask-selection bottom` and deterministic `random` selection with `--delta-mask-seed`. `--delta-target-norm` optionally rescales a masked update after support selection. B1.1 compares the top 5% with random 5% (seed 12345), the same random support rescaled to the top-5% norm, the bottom 5%, and the top 1%.

The norm-matched random and top-5% arms both modify 1,310,720 entries and have delta Frobenius norm 9.0233. The random arm's pre-rescaling norm is 2.5272, requiring a 3.5705× scale. The bottom 5% has norm 0.0144, and the top 1% has norm 6.6906. Full results are in `results/EXPERIMENT_B11_FINDINGS.md`.

### Experiment B1.2 thresholds and structured supports

B1.2 extends global thresholds through 3%, 2%, 0.5%, and 0.1%, replicates random-mask controls over five fixed support seeds, and adds four exact-size structured masks. Row and column masks rank marginal squared delta energy. Block masks rank non-overlapping 64×64 block energy. The Cartesian mask uses the top 20% of rows crossed with the top 25% of columns. Every structured arm modifies exactly 5% of entries. Build reports preserve region indices and overlap with global top 5%.

The evaluation uses 20 new prompts frozen before generation. Its preregistered relative non-inferiority contrast is `(top5 - control) - 0.75 × (dense - control)`, paired over three-way-common prompts. The fifth percentile of 10,000 prompt bootstrap means is the one-sided 95% lower bound. Full design and results are in `docs/EXPERIMENT_B12_PREREGISTRATION.md` and `results/EXPERIMENT_B12_FINDINGS.md`.

### Experiment B1.3 magnitude-preserving controls

B1.3 preserves the exact top-5% magnitude multiset and norm while perturbing support location, value-to-coordinate pairing, signs, or fine locations inside row/column energy strata. Each feasible family uses construction seeds 71001–71003. The global top support is a Ferrers/chain bipartite graph, so no legal ordinary double-edge swap exists that preserves every row and column support degree; that preregistered arm was classified infeasible before generation.

Bootstrap RNG streams are derived from the base seed and an analysis identity hash. Consequently, model and pairwise intervals no longer depend on model ordering or which other comparisons appear in the scoring command. Full design and results are in `docs/EXPERIMENT_B13_PREREGISTRATION.md` and `results/EXPERIMENT_B13_FINDINGS.md`.

## 7. Behavioral evaluation

- Prompts: 20 neutral situational prompts (`prompts/neuroticism_behavior_20.json`), each prefixed with a neutral OCEAN tag at `N=0.50`.
- Sampling: temperature 0.7, 120 max tokens, seeds 11, 22, 33, 44, 55, thinking disabled, via `llama-server`.
- Probes: `train_trait_probes.py` fits one logistic regression per trait (high vs low) on `BAAI/bge-small-en-v1.5` embeddings, training on texts 0–99 and 150–199 and validating on 100–149. All validation AUCs are ≥ 0.976, but length-only AUC is also high (0.95 for neuroticism), so high AUC mostly reflects genre separability.
- Scoring (`score_behavior.py`): outputs with a length-cap finish, repetition, or near-empty text are excluded (reported as degeneration rate). Probe scores are standardized by the control's standard deviation. Per-prompt means over seeds are differenced against the control; intervals are bootstrap over prompts (10,000 resamples). A length-adjusted estimate regresses probe score on an arm indicator and log word count. Optional `--paired-comparison LEFT,RIGHT` arguments directly bootstrap the neuroticism difference between two arms over prompts with nondegenerate observations in both. A difference interval does not establish equivalence or non-inferiority without a specified preservation margin.
- Specificity: neuroticism shift minus the largest other-trait shift.

## OpenWSP path (not used for results)

`rank_one_edit.py` builds an OpenWSP-format edit for safetensors checkpoints. It was written before the GGUF-only constraint became clear, smoke-tested on a synthetic tensor, and is kept for anyone who recovers the original weights. It requires `pip install -e <openwsp>`.

## Environment

Python 3.11, numpy 2.4, torch 2.15 (CPU, via sentence-transformers), llama.cpp master snapshot of 2026-12-06 (version string 1.1.1-dev, ggml 1.2.0), GCC 11.5, CMake 3.22. Details of the llama.cpp snapshot are in `vendor/README.md`.
