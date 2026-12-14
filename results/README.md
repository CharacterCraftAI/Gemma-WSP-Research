# results/

Every output of the study, committed so any stage can be inspected or re-run independently. Start with the eight findings documents.

> Reports record the absolute paths of the original sandbox (`/projects/sandbox/...`). Treat them as labels, not as locations.
> `trait_probes.pkl` is intentionally absent (pickles run code on load). Regenerate it with `train_trait_probes.py`.

## Findings (read these first)

| File | Covers | Status |
|---|---|---|
| `EXPERIMENT_B13_FINDINGS.md` | Exact-value relocation, fixed-support value/sign shuffles, and factor-stratified controls | Current; magnitude-preserving location result |
| `EXPERIMENT_B12_FINDINGS.md` | New-prompt replication, thresholds, five random supports, structured masks, and 75% non-inferiority | Current; preregistered sparse-support result |
| `EXPERIMENT_B11_FINDINGS.md` | Top, random, norm-matched random, bottom, and top-1% parameter masks | Current; mask-location result |
| `EXPERIMENT_B1_FINDINGS.md` | Dense gain-8 update with global top-50%, 25%, 10%, and 5% parameter masks | Current; sparse-parameter result |
| `EXPERIMENT_A_FINDINGS.md` | Gain-8 dense, SAE top-32, SAE top-128, random, and promoted-control comparison | Current; sparse-vs-dense result |
| `BEHAVIOR_FINDINGS.md` | Behavioral results, controls, caveats | Current; headline results |
| `SAE_FINDINGS.md` | SAE artifacts, exact-layer directions, prefix enrichment, internal actuation | Current; its "Required confirmation" list is partly done (held-out internal actuation is in `p4-n35-heldout-*`) |
| `PILOT_FINDINGS.md` | Quantization comparison and the first layer-20 pilot | Historical; its "next decision gate" list is superseded |

## File groups

Naming: `neuroticism-*` files belong to the early **layer-20** pilot (a direction from the sibling study). `p4-*` files use directions built **on P4**. `n35` means the edit targets block 35.

### Build reports (one per checkpoint)

Format `gemma-wsp.gguf-selective-edit`. Fields include source/output SHA-256, tensor, gain, intended relative weight change, effective-edit cosine, and rewrite validation. Aggregated in `../models/MANIFEST.json`.

- Exported: `neuroticism-control-promoted-f32.json`, `neuroticism-gain-{1.05,1.20,1.40}-f32.json`, `neuroticism-sae21-k32-gain-1.20-f32.json`, `p4-n35-control-promoted-f32.json`, `p4-n35-dense-gain-{1.20,8,neg6}-f32.json`, `p4-n35-sae-k32-gain-{1.20,8}-f32.json`, `p4-n35-sae-k128-gain-8-f32.json`, `p4-n35-random-gain-8-f32.json`, `p4-n35-dense-gain-8-mask{50,25,10,05,01}-f32.json`, `p4-n35-dense-gain-8-{random05-seed12345,random05-normtop05-seed12345,bottom05}-f32.json`.
  - The random and `neg6` builds used `--skip-file-hashes`; their hashes were computed afterwards and are in the manifest.
- Dry runs (`*-dry-run.json`): measure an edit without writing a GGUF. The quantization study is here:
  - `neuroticism-gain-{1.05,1.10,1.20,1.40}-dry-run.json`: native Q4_K requantization.
  - `neuroticism-gain-{1.00,1.10,1.20,1.40}-fixed-dry-run.json`: fixed-codebook requantization.
  - `neuroticism-gain-1.05-f32-dry-run.json`, `neuroticism-control-promoted-f32-dry-run.json`: F32 promotion.
  - `p4-n21-*-dry-run.json`, `p4-n35-*-dry-run.json`, `neuroticism-sae21-k32-*-dry-run.json`: dry runs before building.

### Directions and SAE decompositions

| Files | Content |
|---|---|
| `p4-neuroticism-first-50-caa-means-layers-21-35.{json,*.npy}` | P4 residual means for 50 high + 50 low texts (rows 0–49 high, 50–99 low), SAE layers 21 and 35 |
| `p4-neuroticism-caa-layers-21-35.{json,npz}` | The P4 directions (`neuroticism_21`, `neuroticism_35`), class means, projection diagnostics, cosines to the MLX directions |
| `p4-neuroticism-{21-sae21,35-sae35}.{json,npz}` | Top-k decompositions of each direction through its matching SAE; npz holds `k{8,32,128}_{indices,coefficients,reconstruction,unit}` |
| `neuroticism-20-via-sae21.{json,npz}` | Early analysis: MLX layer-20 direction through the layer-21 SAE (adjacent layers; exploratory) |
| `random_direction_seed777.npz` | The random unit vector used for the random control (`numpy.random.default_rng(777).standard_normal(2560)`, normalized) |

### Extraction outputs

Each extraction writes a `*.json` manifest (prompt IDs, token counts, layer mapping) plus `*.sae-output-layer-N.llama-input-M.npy` arrays (`float32`, `[n_prompts, 2560]`).

| Prefix | Content |
|---|---|
| `p4-n35-{control,dense,sparse}-contrast-means` | Construction texts through the control and the gain-1.20 edits (layer 35 only). In-sample. |
| `p4-n35-heldout-{control,dense,sparse,dense8}` | Held-out texts (indices 100–149) through the control and the dense, sparse, and gain-8 edits. |
| `p4-hello-sae-layers-21-35`, `p4-batch-validation-layers-21-35`, `p4-single-validation-second-prompt` | Extractor validation (single-prompt mode, batch mode, and the equality check between them) |

### Internal actuation

| File | Content |
|---|---|
| `p4-n35-internal-actuation.json` | Construction-set projection gap, control vs gain-1.20 dense and sparse (in-sample) |
| `p4-n35-heldout-internal-actuation.json` | Same on held-out texts; reproducible with `evaluate_internal_actuation.py` |

### Generation sweeps and scores

A sweep file holds every generation (text, finish reason, token usage), model hashes, prompts and sampling config.

| Files | Models | Prompts | Notes |
|---|---|---|---|
| `neuroticism-generation-sweep.json` | layer-20 control and gains 1.05, 1.20, 1.40 | 6 | Pilot; temperature 0, one seed |
| `neuroticism-dense-vs-sparse-pilot.json`, `p4-n35-dense-vs-sparse-pilot.json` | control, dense, sparse at gain 1.20 (layer 20, layer 35) | 6 | Pilots; temperature 0, one seed |
| `p4-n35-behavior-{control,dense,sparse,dense8,random8,reversed}.json` | one model each (`dense` and `sparse` are gain 1.20; `dense8` is gain 8; `reversed` is gain −6) | 20 | Behavioral study; 5 seeds, temperature 0.7 |
| `p4-n35-behavior-sweep.json` | control + dense + sparse (gain 1.20) | 20 | Merged |
| `p4-n35-behavior-controls-sweep.json` | control + dense8 + random8 + reversed | 20 | Merged; basis of the headline table |
| `p4-n35-behavior-dose8-sweep.json` | control + dense8 | 20 | Subset of the above |
| `p4-n35-behavior-scores.json` | Scores for the gain-1.20 arms | | Source of the gain-1.20 rows |
| `p4-n35-behavior-controls-scores.json` | Scores for gain 8, random, reversed | | Source of the gain-8, random and reversed rows |
| `p4-n35-behavior-dose8-scores.json` | Scores for gain 8 alone | | Same numbers as in the controls scores |
| `p4-n35-behavior-{dense2,dense4,dense6,dense12,random778,random779}.json` | Gains 2, 4, 6, 12 (dense) and two more random controls (seeds 778, 779) | 20 | Behavioral study, 5 seeds |
| `p4-n35-behavior-{sae32-8,sae128-8}.json` | SAE top-32 and top-128 gain 8 | 20 | Experiment A raw sparse arms, 5 seeds |
| `experiment-a-sparse-dense-sweep.json` / `-scores.json` | Control + dense gain 8 + SAE top-32 gain 8 + SAE top-128 gain 8 + random seed-777 gain 8 | 20 | Experiment A, 500 generations; reuses the three existing comparison arms exactly |
| `b1-behavior-{control,dense100,mask50,mask25,mask10,mask05}.json` | Promoted control, dense gain 8, and global top-magnitude masks retaining 50%, 25%, 10%, or 5% of delta entries | 20 | Experiment B1 raw arms, 5 seeds each |
| `experiment-b1-parameter-sparsity-sweep.json` / `-scores.json` | All six B1 arms | 20 | Experiment B1, 600 newly generated responses |
| `b11-behavior-{random05,random05-normtop05,bottom05,top01}.json` | B1.1's four new mask-location controls | 20 | 5 seeds each; control and top-5% reused from B1 |
| `experiment-b11-mask-controls-sweep.json` / `-scores.json` | Control + top 5% + four B1.1 controls | 20 | Experiment B1.1, 600 generations total |
| `b12-behavior-*.json` | 22 B1.2 arms on the new held-out prompt set | 20 | 100 generations per arm; 2,200 total |
| `experiment-b12-structured-support-sweep.json` / `-scores.json` | Control, dense, six thresholds, ten random arms, and four structured masks | 20 | Experiment B1.2; includes preregistered non-inferiority result |
| `b13-behavior-*.json` | Control, dense, top 5%, and twelve exact magnitude-preserving controls | 20 | Experiment B1.3, 100 generations per arm |
| `experiment-b13-magnitude-controls-sweep.json` / `-scores.json` | All 15 B1.3 arms | 20 | 1,500 generations; exploratory mechanism screen |
| `stage2-behavior-*.json` / `STAGE2_PROGRESS.json` | Larger independent-validation generation checkpoint | 80 | Six arms complete at 240 each; factor arm paused at 15/240; do not score until complete |
| `p4-n35-behavior-all-arms-sweep.json` / `-scores.json` | Control + every pre-Experiment-A arm (11 arms, 1,100 generations) | 20 | Source of the dose-response table and the random controls |
| `p4-n35-{dense-gain-{2,4,6,12},random{778,779}-gain-8}-f32.json` | Build reports | | |

The control arm is the same 100 generations in every file.

### Capability proxy

`perplexity-wikitext2.json`: WikiText-2 perplexity for the base, control, gains 8 and 12, and one random control. Reproduce with `scripts/run_perplexity.sh`.

### Probes

`trait_probes_validation.json`: per-trait validation AUC and length-only AUC for the replacement probes.

## Reading a score file

`models.<arm>.standardized_shift_vs_control[trait]` is the mean per-prompt difference from control in units of the control's probe-score standard deviation. `bootstrap_ci95_over_prompts` resamples prompts. `paired_model_comparisons` is present when scoring used `--paired-comparison LEFT,RIGHT`; it reports the direct left-minus-right neuroticism difference and prompt-bootstrap interval over prompts with nondegenerate observations in both arms. This difference interval is not an equivalence or non-inferiority test. `neuroticism_specificity` is neuroticism shift minus the largest other-trait shift. `degeneration_rate` and `mean_words` are per arm. Excluded generations are those flagged degenerate (length cap, repetition, near-empty).

`relative_noninferiority_comparisons` reports the three-arm prompt-paired contrast `(test - control) - retention × (reference - control)`. `noninferior_statistical_test` is true only when the one-sided percentile-bootstrap lower bound exceeds zero; experiment-specific assay-sensitivity and damage gates still apply.