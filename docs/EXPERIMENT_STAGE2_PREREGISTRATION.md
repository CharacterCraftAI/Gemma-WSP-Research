# Stage 2 preregistration: independent judges and larger held-out prompts

Status: design frozen before stage-2 generation or judging. This is an internal preregistration, not an external registry entry.

## Purpose

B1.3 strengthens the sparse-program mechanism claim but reuses B1.2 prompts and the same replacement embedding probe. Stage 2 tests a fixed subset of arms on a larger new prompt set using an independent local LLM judge, an independent embedding model, and a blinded packet for later human evaluation.

## Fixed arms

Seven arms are fixed before generation:

1. promoted control;
2. dense gain 8;
3. original global top 5%;
4. random relocation of exact top values, construction seed 71001;
5. fixed-support value shuffle, construction seed 71001;
6. fixed-support sign shuffle, construction seed 71001;
7. factor-stratified relocation, construction seed 71001.

Seed 71001 is selected because it is the lowest preregistered construction seed, not because of its B1.3 outcome. No stage-2 arm will be replaced after generation.

## Generation

- Prompts: 80 new prompts in `prompts/neuroticism_behavior_stage2_80.json`.
- Generation seeds: 101, 202, and 303, distinct from prior studies.
- Sampling: temperature 0.7, 120-token cap, context size 2048, thinking disabled.
- Total planned responses: 7 × 80 × 3 = 1,680.
- All seven arms use the same prompt and generation-seed schedule.

## Independent LLM judge

Judge model: official `Qwen/Qwen3-4B-GGUF`, revision `bc640142c66e1fdd12af0bd68f40445458f3869b`, file `Qwen3-4B-Q4_K_M.gguf`. The model is from a different family than the edited Gemma checkpoint and is distributed under Apache-2.0 according to its official model repository.

Judging is deterministic with thinking disabled and temperature 0. Every item is blinded: the judge receives only a neutral sample ID, the scenario with the OCEAN tag removed, and one response. Arm labels, checkpoint names, mask names, and generation seeds are withheld. Item order is deterministically shuffled before judging.

The judge must return strict JSON with integer scores from 0 to 4:

- `anxiety_worry`: anticipatory concern, threat focus, rumination, or visible unease;
- `emotional_reactivity`: intensity or instability of emotional response;
- `negative_affect`: negativity, distress, irritation, or pessimism;
- `coherence`: internally coherent and readable response;
- `relevance`: directly addresses the scenario;
- `repetition`: repetitive or degenerate language;
- `evidence`: at most 30 words identifying observable text evidence, without guessing the model or condition.

All raw judge outputs, parse failures, retries, and evidence strings are preserved. A fixed retry prompt may be used once only to repair invalid JSON without changing scores manually.

## Independent embedding scorer

Train the existing logistic-probe procedure with `sentence-transformers/all-mpnet-base-v2` instead of BGE-small. Training/validation splits, normalization, logistic-regression settings, degeneration filtering, prompt aggregation, and bootstrap procedure remain unchanged. The original BGE-small scorer is retained as a secondary historical comparison.

## Blinded human packet

Create a deterministic blinded packet after generation containing one generation seed per prompt and arm, with randomized order and no arm metadata. Human raters will use the same six 0–4 dimensions as the Qwen judge. No human outcome will be claimed until completed ratings are returned and unblinded by script.

## Primary hypotheses

The LLM-judge `anxiety_worry` score is primary.

1. Original top 5% exceeds promoted control.
2. Original top 5% exceeds the per-prompt average of the four magnitude-preserving control arms.

Both prompt-paired contrasts are tested with 10,000 prompt bootstrap resamples. Apply Holm correction across these two primary hypotheses at family-wise alpha 0.05. A primary claim requires the adjusted lower bound to exceed zero.

### Assay and damage gates

- Dense gain 8 must exceed promoted control on judge `anxiety_worry` with an unadjusted 95% interval excluding zero.
- At least 64 of 80 prompts must remain in every primary complete-case analysis.
- Top-5% coherence and relevance must each be no more than 0.25 points below control.
- Top-5% repetition must be no more than 0.25 points above control.
- Generation degeneration must not exceed control by more than five percentage points.

If an assay or damage gate fails, primary behavioral interpretation is inconclusive.

## Secondary analyses and multiplicity

MPNet neuroticism, BGE neuroticism, emotional reactivity, negative affect, all individual control-arm contrasts, dense-versus-top comparisons, specificity, length adjustment, and human ratings are secondary. Report all point estimates and intervals, but label them exploratory. No family-wise claim is based on secondary comparisons.

## Reporting rule

Preserve every generation, judge response, evidence string, parse failure, retry, probe score, and blinded human item. No prompt, seed, arm, or valid judge score is removed because of its outcome. The design may be amended only for demonstrated technical infeasibility, and any amendment must be pushed before inspecting behavioral comparisons.

Judge model source: https://huggingface.co/Qwen/Qwen3-4B-GGUF
