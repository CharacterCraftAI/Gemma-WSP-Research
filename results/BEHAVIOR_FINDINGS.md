# Behavioral Findings (P4 GGUF, layer-35 `ffn_down`)

## Design

- Base: pinned P4 Q4_K_M GGUF. Only `blk.35.ffn_down.weight` is promoted to F32; the other 719 tensor payloads are byte-identical (verified for every build).
- Edit: directional gain `W' = W + (g-1)·d·(dᵀW)` with `d` the exact P4 layer-35 neuroticism CAA direction (built from texts 0-49 per class).
- Control: same tensor promoted with gain 1.00, so storage-type/kernel effects cancel.
- Behavior: 20 neutral situational prompts × 5 seeds (11,22,33,44,55), temperature 0.7, 120 max tokens, 100 generations per model.
- Scorer: replacement logistic probes (one per trait, bge-small embeddings) trained on contrast texts 0-99 and 150-199. Scores are standardized by the control's spread. Intervals are paired bootstrap over prompts (10,000 resamples), averaging seeds within prompt. Degenerate outputs (length cap, repetition, near-empty) are excluded from scoring.

## Held-out internal result (texts 100-149, not used to build `d`)

| Model | High-low gap increase vs control | Relative | 95% CI (relative) |
|---|---:|---:|---|
| control gap | 10.74 | | |
| dense gain 1.20 | +0.42 | +3.9% | [2.8%, 5.0%] |
| SAE top-32 gain 1.20 | +0.22 | +2.0% | [1.5%, 2.6%] |
| dense gain 8 | +9.67 | +90% | not bootstrapped |

The direction generalizes (held-out d = 1.38, in-sample 2.89).

## Behavioral result

| Arm | Weight change | Neuroticism shift (sd) | 95% CI | Rank | Specificity | Length-adjusted |
|---|---:|---:|---|---:|---:|---:|
| dense gain 1.20 | 0.36% | −0.05 | [−0.20, +0.11] | 4/8 | −0.03 | −0.11 |
| SAE top-32 gain 1.20 | 0.35% | +0.03 | [−0.15, +0.19] | 1/8 | +0.09 | +0.03 |
| **dense gain 8** | 12.7% | **+0.45** | **[+0.17, +0.74]** | **1/8** | **+0.40** | **+0.47** |
| random direction, gain 8 | 13.8% | −0.04 | [−0.21, +0.14] | 4/8 | −0.07 | −0.09 |
| sign-reversed (gain −6) | 12.7% | −0.31 | [−0.53, −0.07] | 8/8 | −0.77 | −0.40 |

Degeneration rate: control 12%, dense-8 12%, random-8 11%, reversed 6%. Mean length: 19.0, 16.8, 19.2, 19.8 words.

## What this supports

1. **Dose explains the earlier null.** A gain of 1.20 shifts the layer-35 projection by about 0.6 units against residual norms near 200, far below the 0.15-0.45×norm steering doses in the original study. Gain 1.20 gave no detectable text effect; gain 8 did.
2. **The effect is direction-specific.** A random direction with matched weight change gave no shift. The exactly reversed edit moved neuroticism the opposite way and moved agreeableness and conscientiousness up.
3. **A persistent weight program reproduces an activation-steering-like effect without a runtime hook**, in a model whose original safetensors no longer exist.

## Caveats

- The probe is a replacement trained on 200+200 texts per trait, not the original corpus probe. Neuroticism length-only AUC on validation was 0.95, so the probe partly separates text genres. The length-adjusted estimate (+0.47 sd) argues against pure length effects but does not remove style confounds.
- At gain 8, agreeableness, conscientiousness, extraversion and openness fall by 0.34-0.42 sd. The reversed edit moves agreeableness and conscientiousness the other way. This may be genuine trait covariance (an anxious-affect axis) or probe overlap; this study cannot separate them. Specificity is positive only relative to the dark-triad traits and the unaffected ones.
- 20 prompts, one layer, one tensor, one random direction, one seed schedule, no multiple-comparison correction across 8 traits.
- Gain 8 was chosen after gain 1.20 gave a null on the same 20 prompts. This is dose-finding on the evaluation prompts, so the gain-8 result is exploratory, not confirmatory. Layer 35 was also chosen without comparing other layers.
- The edit acts on `ffn_down` output before `ffn_post_norm` while the direction was measured on the residual stream after it; see `docs/METHODS.md`. The neuroticism interval excludes zero by a margin that would survive a Bonferroni factor of 8 only marginally.
- No human or independent-LLM judge has read the outputs. Samples show some oddities (for example repeated-token loops in one output), so qualitative review is still needed.
- A 12.7% relative change in a single tensor is large. Capability retention was not measured.
- The held-out set measures internal projection only. Behavior was measured on new prompts but with the same dev-built direction, which is the intended design.

## Next steps

1. Dose-response at gains 2, 4, 6, 8, 12 to check monotonicity and find the degeneration threshold.
2. At least three random-direction controls.
3. Independent judge (a second embedding model and an LLM-as-judge read) and manual reading of 50 outputs per arm.
4. Capability check: neutral-text perplexity and a small instruction-following set.
5. Spread the edit across layers 30-35 to reduce per-tensor change.
6. Replicate with the other seven traits.
