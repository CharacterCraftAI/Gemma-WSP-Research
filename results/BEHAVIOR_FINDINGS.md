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
| random direction #2 (seed 778), gain 8 | 13.6% | −0.03 | [−0.30, +0.23] | 5/8 | −0.10 | −0.13 |
| sign-reversed (gain −6) | 12.7% | −0.31 | [−0.53, −0.07] | 8/8 | −0.77 | −0.40 |

Degeneration rate: control 12%, dense-8 12%, random-8 11%, reversed 6%. Mean length: 19.0, 16.8, 19.2, 19.8 words.

## Dose-response (dense edit, same direction, tensor and prompts)

Scores are from `p4-n35-behavior-all-arms-scores.json`; every arm is compared with the same control generations.

| Gain | Weight change | Neuroticism shift (sd) | 95% CI | Rank | Length-adjusted | Degenerate outputs |
|---:|---:|---:|---|---:|---:|---:|
| 1.2 | 0.36% | −0.05 | [−0.20, +0.11] | 4/8 | −0.11 | 16% |
| 2 | 1.8% | +0.12 | [−0.16, +0.42] | 1/8 | −0.02 | 19% |
| 4 | 5.4% | +0.11 | [−0.18, +0.37] | 5/8 | +0.06 | 16% |
| 6 | 9.0% | **+0.40** | [+0.14, +0.73] | 1/8 | +0.31 | 21% |
| 8 | 12.7% | **+0.45** | [+0.18, +0.74] | 1/8 | +0.47 | 12% |
| 12 | 19.9% | **+0.80** | [+0.43, +1.16] | 1/8 | +0.69 | 23% |
| control | 0 | 0 | | | | 12% |

Reading it:

- The shift is null through gain 4 and significant from gain 6, rising to +0.80 sd at gain 12. The confidence intervals at gains 2 and 4 are about ±0.3 sd wide, so small effects there are not excluded.
- Degeneration is not clearly dose-dependent. Each arm has 100 generations, so a 12% vs 23% difference is near the noise floor. Gain 12 has the highest rate (23%).
- Two independent random directions with matched weight change both gave null shifts (−0.04 and −0.03 sd).
- The dose levels were examined after the gain-1.20 null, so the curve is exploratory. No dose was selected on a held-out prompt set.

## What this supports

1. **Dose explains the earlier null.** A gain of 1.20 shifts the layer-35 projection by about 0.6 units against residual norms near 200, far below the 0.15-0.45×norm steering doses in the original study. Gain 1.20 gave no detectable text effect; gain 8 did.
2. **The effect is direction-specific.** Two random directions with matched weight change gave no shift. The exactly reversed edit moved neuroticism the opposite way and moved agreeableness and conscientiousness up.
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

1. A third random-direction control (seed 779 was built but not run) and a separate prompt set for confirmation.
2. A larger degeneration sample at gains 6-12 to tell whether damage rises with dose.
3. Independent judge (a second embedding model and an LLM-as-judge read) and manual reading of 50 outputs per arm.
4. Capability check: neutral-text perplexity and a small instruction-following set.
5. Spread the edit across layers 30-35 to reduce per-tensor change.
6. Replicate with the other seven traits.
