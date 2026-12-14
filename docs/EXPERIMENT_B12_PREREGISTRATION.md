# Experiment B1.2 preregistration: structured support and sparsity thresholds

Status: frozen before any B1.2 behavioral generation or scoring. This is an internal preregistration, not an external registry entry.

## Fixed evaluation data and runtime

- Prompts: the 20 new prompts in `prompts/neuroticism_behavior_b12_20.json`. None appeared in B1 or B1.1.
- Generation seeds: 11, 22, 33, 44, and 55.
- Sampling: temperature 0.7, 120-token cap, context size 2048, thinking disabled.
- Target: `blk.35.ffn_down.weight`, dense P4 layer-35 CAA direction, gain 8.
- Scorer and degeneration filter: unchanged from B1/B1.1.
- Bootstrap: 10,000 prompt resamples, seed 20261206.

No B1.2 generations will be inspected before all arm definitions, prompts, random-mask seeds, and inferential rules below are fixed.

## A. Global top-magnitude support threshold

Evaluate global top-absolute-delta masks retaining:

- 5%
- 3%
- 2%
- 1%
- 0.5%
- 0.1%

The promoted control and full dense gain-8 arm are included. The threshold analysis is exploratory. The collapse point is described from neuroticism shift, interval, specificity, degeneration, and update norm; no threshold is selected post hoc as a confirmatory result.

## B. Random-support replication

Use five independently generated 5% supports from NumPy `default_rng(seed).choice(..., replace=False)` with seeds fixed now:

- 12345
- 23456
- 34567
- 45678
- 56789

For every support, evaluate both its unscaled retained values and the same support rescaled to the global top-5% delta Frobenius norm, 9.02333357149193. Compare each with the single global top-5% arm generated on the same new prompts.

These ten random-arm comparisons are exploratory. The report will show every seed, not select the strongest or weakest mask. No claim of generalization will be based on only the original seed-12345 result.

## C. Structured 5% supports

All structured supports retain exactly 1,310,720 entries, or 5% of the `[2560, 10240]` tensor. Region scores are computed from squared entries of the unmasked dense gain-8 delta.

- **Row-wise:** retain all 10,240 entries in the 128 rows with largest row energy.
- **Column-wise:** retain all 2,560 entries in the 512 columns with largest column energy.
- **Block-wise:** partition the tensor into 64×64 non-overlapping blocks and retain all entries in the 320 blocks with largest block energy.
- **Cartesian 2D:** retain the Cartesian product of the 512 highest-energy rows (20%) and 2,560 highest-energy columns (25%).
- **Global comparator:** the existing global top-magnitude 5% support.

Structured arms are not rescaled. Reports will preserve selected row, column, or block indices and overlap with the global top-5% support. This analysis is exploratory.

## Primary non-inferiority test

The only confirmatory B1.2 comparison is global top 5% versus dense gain 8 on the new prompts.

Acceptable retention is fixed at 75% of the average dense-versus-control neuroticism effect. For every prompt with a nondegenerate observation in the top-5%, dense, and control arms, define:

```text
x_p = [(top5_p - control_p) - 0.75 × (dense_p - control_p)] / control_SD
```

The estimand is the mean of `x_p` over the three-way-common prompt population. The hypotheses are:

```text
H0: mean(x_p) <= 0
H1: mean(x_p) > 0
```

Use a one-sided alpha of 0.05. Resample the paired prompt contrasts 10,000 times and use the fifth percentile as the 95% lower confidence bound. Declare non-inferiority only if that bound is strictly above zero.

### Assay-sensitivity and damage gates

The non-inferiority result is interpretable only if all conditions hold:

1. On the same three-way-common prompts, the dense-minus-control average is positive and its two-sided prompt-bootstrap 95% interval excludes zero.
2. At least 15 of 20 prompts remain in the three-way complete-case population.
3. Top-5% degeneration does not exceed control by more than five percentage points.

If any gate fails, report the non-inferiority test as inconclusive even if its lower bound is positive. This test concerns retention of the average dense effect, not per-prompt effect ratios.

## Multiplicity and reporting

The non-inferiority test above is the only confirmatory hypothesis and therefore receives no multiplicity adjustment. All threshold, random-support, structured-support, trait-rank, specificity, and pairwise difference analyses are explicitly exploratory. Their intervals are descriptive and will not be presented as family-wise confirmatory evidence.

Every attempted arm will be reported. No arm, seed, prompt, or mask will be dropped because of its result. Generation-level degeneration exclusions follow the existing fixed rule; complete-case prompt counts will be reported for paired analyses.
