# Experiment B1.3: Magnitude-preserving location controls

## Status and design

The design was frozen in `docs/EXPERIMENT_B13_PREREGISTRATION.md` and pushed before behavioral generation. B1.3 reuses the already analyzed B1.2 prompts as an exploratory mechanism screen.

Every feasible control starts from the exact global top-5% update:

- 1,310,720 nonzero entries;
- delta Frobenius norm 9.0233;
- identical absolute-value multiset;
- three fixed construction seeds: 71001, 71002, 71003.

The sweep contains 15 arms and 1,500 generations: promoted control, dense, original top 5%, and three variants from each of four feasible control families.

The preregistered row/column-degree-preserving rewiring arm was infeasible. The top-5% support is a Ferrers/chain bipartite graph with nested neighborhoods. An implementation attempted 13,107,200 candidate double-edge swaps and found zero legal swaps, so the row and column degree sequence cannot be randomized by ordinary 2-switches. This was documented before behavioral generation, and no replacement arm was added.

## Reference effects

| Arm | Neuroticism shift | 95% CI | Degeneration |
|---|---:|---:|---:|
| dense gain 8 | +0.289 sd | [+0.044, +0.525] | 8% |
| original top 5% | +0.223 sd | [+0.009, +0.441] | 5% |

These are the same generations and point estimates as B1.2. Confidence intervals use analysis-identity-derived bootstrap streams, so they no longer depend on model or comparison ordering in a score command.

## Magnitude-preserving controls

### Random relocation of exact top values

This control moves the exact signed top-5% value multiset to uniformly random coordinates. Support overlap with original top 5% is approximately 5%.

| Construction seed | Neuroticism shift | 95% CI | Top 5% minus control arm | Paired 95% CI | Degeneration |
|---:|---:|---:|---:|---:|---:|
| 71001 | -0.033 sd | [-0.324, +0.236] | +0.210 sd | [-0.071, +0.476] | 15% |
| 71002 | -0.019 sd | [-0.271, +0.245] | +0.242 sd | [-0.058, +0.505] | 15% |
| 71003 | -0.127 sd | [-0.263, +0.007] | +0.323 sd | [+0.066, +0.590] | 13% |
| mean | -0.060 sd | descriptive | +0.259 sd | descriptive | — |

Preserving the complete signed-value distribution and norm does not preserve the effect when values move to arbitrary coordinates.

### Value shuffle on fixed top support

This control keeps every top-5% coordinate but randomly permutes the exact signed values among them.

| Construction seed | Neuroticism shift | 95% CI | Top 5% minus control arm | Paired 95% CI | Degeneration |
|---:|---:|---:|---:|---:|---:|
| 71001 | +0.073 sd | [-0.159, +0.288] | +0.151 sd | [-0.083, +0.377] | 8% |
| 71002 | -0.149 sd | [-0.403, +0.076] | +0.373 sd | [+0.111, +0.616] | 13% |
| 71003 | -0.104 sd | [-0.405, +0.203] | +0.328 sd | [-0.035, +0.655] | 8% |
| mean | -0.060 sd | descriptive | +0.284 sd | descriptive | — |

Support alone is insufficient. The association between each retained value and its particular coordinate matters.

### Sign shuffle on fixed top support

This control keeps support and every per-coordinate absolute magnitude, while permuting the original sign vector.

| Construction seed | Neuroticism shift | 95% CI | Top 5% minus control arm | Paired 95% CI | Degeneration |
|---:|---:|---:|---:|---:|---:|
| 71001 | -0.171 sd | [-0.348, +0.026] | +0.394 sd | [+0.162, +0.629] | 16% |
| 71002 | -0.125 sd | [-0.404, +0.149] | +0.349 sd | [+0.070, +0.657] | 12% |
| 71003 | -0.130 sd | [-0.322, +0.051] | +0.353 sd | [+0.155, +0.549] | 9% |
| mean | -0.142 sd | descriptive | +0.365 sd | descriptive | — |

All three paired intervals exclude zero. Correct sign assignment is necessary in this sample even when support and per-coordinate magnitudes are unchanged.

### Factor-stratified relocation

This control preserves the exact signed-value multiset and the original support counts within a 10×10 grid of row-energy and column-energy rank strata. It retains approximately 72.5% support overlap with original top 5%.

| Construction seed | Neuroticism shift | 95% CI | Top 5% minus control arm | Paired 95% CI | Degeneration |
|---:|---:|---:|---:|---:|---:|
| 71001 | -0.238 sd | [-0.456, -0.033] | +0.462 sd | [+0.193, +0.727] | 14% |
| 71002 | -0.223 sd | [-0.428, -0.015] | +0.446 sd | [+0.196, +0.690] | 14% |
| 71003 | -0.099 sd | [-0.376, +0.204] | +0.323 sd | [-0.063, +0.673] | 15% |
| mean | -0.187 sd | descriptive | +0.410 sd | descriptive | — |

Coarse row/column energy location and high support overlap are not sufficient. Fine coordinate placement and coordinate-value pairing remain important.

## Interpretation

B1.3 strengthens the coordinate-specific interpretation of B1–B1.2:

1. **Numerical mass is not sufficient.** Every arm has the exact top-5% magnitude multiset and norm.
2. **Support location matters.** Random relocation removes the positive effect.
3. **Support alone is not sufficient.** Shuffling values within unchanged support removes the effect.
4. **Sign assignment matters.** Sign shuffling is the most consistent fixed-support disruption.
5. **Coarse factor geometry is not sufficient.** Factor-stratified controls retain about 72.5% of original coordinates but have negative mean estimates.
6. **The support has rigid combinatorial structure.** Exact row/column-degree-preserving 2-switch randomization is impossible because the thresholded outer product forms a chain graph.

The useful sparse update therefore appears to depend on a precise signed value-to-coordinate pattern, not merely a sparse set of large parameters.

## Limitations

B1.3 is exploratory and reuses B1.2 prompts. Individual intervals are unadjusted for the twelve control comparisons. Three construction seeds per family characterize initial variability but do not support a population-level mask claim. The outcome still relies on the replacement embedding probe. The next stage must test a fixed subset of these controls on a larger new prompt set with independent judges.

## Artifacts

- Frozen design and feasibility amendment: `../docs/EXPERIMENT_B13_PREREGISTRATION.md`
- Progress log: `../docs/EXPERIMENT_ROADMAP_PROGRESS.md`
- Raw sweeps: `b13-behavior-*.json` (15 files, 100 generations each)
- Merged sweep: `experiment-b13-magnitude-controls-sweep.json`
- Score report: `experiment-b13-magnitude-controls-scores.json`
- Checkpoint manifest: `experiment-b13-checkpoint-manifest.json`
- Build reports: `p4-n35-dense-gain-8-top05-*-s7100*-f32.json`
