# Experiment B1.3 preregistration: magnitude-preserving location controls

Status: frozen before implementation builds or behavioral generation. This is an internal preregistration, not an external registry entry.

## Purpose

B1.2 showed that global top-5% support outperformed five random supports, including norm-matched variants. Those controls did not preserve the top-5% update's exact value distribution: they retained ordinary dense-delta values and amplified them. B1.3 asks whether the result depends on support location, coordinate-value pairing, sign structure, or coarse row/column magnitude strata while preserving stronger numerical invariants.

## Fixed base program and evaluation

- Source update: layer-35 dense CAA directional-gain update at gain 8.
- Reference sparse program: global top 5%, exactly 1,310,720 entries.
- Evaluation prompts: `prompts/neuroticism_behavior_b12_20.json`.
- Generation seeds: 11, 22, 33, 44, and 55.
- Sampling: temperature 0.7, 120-token cap, context size 2048, thinking disabled.
- Mask-construction seeds: 71001, 71002, and 71003 for every stochastic control family.
- Scorer and degeneration filter: unchanged.

The B1.2 prompts have already been analyzed. B1.3 is therefore an exploratory mechanism-screening experiment, not a held-out confirmation. Controls that remain informative will advance to the larger independent evaluation in the next roadmap stage.

## Arms

The promoted control, dense gain-8, and original top-5% arms are regenerated in the same runtime. Five stochastic control families are built at each of the three fixed mask seeds.

### 1. Random relocation of top values

Take the exact signed values from the top-5% update, choose 1,310,720 destination coordinates uniformly without replacement, and randomly permute the source values onto those destinations.

Preserves support size, exact signed-value multiset, Frobenius norm, and nonzero count. Changes support location and coordinate-value pairing.

### 2. Value shuffle on fixed top support

Keep the original top-5% coordinates and randomly permute the exact signed values among them.

Preserves support, exact signed-value multiset, Frobenius norm, and nonzero count. Changes only coordinate-value pairing.

### 3. Sign shuffle on fixed top support

Keep every top-5% coordinate and its absolute magnitude. Randomly permute the original sign vector among those magnitudes.

Preserves support, per-coordinate magnitudes, Frobenius norm, nonzero count, and total positive/negative sign counts. Changes sign assignment.

### 4. Row/column-degree-preserving rewiring

Treat top-5% support as edges in a bipartite graph between 2,560 output rows and 10,240 input columns. Perform exactly one successful double-edge swap per retained entry. Every swap replaces `(r1,c1),(r2,c2)` with `(r1,c2),(r2,c1)` only when the new edges are absent. Randomly permute the exact source values onto the rewired support.

Preserves support size, every row degree, every column degree, exact signed-value multiset, Frobenius norm, and nonzero count. Changes fine coordinate pairing. Reports must include successful swaps and overlap with original top support.

**Feasibility amendment, frozen before behavioral generation:** implementation attempted 13,107,200 candidate swaps for seed 71001 and found zero legal swaps. The global top support of an outer product is a Ferrers/chain bipartite graph with nested neighborhoods, so its row and column degree sequences leave no ordinary 2-switch freedom. This arm is classified as structurally infeasible and will not be replaced or included in behavioral generation. The failed feasibility check is reported as part of the result rather than silently omitted.

### 5. Factor-stratified relocation

Rank rows and columns independently by dense-delta marginal squared energy and split each axis into ten equal-count rank strata. Record the original top-5% support count in every one of the 100 row-stratum × column-stratum cells. Uniformly sample the same number of coordinates from each cell, then randomly permute the exact source values onto the sampled support.

Preserves support size, the 10×10 coarse factor-energy support histogram, exact signed-value multiset, Frobenius norm, and nonzero count. Changes exact locations within energy strata.

## Analysis

For every arm, report:

- neuroticism shift and prompt-bootstrap interval;
- specificity, rank, length-adjusted shift, and degeneration;
- prompt-paired difference from original top 5%;
- support overlap with original top 5%;
- exact update norm and value-preservation metadata.

For each family, report all three seeds and the mean and range of point estimates. No seed or family will be selected or omitted based on outcome.

## Multiplicity

All B1.3 behavioral comparisons are exploratory. Individual intervals and pairwise intervals are descriptive and receive no family-wise confirmatory interpretation. The next roadmap stage will preregister a small subset of these controls on a larger, independent prompt set with independent judges.
