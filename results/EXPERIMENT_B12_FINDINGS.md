# Experiment B1.2: Structured support and sparsity thresholds

## Status and design

This experiment was frozen in `docs/EXPERIMENT_B12_PREREGISTRATION.md` and pushed before behavioral generation. It uses 20 entirely new prompts from `prompts/neuroticism_behavior_b12_20.json`, five generation seeds per arm, and the unchanged B1 scorer and degeneration rule.

The sweep contains 22 arms and 2,200 generations:

- promoted control and full dense gain 8;
- global top-magnitude masks at 5%, 3%, 2%, 1%, 0.5%, and 0.1%;
- five random 5% supports, each unscaled and norm-matched to top 5%;
- row-wise, column-wise, 64×64 block-wise, and Cartesian row-column 5% supports.

The only confirmatory hypothesis is the preregistered test that top 5% retains at least 75% of the average dense neuroticism effect. All threshold, random-support, structured-support, and pairwise analyses are exploratory and receive no multiplicity-adjusted confirmatory interpretation.

## A. Global support threshold

| Support | Modified entries | Delta norm | Dense norm retained | Neuroticism shift | 95% CI | Rank | Specificity | Degeneration |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 26,214,400 | 11.2840 | 100.0% | +0.289 sd | [+0.044, +0.525] | 1/8 | +0.262 | 8% |
| top 5% | 1,310,720 | 9.0233 | 80.0% | +0.223 sd | [+0.009, +0.441] | 1/8 | +0.275 | 5% |
| top 3% | 786,432 | 8.2818 | 73.4% | +0.108 sd | [-0.105, +0.335] | 1/8 | +0.217 | 5% |
| top 2% | 524,288 | 7.6863 | 68.1% | +0.003 sd | [-0.235, +0.252] | 2/8 | -0.033 | 11% |
| top 1% | 262,144 | 6.6906 | 59.3% | +0.015 sd | [-0.266, +0.282] | 3/8 | -0.076 | 10% |
| top 0.5% | 131,072 | 5.7581 | 51.0% | -0.139 sd | [-0.404, +0.125] | 7/8 | -0.365 | 12% |
| top 0.1% | 26,215 | 3.9577 | 35.1% | -0.045 sd | [-0.264, +0.190] | 4/8 | -0.053 | 12% |

Only dense and top 5% have positive neuroticism intervals excluding zero. Top 3% has a smaller positive estimate, while top 2% and below are approximately null or negative. The direct top-5%-minus-top-3% interval includes zero: +0.115 sd, 95% CI [-0.076, +0.322]. Top 5% exceeds top 2% by +0.221 sd, CI [+0.015, +0.436].

The exploratory transition is therefore between 2% and 5%, with 3% unresolved. The experiment does not identify a sharp minimum because adjacent support levels remain statistically uncertain.

## Preregistered 75% non-inferiority test

On the 20 three-way-common prompts:

- Dense versus control: +0.289 sd, paired bootstrap 95% CI [+0.045, +0.524].
- Top 5% versus control: +0.223 sd.
- Point-estimate retention: 77.4% of dense.
- Non-inferiority contrast, `top5 - 0.75 × dense`: +0.0069 sd.
- One-sided 95% lower bootstrap bound: **-0.119 sd**.

All preregistered interpretation gates passed: the dense assay-sensitivity interval excludes zero, all 20 prompts remain in the three-way analysis, and top-5% degeneration is 5% versus 7% in control. However, the lower bound is not above zero. **The experiment does not establish 75% non-inferiority.** The point estimate exceeds 75%, but its uncertainty is too large for the confirmatory claim.

## B. Five random supports

Every random support modifies 1,310,720 entries. Unscaled random deltas have norms from 2.519 to 2.539. Norm-matched variants rescale the same support to norm 9.0233.

| Mask seed | Random 5% shift | 95% CI | Norm-matched shift | 95% CI |
|---:|---:|---:|---:|---:|
| 12345 | -0.040 sd | [-0.274, +0.211] | -0.201 sd | [-0.421, +0.011] |
| 23456 | -0.067 sd | [-0.315, +0.176] | -0.128 sd | [-0.380, +0.134] |
| 34567 | -0.220 sd | [-0.372, -0.064] | +0.083 sd | [-0.132, +0.298] |
| 45678 | -0.085 sd | [-0.326, +0.171] | +0.012 sd | [-0.282, +0.310] |
| 56789 | +0.003 sd | [-0.255, +0.246] | -0.070 sd | [-0.337, +0.206] |
| mean across supports | -0.082 sd | descriptive | -0.061 sd | descriptive |

All five unscaled and all five norm-matched random point estimates are below top 5%'s +0.223 sd. The prompt-paired top-5%-minus-random differences are positive for every support:

- Unscaled random: mean +0.294 sd across masks, range +0.220 to +0.416.
- Norm-matched random: mean +0.284 sd across masks, range +0.141 to +0.424.

Three of five individual top-versus-unscaled intervals and three of five top-versus-norm-matched intervals exclude zero. These are exploratory unadjusted comparisons. The consistency of all ten point differences, rather than a selected random seed, supports the conclusion that magnitude-selected coordinates matter. Norm matching does not generally rescue random supports.

## C. Structured 5% supports

Every structured arm modifies exactly 1,310,720 entries without rescaling. `Global overlap` is the fraction of that support also present in the global top-5% mask.

| Support | Definition | Delta norm | Global overlap | Neuroticism shift | 95% CI | Degeneration |
|---|---|---:|---:|---:|---:|---:|
| global top 5% | largest individual entries | 9.0233 | 100.0% | +0.223 sd | [+0.009, +0.441] | 5% |
| row 5% | 128 complete output rows | 7.3102 | 42.2% | -0.020 sd | [-0.276, +0.228] | 4% |
| column 5% | 512 complete input columns | 6.6157 | 32.0% | +0.122 sd | [-0.200, +0.450] | 11% |
| block 5% | 320 complete 64×64 blocks | 3.8534 | 7.6% | -0.050 sd | [-0.251, +0.153] | 12% |
| Cartesian 5% | top 20% rows × top 25% columns | 8.4857 | 70.1% | +0.142 sd | [-0.108, +0.406] | 13% |

No structured arm has an interval excluding zero. The Cartesian mask captures 70% of global top-5% coordinates and 94% of its update norm, and it has the largest structured point estimate. Complete rows and blocks do not preserve the effect despite substantial retained norm in the row arm.

Direct global-top-minus-structured intervals all include zero. The experiment therefore does not establish superiority over any individual structured arm. The pattern suggests that useful entries are distributed across joint input-output coordinates rather than concentrated in a few complete rows, columns, or contiguous blocks. Exact selected row, column, and block indices are preserved in the corresponding build reports.

## Conclusion

B1.2 changes the strength of the sparse-programming claim in two ways.

First, the top-5% behavioral effect replicates on new prompts, as does the dense effect, but the preregistered 75% non-inferiority test fails. Sparse actuation remains a positive replicated signal, not a demonstrated equivalent replacement for the dense program.

Second, the support effect generalizes across five random masks: every unscaled and norm-matched random point estimate is below global top 5%. Simple structured masks also fail to match the global mask. Together with B1.1, this is evidence that the useful update depends on a distributed, coordinate-specific support selected by entry magnitude.

The threshold and structure analyses are exploratory, use only 20 prompts, and retain the replacement probe's known genre and length confounds. No multiplicity-adjusted claim is made for their many comparisons. A larger held-out prompt set is needed to tighten the non-inferiority bound and resolve whether the support transition lies near 3%, 4%, or another intermediate value.

## Artifacts

- Frozen design: `../docs/EXPERIMENT_B12_PREREGISTRATION.md`
- New prompts: `../prompts/neuroticism_behavior_b12_20.json`
- Raw sweeps: `b12-behavior-*.json` (22 files, 100 generations each)
- Merged sweep: `experiment-b12-structured-support-sweep.json`
- Score report: `experiment-b12-structured-support-scores.json`
- New checkpoint manifest: `experiment-b12-checkpoint-manifest.json`
- Build reports: `p4-n35-dense-gain-8-{mask03,mask02,mask005,mask001,random05-*,row05,column05,block64x64-05,cartesian20x25-05}-f32.json`
