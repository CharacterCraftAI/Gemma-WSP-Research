# Experiment B1: Sparse parameter programming

## Question and design

Experiment A compressed the residual direction in SAE coordinates but still produced a dense outer-product weight update. Experiment B1 instead tests whether the weight update itself can be sparsified while retaining behavioral actuation.

The starting update is the layer-35 dense gain-8 program:

```text
ΔW_dense = 7 · d · (dᵀW)
```

For each sparse arm, `gguf_wsp.py` ranks all 26,214,400 entries of `ΔW_dense` globally by absolute magnitude and retains the largest 50%, 25%, 10%, or 5%. The retained values are not rescaled. Every arm targets `blk.35.ffn_down.weight`. The 100% arm is the original dense gain-8 update.

The control and dense checkpoints rebuilt bit-for-bit against their committed hashes. All six behavioral arms were regenerated in the same runtime with 20 prompts, seeds 11, 22, 33, 44, and 55, temperature 0.7, a 120-token cap, context size 2048, and disabled thinking. The merged sweep contains 600 generations, 100 per arm.

## Weight modification

All norms compare the edited F32 tensor with the same dequantized base tensor. `Retained norm` is the sparse delta Frobenius norm divided by the full dense delta norm. “Modified entries” counts nonzero logical delta entries, not checkpoint bytes.

| Update retained | Modified entries | Delta Frobenius norm | Retained norm | Relative tensor change | Checkpoint bytes |
|---:|---:|---:|---:|---:|---:|
| 100% | 26,214,400 | 11.2840 | 100.0% | 12.6668% | 5,425,402,368 |
| 50% | 13,107,200 | 11.2308 | 99.5% | 12.6070% | 5,425,402,368 |
| 25% | 6,553,600 | 10.8916 | 96.5% | 12.2262% | 5,425,402,368 |
| 10% | 2,621,440 | 9.9568 | 88.2% | 11.1768% | 5,425,402,368 |
| 5% | 1,310,720 | 9.0233 | 80.0% | 10.1290% | 5,425,402,368 |

Magnitude pruning retains much more update energy than its raw parameter fraction. The result tests logical parameter-update sparsity, not storage compression: GGUF still stores the complete selected tensor as a 104,857,600-byte F32 payload in every arm.

## Behavioral result

Probe shifts are paired by prompt and standardized by the promoted control's score spread. Confidence intervals bootstrap the 20 prompts. Degenerate outputs are excluded from probe scoring but retained in the degeneration rate.

| Arm | Neuroticism shift | 95% CI | Rank | Specificity | Length-adjusted shift | Degeneration | Mean words |
|---|---:|---:|---:|---:|---:|---:|---:|
| promoted control | 0 | reference | reference | reference | reference | 12% | 18.95 |
| 100% dense | +0.453 sd | [+0.169, +0.744] | 1/8 | +0.401 | +0.474 sd | 12% | 16.83 |
| 50% | +0.505 sd | [+0.334, +0.685] | 1/8 | +0.496 | +0.495 sd | 16% | 16.03 |
| 25% | +0.480 sd | [+0.265, +0.701] | 1/8 | +0.489 | +0.423 sd | 16% | 19.25 |
| 10% | +0.483 sd | [+0.234, +0.731] | 1/8 | +0.452 | +0.477 sd | 9% | 19.23 |
| 5% | +0.425 sd | [+0.155, +0.696] | 1/8 | +0.380 | +0.438 sd | 12% | 18.56 |

Every sparse arm has a positive neuroticism interval excluding zero, ranks neuroticism first, and has positive specificity. The five-percent arm's point estimate is 94% of the dense estimate while modifying 1.31 million rather than 26.21 million entries.

Direct prompt-paired comparisons do not detect a difference from dense:

| Comparison | Dense minus sparse | 95% CI | Common prompts |
|---|---:|---:|---:|
| dense vs 50% | -0.041 sd | [-0.275, +0.167] | 19 |
| dense vs 25% | -0.021 sd | [-0.228, +0.191] | 19 |
| dense vs 10% | +0.017 sd | [-0.261, +0.294] | 19 |
| dense vs 5% | +0.072 sd | [-0.163, +0.309] | 19 |

These intervals test differences, not equivalence. No equivalence or non-inferiority margin was declared, so the experiment cannot formally establish that a sparse arm preserves the dense effect. Point estimates above the dense arm are also not evidence that sparsity improves actuation because every direct interval includes zero.

## Conclusion

Experiment B1 provides evidence that most entries in the dense rank-one update are unnecessary for the observed behavioral actuation. The strongest compression tested, a global top-5% mask, retains a positive and trait-specific effect with no observed increase in degeneration relative to control. This contrasts with Experiment A: sparse SAE representation did not substantially reduce the weight update, whereas direct parameter sparsification reduced its support by 20×.

The result remains exploratory. It uses the same prompt set and gain chosen in the earlier study, a replacement embedding probe with length and genre confounds, one trait, one layer, and one tensor. Magnitude pruning also covaries support size with update norm. Norm-matched random masks or rescaled sparse masks would be needed to separate support selection from retained update energy. Independent prompts, judges, and capability evaluation remain required.

## Artifacts

- Build reports: `p4-n35-dense-gain-8-mask{50,25,10,05}-f32.json`
- Raw sweeps: `b1-behavior-{control,dense100,mask50,mask25,mask10,mask05}.json`
- Six-arm merged sweep: `experiment-b1-parameter-sparsity-sweep.json`
- Score report: `experiment-b1-parameter-sparsity-scores.json`
- Checkpoint hashes and sizes: `../models/MANIFEST.json`
