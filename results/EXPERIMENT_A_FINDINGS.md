# Experiment A: Sparse versus dense programming

## Question and design

This experiment repeated the layer-35 gain-8 behavioral evaluation with the dense P4 CAA direction, its SAE top-32 and top-128 decoder reconstructions, a seed-777 random direction, and the gain-1 promoted control. Every arm targets `blk.35.ffn_down.weight`. The two new sparse arms used the same 20 prompts, seeds 11, 22, 33, 44, and 55, temperature 0.7, 120-token cap, context size 2048, and disabled thinking as the existing arms.

The control, dense, and random generations were reused exactly from `p4-n35-behavior-control.json`, `p4-n35-behavior-dense8.json`, and `p4-n35-behavior-random8.json`. They were not regenerated. The merged file contains 500 generations, 100 per arm.

## Weight modification

All reported norms compare the edited F32 tensor with the same dequantized base tensor. `Ratio vs dense` is the absolute delta Frobenius norm divided by the dense gain-8 norm.

| Arm | Direction | Delta Frobenius norm | Relative tensor change | Ratio vs dense | Checkpoint bytes |
|---|---|---:|---:|---:|---:|
| promoted control | dense CAA, gain 1 | 0 | 0 | 0 | 5,425,402,368 |
| dense gain 8 | dense CAA | 11.2840 | 12.6668% | 1.0000 | 5,425,402,368 |
| SAE top-32 gain 8 | `k32_unit` | 11.0646 | 12.4204% | 0.9806 | 5,425,402,368 |
| SAE top-128 gain 8 | `k128_unit` | 10.9766 | 12.3216% | 0.9728 | 5,425,402,368 |
| random gain 8 | seed-777 unit vector | 12.3106 | 13.8192% | 1.0910 | 5,425,402,368 |

Top-32 reduced the delta norm by 1.9% and top-128 by 2.7% relative to dense. These are small differences, not evidence that SAE compression substantially reduced weight modification.

The terms top-32 and top-128 describe how many SAE decoder components reconstruct the direction. They do not describe parameter sparsity in the checkpoint. Every directional-gain update is a rank-one outer product, and selective F32 promotion replaces the same full 104,857,600-byte tensor payload in every arm. Consequently, all five checkpoints have the same storage size.

## Behavioral result

Probe shifts are paired by prompt and standardized by the promoted control's score spread. Confidence intervals bootstrap the 20 prompts. Degenerate outputs are excluded from probe scoring but retained in the reported degeneration rate.

| Arm | Neuroticism shift | 95% CI | Rank | Specificity | Length-adjusted shift | Degeneration | Mean words |
|---|---:|---:|---:|---:|---:|---:|---:|
| promoted control | 0 | reference | reference | reference | reference | 12% | 18.95 |
| dense gain 8 | +0.453 sd | [+0.169, +0.744] | 1/8 | +0.401 | +0.474 sd | 12% | 16.83 |
| SAE top-32 gain 8 | +0.118 sd | [-0.174, +0.426] | 1/8 | +0.078 | +0.033 sd | 13% | 17.71 |
| SAE top-128 gain 8 | +0.193 sd | [-0.009, +0.395] | 1/8 | +0.063 | +0.145 sd | 15% | 16.43 |
| random gain 8 | -0.039 sd | [-0.201, +0.126] | 4/8 | -0.072 | -0.092 sd | 11% | 19.16 |

Point estimates for both SAE reconstructions were smaller than dense. The direct paired comparisons use the 19 prompts with nondegenerate observations in both arms: dense minus top-32 was +0.385 sd (95% CI [+0.011, +0.769]), and dense minus top-128 was +0.292 sd (95% CI [-0.070, +0.630]). The first interval excludes zero, while the second does not. These intervals test differences, not preservation. Because no equivalence or non-inferiority margin was specified, this experiment cannot classify either reconstruction as preserving or failing to preserve the dense effect. The separate sparse-versus-control intervals also cannot answer that question.

## Conclusion

Experiment A shows that SAE compression did not substantially reduce weight modification: the sparse directions made almost the same size tensor edits as the dense direction. Their observed behavioral shifts were smaller. The paired bootstrap supports a dense-versus-top-32 difference in this sample and is inconclusive for dense versus top-128, but neither comparison establishes preservation without a declared margin. The result distinguishes sparse direction representation from sparse parameter editing: a direction reconstructed from 32 or 128 SAE components still induces a dense rank-one update to the full selected tensor.

This is an exploratory comparison on the same prompt set and seed schedule used for gain selection. It uses a replacement embedding probe with known length and genre confounds, one tensor, one layer, and no independent judge. Experiments B, C, and D remain unstarted. The requested next order is multi-layer programming, symbol-to-controller programming, then independent behavioral validation with the gain frozen before evaluation.

## Artifacts

- Build reports: `p4-n35-sae-k32-gain-8-f32.json`, `p4-n35-sae-k128-gain-8-f32.json`
- New raw sweeps: `p4-n35-behavior-sae32-8.json`, `p4-n35-behavior-sae128-8.json`
- Five-arm merged sweep: `experiment-a-sparse-dense-sweep.json`
- Score report: `experiment-a-sparse-dense-scores.json`
- Checkpoint hashes and sizes: `../models/MANIFEST.json`
