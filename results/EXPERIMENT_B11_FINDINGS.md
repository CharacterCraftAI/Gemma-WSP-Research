# Experiment B1.1: Norm-matched random masks

## Question and design

Experiment B1 showed that retaining the largest 5% of entries in the dense layer-35 gain-8 update preserved a positive behavioral effect. B1.1 asks whether that result depends on the locations selected by magnitude pruning or whether an arbitrary 5% support works when its update norm is large enough.

Five masks of the same dense update are compared:

1. Global top-magnitude 5%, reused exactly from B1.
2. Random 5%, seed 12345, without rescaling.
3. The same random 5% support, rescaled to the top-5% Frobenius norm.
4. Global bottom-magnitude 5%, without rescaling.
5. Global top-magnitude 1%, without rescaling.

Seed 12345 and the norm-matching rule were fixed before behavioral generation. Every arm targets `blk.35.ffn_down.weight`. The promoted control and top-5% generations are reused exactly from B1. The four new arms use the same 20 prompts, seeds 11, 22, 33, 44, and 55, temperature 0.7, 120-token cap, context size 2048, and disabled thinking. The merged sweep contains 600 generations.

## Weight modification

| Arm | Selection | Modified entries | Delta norm before rescaling | Final delta norm | Dense norm retained | Relative tensor change |
|---|---|---:|---:|---:|---:|---:|
| top 5% | largest absolute entries | 1,310,720 | 9.0233 | 9.0233 | 80.0% | 10.1290% |
| random 5% | seed 12345 | 1,310,720 | 2.5272 | 2.5272 | 22.4% | 2.8368% |
| random 5%, norm matched | same seed-12345 support | 1,310,720 | 2.5272 | 9.0233 | 80.0% | 10.1290% |
| bottom 5% | smallest absolute entries | 1,310,720 | 0.0144 | 0.0144 | 0.13% | 0.0162% |
| top 1% | largest absolute entries | 262,144 | 6.6906 | 6.6906 | 59.3% | 7.5105% |

The norm-matched random arm multiplies its retained entries by 3.5705. It therefore matches the top-5% arm in support size and Frobenius norm while differing in support location and per-entry values. All checkpoints still store the complete selected tensor as F32; sparsity refers to nonzero logical delta entries.

## Behavioral result

| Arm | Neuroticism shift | 95% CI | Rank | Specificity | Length-adjusted shift | Degeneration | Mean words |
|---|---:|---:|---:|---:|---:|---:|---:|
| promoted control | 0 | reference | reference | reference | reference | 12% | 18.95 |
| top 5% | +0.425 sd | [+0.158, +0.694] | 1/8 | +0.380 | +0.438 sd | 12% | 18.56 |
| random 5% | +0.155 sd | [-0.058, +0.353] | 1/8 | +0.219 | +0.101 sd | 9% | 17.64 |
| random 5%, norm matched | +0.142 sd | [-0.026, +0.315] | 1/8 | +0.185 | +0.100 sd | 13% | 15.99 |
| bottom 5% | -0.096 sd | [-0.293, +0.108] | 6/8 | -0.144 | -0.161 sd | 19% | 19.22 |
| top 1% | +0.073 sd | [-0.082, +0.231] | 1/8 | +0.080 | +0.049 sd | 12% | 16.10 |

Only the top-5% arm has a neuroticism interval excluding zero. The bottom-5% arm also exceeds the protocol's five-percentage-point degeneration gate relative to control, although its tiny update and broad uncertainty make this result difficult to interpret.

## Direct comparisons

| Comparison | Difference | 95% CI |
|---|---:|---:|
| top 5% minus random 5% | +0.270 sd | [+0.066, +0.494] |
| top 5% minus norm-matched random 5% | +0.283 sd | [+0.028, +0.557] |
| top 5% minus bottom 5% | +0.521 sd | [+0.245, +0.802] |
| top 5% minus top 1% | +0.352 sd | [+0.023, +0.666] |
| norm-matched random 5% minus random 5% | -0.013 sd | [-0.205, +0.171] |

The primary comparison is top 5% versus norm-matched random 5%. Both modify exactly 1,310,720 entries and have delta norm 9.0233, but the top-magnitude support is stronger by +0.283 sd, with the paired interval excluding zero. This establishes that retained-entry location matters in this sample independently of support size and total update norm.

Rescaling the random mask by 3.57× did not increase its point estimate, and the direct random-scale interval spans zero. The top-1% arm retains 59% of dense update norm but has a small, non-significant behavioral estimate. Together these results indicate that neither Frobenius norm nor the largest few entries alone explains the top-5% effect; a broader structured subset appears necessary.

## Conclusion

B1.1 supports magnitude-selected parameter locations as specifically important. An arbitrary 5% support did not reproduce the top-5% effect even after exact Frobenius norm matching. The result narrows the B1 interpretation from “a sufficiently large sparse update works” to “the support selected by update magnitude carries behaviorally relevant structure.”

This remains exploratory evidence from one random mask seed, one trait, one tensor, the original prompt set, and the replacement embedding probe. Replication across several random supports is needed before making a general statement about random masks. The experiment also does not distinguish whether important structure is concentrated by output row, input column, or interactions between them.

## Artifacts

- Build reports: `p4-n35-dense-gain-8-{random05-seed12345,random05-normtop05-seed12345,bottom05,mask01}-f32.json`
- New raw sweeps: `b11-behavior-{random05,random05-normtop05,bottom05,top01}.json`
- Reused raw sweeps: `b1-behavior-{control,mask05}.json`
- Six-arm merged sweep: `experiment-b11-mask-controls-sweep.json`
- Score report: `experiment-b11-mask-controls-scores.json`
- Checkpoint hashes and sizes: `../models/MANIFEST.json`
