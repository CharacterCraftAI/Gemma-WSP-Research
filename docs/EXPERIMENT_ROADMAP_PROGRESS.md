# Experiment roadmap progress

This log tracks the ordered follow-up plan after B1.2. It is updated and pushed as work advances.

| Order | Experiment | Status | Current artifact |
|---:|---|---|---|
| 1 | Magnitude-preserving location controls | Complete; four feasible families, 15 arms, 1,500 generations | `../results/EXPERIMENT_B13_FINDINGS.md` |
| 2 | Independent judges and larger held-out prompt set | Paused checkpoint: 6/7 arms complete; factor arm 15/240 | `STAGE2_RESUME_CHECKPOINT.md` |
| 3 | Internal sparse-arm mechanism measurements | Not started | — |
| 4 | Focused 3%/4%/5% threshold study | Not started | — |
| 5 | Two-layer B2 | Calibration prepared; behavioral run not started | `../results/b2-n21-unit-gain-dry-run.json` |
| 6 | Conditional symbol-to-controller B3 | Capture design identified; implementation not started | `PROTOCOL.md` |
| 7 | Replication on another trait and checkpoint | Not started | — |

## Progress notes

### Magnitude-preserving controls

- Fixed three construction seeds: 71001, 71002, 71003.
- Fixed five control families: random relocation, value shuffle, sign shuffle, row/column-degree-preserving rewiring, and factor-stratified relocation.
- B1.3 deliberately reuses the already analyzed B1.2 prompts as an exploratory screen. Any surviving controls will be carried into stage 2 on new prompts.

- Implemented and dry-run validated random relocation, fixed-support value shuffle, fixed-support sign shuffle, and factor-stratified relocation. Each preserves the top-5% magnitude multiset and Frobenius norm as specified.
- The row/column-degree-preserving rewiring arm is infeasible for this support: 13,107,200 proposed double-edge swaps produced zero legal swaps. The top support is a Ferrers/chain graph whose nested neighborhoods eliminate ordinary degree-preserving 2-switches. This was discovered and documented before behavioral generation.

- Completed 15-arm B1.3 sweep with 1,500 generations. All four feasible control-family means were negative while original top 5% remained +0.223 control SD.
- Random relocation and fixed-support value shuffling show that neither the exact value multiset nor support alone is sufficient. All three sign-shuffle comparisons favor original top 5% with intervals excluding zero. Factor-stratified relocation retains about 72.5% support overlap but also loses the effect.
- Corrected `score_behavior.py` so each model, trait, pairwise comparison, length adjustment, and non-inferiority test receives a stable RNG stream derived from analysis identity. This removes confidence-interval dependence on model or CLI comparison ordering. B1.2 and B1.3 score reports were regenerated with the corrected method.
- Next: preregister stage 2 with a larger new prompt set and fixed independent-judge rubric. No stage-2 outcomes have been generated.

### Independent validation

- Fixed 80 new prompts with three new generation seeds, seven arms, and 1,680 planned responses.
- No hosted judge API credentials are available in the sandbox. Fixed the official Apache-2.0 Qwen3-4B Q4_K_M GGUF as a local independent-family judge, with revision and file recorded before download.
- Fixed two Holm-controlled primary judge contrasts, MPNet as an independent embedding scorer, and a blinded packet for later human ratings.

- Downloaded and hash-verified the pinned official Qwen3-4B Q4_K_M judge. A one-item blinded smoke test produced valid strict JSON, including a short observable-evidence explanation.

- Paused at user request after six complete 240-generation arms. The factor-stratified arm was interrupted at 15/240; its partial file and exact local checkpoint hash are preserved. No stage-2 behavioral scoring or judging has begun. Resume instructions are frozen in `STAGE2_RESUME_CHECKPOINT.md` and machine-readable state in `../results/STAGE2_PROGRESS.json`.