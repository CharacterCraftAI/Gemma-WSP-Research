# Experiment roadmap progress

This log tracks the ordered follow-up plan after B1.2. It is updated and pushed as work advances.

| Order | Experiment | Status | Current artifact |
|---:|---|---|---|
| 1 | Magnitude-preserving location controls | Preregistered; four control families validated; degree-preserving rewiring infeasible | `EXPERIMENT_B13_PREREGISTRATION.md` |
| 2 | Independent judges and larger held-out prompt set | Not started | — |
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