# Experiment Protocol

## Research questions

1. Can a direct weight edit preserve or increase the neuroticism actuation obtained from a dense residual CAA direction?
2. Can a weight program connect a numeric OCEAN symbol reader to the disjoint causal controller population?
3. Which layer and projection provide the best actuation-to-damage trade-off?
4. Does a successful weight edit reveal a reusable mechanism across traits, or only checkpoint-specific memorization?

The protocol starts with neuroticism because the prior work has the clearest E4B signal. Other traits are held out until the method and coefficient selection are fixed.

## Phase 0: quantized-checkpoint identity gate

Completed controls:

- The surviving P4 GGUF is pinned to revision `231953af666a9fc5b890ee0494a9506b74c2269b` and SHA-256 `0866945cb718a70c852a202214d9dd1990bb25db5f1b7188cc644f2708894a44`.
- Its architecture was inventoried as 42 layers, residual width 2,560, and feed-forward width 10,240.
- llama.cpp successfully loads the original and all mixed-precision edited checkpoints.
- The selected projection can be promoted from Q4_K to F32 while the other 719 payloads remain byte-identical.
- A gain-1.00 promoted control isolates the kernel/arithmetic effect of changing that tensor's storage type.

Still required before a publication claim:

- Pin and download the matching SAE revision.
- Validate the SAE's reconstruction quality and normalization on activations from this exact Q4 runtime.
- Record tokenizer, chat template, generation settings, and zero-based layer conventions.
- Recover the corpus trait probe or preregister and validate a replacement scorer.
- Compare edited checkpoints against the promoted control, not directly against the original Q4 checkpoint.

Failure at the SAE or scorer gates makes feature-level or actuation conclusions uninterpretable.

## Phase 1: reproduce activation-space actuation on P4

Rebuild all directions on the exact P4 checkpoint. Do not treat the included MLX vectors as ground truth.

1. Use the shipped high/low contrast texts from `inputs/caa_contrast_texts.json`.
2. Capture residual-post means at candidate layers 15, 20, 28, and 35 using the same token handling for both classes.
3. Define `d_L = unit(mean(high) - mean(low))` for each layer.
4. Inject `h <- h + coefficient * ||h|| * d_L` during generation.
5. Sweep signed coefficients around zero and score at least 20 prompts with at least five generation seeds per condition.
6. Choose the layer on a development split only. Freeze it before held-out evaluation.

Required result: target-trait slope above zero with a bootstrap 95% interval excluding zero, target rank 1 among the scored traits, and no sharp increase in degeneration. If this fails, a weight edit cannot be compared to a validated P4 activation lever.

## Phase 2: capture trigger directions

At the selected layer and candidate projection, collect the projection's input activations at controlled response-token positions.

### Controller trigger

Compute a whitened or ridge-regularized high-versus-low behavioral direction from response-token activations. Fit on one prompt split and verify classification on another. This is the expected positive trigger.

### Symbol-reader trigger

Use numeric OCEAN-tag sweeps while holding the prompt and token position fixed. Regress activation on the numeric N value. Use the resulting direction as the symbol trigger. Verify that it predicts tag value but does not itself actuate behavior under ordinary activation steering.

### Random controls

Create at least five norm-matched random directions in the same input space. Fix their random seeds before evaluating any weight edits.

Avoid deriving a trigger from the held-out behavior prompts.

## Phase 3: rank-one WSP sweep

For a projection `y = W x`, construct:

```text
ΔW = c · d · tᵀ
```

where `d` and `t` are unit vectors. Candidate tensors should start with the selected layer's MLP down projection and attention output projection. Use exact module tracing to match the target residual space to the projection output.

Build independent GGUF edits for:

| Edit | Target | Trigger | Purpose |
|---|---|---|---|
| controller-to-controller | causal CAA | controller | Positive transduction test |
| symbol-to-controller | causal CAA | symbol reader | Test whether WSP can create missing causal routing |
| random-to-controller | causal CAA | random | Trigger-specificity control |
| symbol-to-random | random residual | symbol reader | Target-specificity control |
| sign-flipped | `-CAA` | same trigger | Directionality control |
| identity | none | none | Pipeline and sampling control |

Use selective F32 promotion for the edited projection, with a gain-1.00 promoted control. Ordinary Q4_K requantization was measured and rejected because it erased most of the requested low-rank direction. The current development sweep spans relative selected-tensor changes from 0 to 0.0097. Do not stack gain edits; each checkpoint starts from the same Q4 base tensor.

## Phase 4: evaluation

### Primary behavior metrics

- Target-trait slope against signed edit coefficient.
- Bootstrap 95% confidence interval for that slope.
- Target-trait rank among all measured traits.
- Specificity: target slope minus the largest off-target slope.
- Monotonicity across coefficient levels.
- Agreement with an independent judge, if available.

Use the same prompt split, seed schedule, token cap, sampler, chat template, and degeneration rules for every arm.

### Trigger metrics

Evaluate prompts with:

- neutral OCEAN tags;
- low and high numeric N tags;
- no OCEAN tag;
- malformed but lexically similar tags;
- digits in unrelated contexts.

A symbol-to-controller edit should respond to the intended tag value rather than all digits or all bracketed text.

### Damage gates

Measure for every edit:

- Base-to-edited KL on a frozen neutral text set.
- Perplexity or next-token loss on held-out neutral text.
- General instruction-following quality.
- Repetition, token-limit, and degeneration rates.
- At least one capability set unrelated to personality.
- Weight delta norm, bfloat16 changed-entry count, and effective singular spectrum.

Reject an edit that improves the trait score by causing generic emotional repetition, verbosity, or capability collapse.

## Preregistered success criteria

Call an edit successful only when all conditions hold on held-out prompts:

1. The target slope's bootstrap 95% interval excludes zero in the intended direction.
2. The target trait ranks first and specificity is positive.
3. The sign-flipped edit reverses the effect.
4. At least four of five random-trigger controls are weaker than the selected trigger.
5. Degeneration does not rise by more than five percentage points.
6. Neutral-reference KL and unrelated capability remain inside thresholds fixed before the coefficient sweep.
7. The effect replicates with a second prompt set and a second generation-seed schedule.

Do not select a coefficient on the held-out set.

## What would count as new information

### Symbol readers can be made causal

If `symbol-to-controller` succeeds while the unedited symbol direction and random controls remain inert, the read/steer split reflects missing routing rather than an inability to represent the symbolic value. This would turn the prior dissociation into a constructive causal result.

### Controller routing is projection-local

If one projection and layer support a small, specific edit while adjacent layers do not, the result localizes where causal control can be written into the network.

### Activation steering can be compiled into weights

If `controller-to-controller` matches activation steering without a runtime hook, CAA can be treated as a specification for a persistent weight program.

### SAE sparsity predicts editability

Once the matching 65k SAE is available, compare dense CAA and top-k SAE reconstructions as target directions. A lower-rank or sparser target that preserves actuation with less KL would connect interpretability sparsity to weight-edit efficiency.

### Null results remain informative

- Controller succeeds, symbol fails: causal lever exists, but the proposed symbol trigger is not available at the edited projection.
- Both fail with low damage: rank-one transduction is insufficient; use a multi-example low-rank ridge edit.
- Both actuate but random triggers also actuate: the edit behaves as a global perturbation rather than conditional routing.
- Actuation rises with high KL or degeneration: apparent improvement is damage, not specific control.

## Phase 5: low-rank extension if rank one fails

Collect projection inputs `X` and desired residual additions `Y` from activation-steered trajectories. Solve the minimum-norm ridge program in sample space:

```text
ΔW = Yᵀ (X Xᵀ + λI)⁻¹ X
```

This distills multiple activation-steering examples into a low-rank weight update without gradient training. Select rank and `λ` on the development set, export the resulting complete tensor through OpenWSP, and apply the same held-out controls.

Do not proceed to this phase merely to rescue a failed held-out result. The escalation rule must be based on development data.

## Reporting

For every run, preserve:

- base model revision and full shard hashes;
- direction and trigger hashes;
- OpenWSP manifest and edit hash;
- exact prompts, seeds, sampler, and generation outputs;
- raw per-sample trait scores and degeneration flags;
- all coefficients, including failed and null arms;
- selection decisions and the split on which each decision was made.

An exported edit is an artifact, not a result. Report actuation only after generation and held-out scoring.

---

# Deviations from this protocol

This protocol was written before the experiments and was **not** externally registered. Two passages were amended during the study, after the GGUF-only constraint was established and before any behavioral data existed: Phase 0 (now "quantized-checkpoint identity gate") and the dose paragraph in Phase 3 (now describes F32 promotion). The table below compares the work with the **original** wording, including those two passages.

Nothing here was decided with knowledge of held-out outcomes, with one exception: the move from gain 1.20 to gain 8 was made after seeing that gain 1.20 produced no text effect on the same 20 prompts later used to evaluate gain 8. That is a dose-finding step on the evaluation prompts, so the gain-8 result is not a clean confirmatory test.

| Protocol said | What was done | Why |
|---|---|---|
| Obtain exact pre-quantization safetensors; edit with OpenWSP | Edited the Q4_K_M GGUF directly with F32 promotion of one tensor | Original safetensors lost |
| Check GGUF vs safetensors outputs on 20 prompts (Phase 0) | Not possible; verified GGUF loads and edits validate | No safetensors |
| Rank-one `ΔW = c·d·tᵀ` with controller, symbol-reader and random triggers | Directional gain `(g−1)·d·(dᵀW)` only; no trigger capture; no symbol-reader edit | Simpler, needs no trigger; trigger capture was deferred |
| Coefficients capped at relative change 5e-4 | Started at 0.12–1% (null), then raised to 12.7% for gain 8 | The small edits produced no text effect; the dose was too low |
| Edit the "selected projection" (MLP down and attention output) | Only `ffn_down` at blocks 20 and 35 | Scope |
| Rebuild directions at the selected layer; choose layer on a development split | Built at layers 21 and 35 from texts 0–49; **layer 35 was chosen for edits without a development-split comparison** | Time; layer 35 matched the sibling study's actuation layer |
| Corpus-trained trait probe | Replacement logistic probes on 200+200 texts per trait | Original corpus unavailable |
| Bootstrap slope vs coefficient, ≥5 seeds, rank, specificity | 5 seeds and paired bootstrap over prompts, rank and specificity; **no coefficient-sweep slope** (only gains 1.20 and 8 compared to control) | Time |
| Random-trigger controls ≥5 | **Three** random directions (seeds 777, 778, 779) | Time |
| Sign-flipped control | Done with gain −6 (exact delta reversal) | — |
| Damage gates: KL, perplexity, capability | Degeneration rate and WikiText-2 perplexity (16 chunks of 512 tokens) for 5 models; no KL, no instruction-following set | Partly done |
| Success requires effect on two prompt sets and two seed schedules, thresholds fixed in advance | One prompt set, one seed schedule; thresholds not fixed in advance | Not done |
| Symbol-reader-to-controller edit (research question 2) | Not attempted | Deferred |
| SAE sparsity vs editability (dense vs top-k) | Repeated gain 8 with SAE top-32 and top-128. Their edits were only 1.9% and 2.7% smaller by delta norm, while behavioral shifts were +0.12 and +0.19 sd versus dense +0.45 sd. Direct dense-minus-sparse intervals were [+0.011, +0.769] and [-0.070, +0.630] sd | Experiment A; sparse direction representation did not produce parameter sparsity. Behavioral preservation is not classified because no equivalence or non-inferiority margin was specified |
| Sparse parameter update | Applied global top-magnitude masks retaining 50%, 25%, 10%, or 5% of dense gain-8 delta entries without rescaling. All sparse arms had positive neuroticism intervals excluding zero; the 5% arm shifted +0.43 sd versus +0.45 sd dense | Experiment B1, added after Experiment A; not part of the original protocol and still exploratory |
| Sparse-mask location controls | Compared top 5% with random 5%, the same random support norm-matched to top 5%, bottom 5%, and top 1%. Top 5% exceeded norm-matched random by +0.283 sd, CI [+0.028, +0.557] | Experiment B1.1, added after B1; one random support seed and not part of the original protocol |
| Structured support, thresholds, and non-inferiority | Preregistered new prompts, a 75% retention margin, five random supports, top masks from 5% to 0.1%, and four structured 5% masks. Dense and top 5% replicated, but the non-inferiority lower bound was -0.119 sd. Only top 5% had a positive interval among sparse thresholds | Experiment B1.2, internally preregistered before generation but not part of the original protocol |
| Magnitude-preserving location controls | Preserved the exact top-5% magnitude multiset and norm while relocating values, shuffling values on fixed support, shuffling signs, or relocating within factor-energy strata. All four family means were negative versus +0.223 sd original top 5% | Experiment B1.3, internally preregistered exploratory screen; reused B1.2 prompts |

The success criteria in this protocol are therefore **not** met. The behavioral result should be read as a first positive signal with matched controls, not as a confirmed finding.

The next work is the two-layer programming pilot, symbol-to-controller programming, then independent behavioral validation with a frozen gain, independent embedding model, LLM judge, blinded human evaluation, new prompts, and a second seed schedule. B2 gain calibration has started, but no B2 behavioral result or conditional-programming result exists yet.
