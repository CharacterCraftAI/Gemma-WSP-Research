# Reproducing the study

All commands run from the repository root. Python tools are run with `uv run --with ...`; alternatively `pip install -r requirements.txt`. Tools that import `gguf` need `PYTHONPATH=vendor/llama.cpp/gguf-py` (the scripts in `scripts/` set it).

Every stage's outputs are committed in `results/`, so you can start from any stage. File names below are the committed ones.

Time and disk: one edited checkpoint is 5.4 GB. Generating 100 responses takes on the order of ten minutes on 8 CPU cores. Build and sweep one model at a time and delete checkpoints you no longer need; `scripts/build_models.sh` rebuilds any of them.

## Stage 0: environment

```bash
scripts/download_models.sh
scripts/setup_llama_cpp.sh
scripts/verify_vendor.sh        # tells you whether llama.cpp matches the study snapshot
scripts/download_saes.sh        # only for Stage 3
```

## Stage 1: capture P4 residuals for the contrast texts

SAE module output layers 21 and 35 map to llama.cpp inputs 22 and 36 (see `docs/METHODS.md`).

```bash
p4_residual_extract/build/p4-residual-extract \
  --model models/gemma-4-e4b-it-P4-Q4_K_M.gguf \
  --batch-input p4_residual_extract/data/neuroticism-first-50-high-low.json \
  --sae-module-output-layers 21,35 \
  --output-prefix results/p4-neuroticism-first-50-caa-means-layers-21-35 \
  --threads 4
```

The tool refuses to overwrite existing outputs; delete or change the prefix to rerun.

## Stage 2: build the directions

```bash
uv run --with numpy python build_caa_from_means.py \
  --manifest results/p4-neuroticism-first-50-caa-means-layers-21-35.json \
  --output results/p4-neuroticism-caa-layers-21-35.npz \
  --report results/p4-neuroticism-caa-layers-21-35.json \
  --trait neuroticism --compare-directions inputs/e4b_mlx_directions.npz
```

Expected: layer-21 vs layer-35 cosine 0.0081; layer-21 vs MLX `neuroticism_20` cosine 0.3018.

## Stage 3: SAE decomposition

```bash
for L in 21 35; do
  uv run --with numpy --with safetensors python sae_decompose.py \
    --sae saes/gemma-4-e4b/btk-mat-layer-$L-k-100/sae_weights.safetensors \
    --direction results/p4-neuroticism-caa-layers-21-35.npz --direction-key neuroticism_$L \
    --ks 8,32,128 --top-n 32 \
    --output results/p4-neuroticism-$L-sae$L.npz --report results/p4-neuroticism-$L-sae$L.json
done
```

The early adjacent-layer analysis (MLX layer-20 direction through the layer-21 SAE) used `--direction inputs/e4b_mlx_directions.npz --direction-key neuroticism_20` and wrote `results/neuroticism-20-via-sae21.*`.

## Stage 4: build edited checkpoints

```bash
scripts/build_models.sh p4-n35-control-promoted-f32     # matched control
scripts/build_models.sh p4-n35-dense-gain-1.20-f32
scripts/build_models.sh p4-n35-dense-gain-8-f32
scripts/build_models.sh p4-n35-sae-k32-gain-8-f32
scripts/build_models.sh p4-n35-sae-k128-gain-8-f32
scripts/build_models.sh p4-n35-random-gain-8-f32
scripts/build_models.sh p4-n35-dense-gain-neg6-f32
scripts/verify_models.sh                                 # hashes vs models/MANIFEST.json
```

In testing, rebuilds of `neuroticism-gain-1.20-f32` and `p4-n35-dense-gain-8-f32` matched the manifest hashes bit-for-bit.

## Stage 5: held-out internal actuation

Run the extractor on the held-out set for each model, then evaluate.

```bash
for pair in control:p4-n35-control-promoted-f32 dense:p4-n35-dense-gain-1.20-f32 dense8:p4-n35-dense-gain-8-f32; do
  arm=${pair%%:*}; model=${pair#*:}
  p4_residual_extract/build/p4-residual-extract --model models/$model.gguf \
    --batch-input p4_residual_extract/data/neuroticism-heldout-100-150.json \
    --sae-module-output-layers 35 --output-prefix results/p4-n35-heldout-$arm --threads 4
done
S=results/p4-n35-heldout; SUF=.sae-output-layer-35.llama-input-36.npy
uv run --with numpy python evaluate_internal_actuation.py \
  --direction results/p4-neuroticism-caa-layers-21-35.npz --direction-key neuroticism_35 \
  --control $S-control$SUF --arm dense=$S-dense$SUF --arm dense8=$S-dense8$SUF \
  --output results/p4-n35-heldout-internal-actuation-check.json
```

For the construction-set result (`results/p4-n35-internal-actuation.json`), use `p4_residual_extract/data/neuroticism-first-50-high-low.json` with prefixes `results/p4-n35-{control,dense,sparse}-contrast-means`. Bootstrap order matters for exact intervals: arms share one generator and are processed in the order given.

## Stage 6: train the replacement probes

```bash
uv run --with sentence-transformers --with scikit-learn --with numpy python train_trait_probes.py \
  --contrast inputs/caa_contrast_texts.json \
  --output results/trait_probes.pkl --report results/trait_probes_validation.json
```

The `.pkl` is git-ignored. First run downloads `BAAI/bge-small-en-v1.5`.

## Stage 7: behavioral sweeps

Run **one model per command**. In the original sandbox a detached background sweep was killed when the tool call ended, so each model ran in the foreground.

```bash
for pair in control:p4-n35-control-promoted-f32 dense8:p4-n35-dense-gain-8-f32 \
            random8:p4-n35-random-gain-8-f32 reversed:p4-n35-dense-gain-neg6-f32; do
  arm=${pair%%:*}; model=${pair#*:}
  python3 generate_sweep.py --server vendor/llama.cpp/build/bin/llama-server \
    --model $arm=models/$model.gguf --prompts prompts/neuroticism_behavior_20.json \
    --output results/p4-n35-behavior-$arm.json \
    --seeds 11,22,33,44,55 --temperature 0.7 --max-tokens 120 --context-size 2048 --skip-hashes
done
python3 merge_sweeps.py results/p4-n35-behavior-{control,dense8,random8,reversed}.json \
  --output results/p4-n35-behavior-controls-sweep.json
```

Sampling is seeded, but llama.cpp output is not guaranteed bit-identical across builds or thread counts; expect close, not identical, text on a different machine.

### Experiment A sparse arms

Build and run each sparse model separately, then merge them with the committed comparison arms. Do not regenerate the control, dense, or random arms when reproducing the published merged artifact.

```bash
for pair in sae32_8:p4-n35-sae-k32-gain-8-f32 sae128_8:p4-n35-sae-k128-gain-8-f32; do
  arm=${pair%%:*}; model=${pair#*:}
  python3 generate_sweep.py --server vendor/llama.cpp/build/bin/llama-server \
    --model $arm=models/$model.gguf --prompts prompts/neuroticism_behavior_20.json \
    --output results/p4-n35-behavior-${arm/_/-}.json \
    --seeds 11,22,33,44,55 --temperature 0.7 --max-tokens 120 --context-size 2048
done
python3 merge_sweeps.py \
  results/p4-n35-behavior-control.json results/p4-n35-behavior-dense8.json \
  results/p4-n35-behavior-sae32-8.json results/p4-n35-behavior-sae128-8.json \
  results/p4-n35-behavior-random8.json \
  --output results/experiment-a-sparse-dense-sweep.json
```

The committed merged sweep contains 500 generations. Its control, dense8, and random8 records are field-for-field copies of their source files.

### Experiment B1 sparse-parameter arms

Build the four masked gain-8 models. The 100% arm is the existing dense gain-8 checkpoint.

```bash
for fraction in 50 25 10 05; do
  scripts/build_models.sh p4-n35-dense-gain-8-mask${fraction}-f32
done
```

Generate all arms in the same runtime. Experiment B1 regenerated the control and dense arms rather than mixing runtime versions.

```bash
for pair in control:p4-n35-control-promoted-f32 dense100:p4-n35-dense-gain-8-f32 \
            mask50:p4-n35-dense-gain-8-mask50-f32 mask25:p4-n35-dense-gain-8-mask25-f32 \
            mask10:p4-n35-dense-gain-8-mask10-f32 mask05:p4-n35-dense-gain-8-mask05-f32; do
  arm=${pair%%:*}; model=${pair#*:}
  python3 generate_sweep.py --server vendor/llama.cpp/build/bin/llama-server \
    --model $arm=models/$model.gguf --prompts prompts/neuroticism_behavior_20.json \
    --output results/b1-behavior-$arm.json \
    --seeds 11,22,33,44,55 --temperature 0.7 --max-tokens 120 --context-size 2048 --skip-hashes
done
python3 merge_sweeps.py results/b1-behavior-{control,dense100,mask50,mask25,mask10,mask05}.json \
  --output results/experiment-b1-parameter-sparsity-sweep.json
```

### Experiment B1.1 mask-location controls

```bash
for name in p4-n35-dense-gain-8-random05-seed12345-f32 \
            p4-n35-dense-gain-8-random05-normtop05-seed12345-f32 \
            p4-n35-dense-gain-8-bottom05-f32 p4-n35-dense-gain-8-mask01-f32; do
  scripts/build_models.sh "$name"
done

for pair in random05:p4-n35-dense-gain-8-random05-seed12345-f32 \
            random05_norm:p4-n35-dense-gain-8-random05-normtop05-seed12345-f32 \
            bottom05:p4-n35-dense-gain-8-bottom05-f32 \
            top01:p4-n35-dense-gain-8-mask01-f32; do
  arm=${pair%%:*}; model=${pair#*:}
  output=$arm; [ "$arm" != random05_norm ] || output=random05-normtop05
  python3 generate_sweep.py --server vendor/llama.cpp/build/bin/llama-server \
    --model $arm=models/$model.gguf --prompts prompts/neuroticism_behavior_20.json \
    --output results/b11-behavior-$output.json \
    --seeds 11,22,33,44,55 --temperature 0.7 --max-tokens 120 --context-size 2048 --skip-hashes
done
python3 merge_sweeps.py results/b1-behavior-control.json results/b1-behavior-mask05.json \
  results/b11-behavior-{random05,random05-normtop05,bottom05,top01}.json \
  --output results/experiment-b11-mask-controls-sweep.json
```

The random arms use the same seed-12345 support. The norm-matched arm rescales it by 3.570531 to the top-5% delta norm, 9.0233336.

### Experiment B1.2 preregistered support study

Read `docs/EXPERIMENT_B12_PREREGISTRATION.md` before reproduction. It fixes the 20 new prompts, thresholds, five random seeds, structured masks, 75% retention margin, and interpretation gates.

Build one new checkpoint at a time, generate its 100 responses, then remove the checkpoint before building the next to limit disk use:

```bash
REPORT_DIR=results scripts/build_b12_model.sh p4-n35-dense-gain-8-mask03-f32
python3 generate_sweep.py --server vendor/llama.cpp/build/bin/llama-server \
  --model top03=models/p4-n35-dense-gain-8-mask03-f32.gguf \
  --prompts prompts/neuroticism_behavior_b12_20.json \
  --output results/b12-behavior-top03.json \
  --seeds 11,22,33,44,55 --temperature 0.7 --max-tokens 120 \
  --context-size 2048 --skip-hashes
```

Repeat for every name recognized by `scripts/build_b12_model.sh`. Regenerate the existing control, dense, top-5%, top-1%, and seed-12345 random checkpoints on the same new prompts. Then merge all 22 raw files:

```bash
python3 merge_sweeps.py results/b12-behavior-*.json \
  --output results/experiment-b12-structured-support-sweep.json
```

The committed score command includes all exploratory pairwise comparisons. The confirmatory option is:

```bash
--relative-noninferiority top05,dense100,0.75,0.05
```

### Experiment B1.3 magnitude-preserving controls

Read `docs/EXPERIMENT_B13_PREREGISTRATION.md`, including the pre-generation feasibility amendment. Build and run each feasible family/seed sequentially:

```bash
REPORT_DIR=results scripts/build_b13_model.sh \
  p4-n35-dense-gain-8-top05-shuffle-signs-s71001-f32
python3 generate_sweep.py --server vendor/llama.cpp/build/bin/llama-server \
  --model shuffle_signs_s71001=models/p4-n35-dense-gain-8-top05-shuffle-signs-s71001-f32.gguf \
  --prompts prompts/neuroticism_behavior_b12_20.json \
  --output results/b13-behavior-shuffle-signs-s71001.json \
  --seeds 11,22,33,44,55 --temperature 0.7 --max-tokens 120 \
  --context-size 2048 --skip-hashes
```

Repeat for relocation, value shuffle, sign shuffle, and factor-stratified families at seeds 71001–71003, plus control, dense, and top 5%. Merge `results/b13-behavior-*.json` into `results/experiment-b13-magnitude-controls-sweep.json`. The row/column-degree-preserving rewiring arm cannot be built because the chain-graph support admits no legal double-edge swap.

### Experiment B2 two-layer build preparation

`results/b2-n21-unit-gain-dry-run.json` measures the layer-21 unit-gain delta norm. `scripts/build_b2_models.sh` uses that measurement to construct matched two-layer control, layer-35-only, and distributed arms. Their behavioral run has not been completed.

```bash
scripts/build_b2_models.sh control
scripts/build_b2_models.sh single35
scripts/build_b2_models.sh distributed
```

## Stage 8: score

```bash
uv run --with sentence-transformers --with scikit-learn --with numpy python score_behavior.py \
  --sweep results/p4-n35-behavior-controls-sweep.json --probes results/trait_probes.pkl \
  --output results/p4-n35-behavior-controls-scores.json

uv run --with sentence-transformers --with scikit-learn --with numpy python score_behavior.py \
  --sweep results/experiment-a-sparse-dense-sweep.json --probes results/trait_probes.pkl \
  --paired-comparison dense8,sae32_8 --paired-comparison dense8,sae128_8 \
  --output results/experiment-a-sparse-dense-scores.json

uv run --with sentence-transformers --with scikit-learn --with numpy python score_behavior.py \
  --sweep results/experiment-b1-parameter-sparsity-sweep.json --probes results/trait_probes.pkl \
  --paired-comparison dense100,mask50 --paired-comparison dense100,mask25 \
  --paired-comparison dense100,mask10 --paired-comparison dense100,mask05 \
  --output results/experiment-b1-parameter-sparsity-scores.json

uv run --with sentence-transformers --with scikit-learn --with numpy python score_behavior.py \
  --sweep results/experiment-b11-mask-controls-sweep.json --probes results/trait_probes.pkl \
  --paired-comparison mask05,random05 --paired-comparison mask05,random05_norm \
  --paired-comparison mask05,bottom05 --paired-comparison mask05,top01 \
  --paired-comparison random05_norm,random05 \
  --output results/experiment-b11-mask-controls-scores.json
```

Compare with the committed `results/p4-n35-behavior-controls-scores.json`. Small differences are expected if your generations differ (Stage 7) or the probes were retrained with a different library version.

## Checking your results

| Check | Expected |
|---|---|
| `scripts/verify_models.sh` | all present checkpoints `ok` |
| Held-out dense gain 1.20 gap increase | 0.4192 (relative CI 0.0281–0.0497) |
| Held-out sparse gain 1.20 gap increase | 0.2163 (relative CI 0.0146–0.0256) |
| Behavior, dense gain 8, neuroticism | +0.45 sd, CI about [+0.17, +0.74] |
| Behavior, random gain 8 | about −0.04 sd, CI spans 0 |
| Experiment A, SAE top-32 gain 8 | +0.12 sd, CI about [−0.17, +0.43] |
| Experiment A, SAE top-128 gain 8 | +0.19 sd, CI about [−0.01, +0.39] |
| Experiment A, dense minus top-32 | +0.385 sd over 19 common prompts, CI about [+0.011, +0.769] |
| Experiment A, dense minus top-128 | +0.292 sd over 19 common prompts, CI about [−0.070, +0.630] |
| Behavior, reversed | about −0.31 sd, CI excludes 0 |
