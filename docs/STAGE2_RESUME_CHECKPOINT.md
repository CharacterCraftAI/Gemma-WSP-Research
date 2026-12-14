# Stage 2 resume checkpoint

Paused on 2026-12-14 at the user's request. This file and `results/STAGE2_PROGRESS.json` are the authoritative resume state.

## Completed and committed at this checkpoint

Six arms have all 240 planned generations:

- `control`
- `dense100`
- `top05`
- `relocate_s71001`
- `shuffle_values_s71001`
- `shuffle_signs_s71001`

Their exact files, counts, and SHA-256 hashes are in `results/STAGE2_PROGRESS.json`. Do not regenerate them.

The factor-stratified arm was interrupted after 15 of 240 generations. Its partial JSON is preserved and committed as `results/stage2-behavior-factor-stratified-s71001.json`. `generate_sweep.py` does not currently resume partial files, so this arm must be rerun from the start. The committed partial file remains available in git history for audit.

No generation outputs have been scored or inspected for behavioral effects. LLM judging, MPNet probe training, merged-sweep creation, and human-packet creation have not started.

## Local ignored artifacts

The current workspace retains:

- `models/p4-n35-dense-gain-8-top05-factor-stratified-s71001-f32.gguf`
- `judges/Qwen3-4B-Q4_K_M.gguf`

Both are git-ignored large files. Their expected hashes are recorded in `results/STAGE2_PROGRESS.json` and `judges/MANIFEST.json`. In a fresh workspace, rebuild/download them with the commands below.

## Exact resume procedure

From the repository root:

1. Confirm branch and progress:

```bash
git status --short --branch
python3 - <<'PY'
import json
p = json.load(open('results/STAGE2_PROGRESS.json'))
print([(a['label'], a['generations'], a['status']) for a in p['arms']])
PY
```

2. Ensure the factor checkpoint exists. Rebuild only if absent:

```bash
uv run --with numpy --with pyyaml bash scripts/build_b13_model.sh \
  p4-n35-dense-gain-8-top05-factor-stratified-s71001-f32
```

3. Replace the committed 15-generation partial file with a complete rerun. Before removal, confirm this resume-checkpoint commit is present on the remote branch. Then run:

```bash
rm results/stage2-behavior-factor-stratified-s71001.json
python3 generate_sweep.py \
  --server vendor/llama.cpp/build/bin/llama-server \
  --model factor_stratified_s71001=models/p4-n35-dense-gain-8-top05-factor-stratified-s71001-f32.gguf \
  --prompts prompts/neuroticism_behavior_stage2_80.json \
  --output results/stage2-behavior-factor-stratified-s71001.json \
  --seeds 101,202,303 --temperature 0.7 --max-tokens 120 \
  --context-size 2048 --skip-hashes
```

4. Validate seven files with 240 generations each, update `results/STAGE2_PROGRESS.json`, then merge:

```bash
python3 merge_sweeps.py results/stage2-behavior-*.json \
  --output results/stage2-independent-validation-sweep.json
```

5. Train the independent MPNet probes:

```bash
uv run --with sentence-transformers --with scikit-learn --with numpy \
  python train_trait_probes.py \
  --contrast inputs/caa_contrast_texts.json \
  --model sentence-transformers/all-mpnet-base-v2 \
  --output results/stage2-mpnet-trait-probes.pkl \
  --report results/stage2-mpnet-trait-probes-validation.json
```

The pickle remains git-ignored. Preserve its validation report.

6. Score the merged sweep with the original BGE probe and independent MPNet probe. Do not inspect one scorer before running the other.

7. Run the blinded judge only after the merged sweep is frozen:

```bash
scripts/download_judges.sh  # no-op after hash verification if already present
python3 judge_sweep.py \
  --sweep results/stage2-independent-validation-sweep.json \
  --prompts prompts/neuroticism_behavior_stage2_80.json \
  --server vendor/llama.cpp/build/bin/llama-server \
  --judge-model judges/Qwen3-4B-Q4_K_M.gguf \
  --output results/stage2-qwen-judge.json \
  --blind-seed 20261214 --context-size 4096
```

`judge_sweep.py` resumes completed sample IDs if interrupted.

8. Implement/run the preregistered judge analysis and blinded human packet, then update `docs/EXPERIMENT_ROADMAP_PROGRESS.md`, findings, manifests, and the existing pull request.

## Frozen design references

- `docs/EXPERIMENT_STAGE2_PREREGISTRATION.md`
- `prompts/neuroticism_behavior_stage2_80.json`
- `judges/MANIFEST.json`
- `judge_sweep.py`
- `results/STAGE2_PROGRESS.json`
