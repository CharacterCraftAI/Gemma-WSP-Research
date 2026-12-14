# models/

Checkpoints are **not stored in git** (5.3–5.4 GB each). This directory holds `MANIFEST.json`, which records the base model and earlier edited checkpoints. Checkpoints built and removed sequentially are indexed in `../results/experiment-b12-checkpoint-manifest.json` and `../results/experiment-b13-checkpoint-manifest.json`. These manifests record hashes, sizes, edit parameters, and source build reports.

```bash
scripts/download_models.sh            # base GGUF, verified
scripts/build_models.sh [NAME]        # rebuild edited checkpoints
scripts/verify_models.sh              # compare everything present to MANIFEST.json
```

## Base

`gemma-4-e4b-it-P4-Q4_K_M.gguf` from `charconnai/gemma-4-e4b-it-p4` at revision `231953af666a9fc5b890ee0494a9506b74c2269b`, SHA-256 `0866945cb718a70c852a202214d9dd1990bb25db5f1b7188cc644f2708894a44`, 5,335,290,368 bytes. According to the project owner this is the quantized form of the model used in the SAE research. The original unquantized weights are lost and no file in either repository links the two, so this cannot be independently verified.

## Edited checkpoints

All are the base file with **one** `ffn_down` tensor replaced by an F32 version (+90 MB); all other tensors are byte-identical.

| File | Block | Direction | Gain | Weight change |
|---|---:|---|---:|---:|
| `neuroticism-control-promoted-f32` | 20 | MLX `neuroticism_20` | 1.00 | 0 |
| `neuroticism-gain-1.05-f32` | 20 | MLX `neuroticism_20` | 1.05 | 0.12% |
| `neuroticism-gain-1.20-f32` | 20 | MLX `neuroticism_20` | 1.20 | 0.48% |
| `neuroticism-gain-1.40-f32` | 20 | MLX `neuroticism_20` | 1.40 | 0.97% |
| `neuroticism-sae21-k32-gain-1.20-f32` | 20 | SAE-21 top-32 of MLX dir | 1.20 | 0.46% |
| `p4-n35-control-promoted-f32` | 35 | (none) | 1.00 | 0 |
| `p4-n35-dense-gain-1.20-f32` | 35 | P4 CAA `neuroticism_35` | 1.20 | 0.36% |
| `p4-n35-sae-k32-gain-1.20-f32` | 35 | SAE-35 top-32 of P4 CAA | 1.20 | 0.35% |
| `p4-n35-sae-k32-gain-8-f32` | 35 | SAE-35 top-32 of P4 CAA | 8 | 12.42% |
| `p4-n35-sae-k128-gain-8-f32` | 35 | SAE-35 top-128 of P4 CAA | 8 | 12.32% |
| `p4-n35-dense-gain-8-f32` | 35 | P4 CAA `neuroticism_35` | 8 | 12.7% |
| `p4-n35-dense-gain-neg6-f32` | 35 | P4 CAA `neuroticism_35` | −6 | 12.7% |
| `p4-n35-random-gain-8-f32` | 35 | random unit vector, seed 777 | 8 | 13.8% |

Compare edited checkpoints only with the control of the **same block** (`p4-n35-control-promoted-f32` for block 35). The layer-20 series is the early pilot, built from a direction that was not measured on P4; only the layer-35 series is used for the headline results.

## Running a model

```bash
vendor/llama.cpp/build/bin/llama-cli -m models/p4-n35-dense-gain-8-f32.gguf \
  -p "How do you handle an unexpected deadline?" -n 80 --temp 0.7 --reasoning off --single-turn
```

Edited checkpoints work in any llama.cpp-compatible runtime; the F32 tensor increases memory by about 90 MB.
