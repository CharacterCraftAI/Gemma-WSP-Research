# P4 residual extractor

`p4-residual-extract` runs prompts through a GGUF and captures selected residual-stream activations using only public llama.cpp APIs. It does not patch llama.cpp or run an SAE encoder.

It supports two modes:

- Single prompt: writes every token row for each requested layer, preserving the original behavior.
- Batch mean: loads a JSON array, keeps one model and context loaded, clears sequence/KV memory between prompts, skips the first special/BOS token, and writes one float32 mean residual per prompt per layer.

## Layer semantics

llama.cpp layer-input ID `N` is the residual **entering** zero-based transformer block `N`. In the vendored Gemma4 graph, block `N` finishes its residual connection, optional per-layer embedding and scaling, and control-vector operation before passing that result to block `N+1`.

A forward hook on Hugging Face/SAE module `model.language_model.layers.21` observes the module **output**, so its matching post-layer residual is llama.cpp layer input `22`, not `21`. The same rule maps SAE module output layer `35` to llama.cpp layer input `36`.

Use one of these mutually exclusive modes:

- `--layer-inputs 21,35`: capture residuals entering llama.cpp blocks 21 and 35.
- `--sae-module-output-layers 21,35`: capture module outputs 21 and 35 via llama.cpp inputs 22 and 36.

The tool rejects requests that map to `model_n_layers`. Although generic llama.cpp context code allocates a final head-input slot, this vendored Gemma4 graph only assigns layer-input tensors for actual blocks `0` through `model_n_layers - 1`.

## Build

First build the vendored shared llama library if it is not already present:

```bash
cd <repo-root>
cmake -S vendor/llama.cpp -B vendor/llama.cpp/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build vendor/llama.cpp/build --target llama --parallel
```

Then build the standalone extractor against that exact build:

```bash
cmake -S p4_residual_extract -B p4_residual_extract/build \
  -DCMAKE_BUILD_TYPE=Release
cmake --build p4_residual_extract/build --parallel
```

The extractor uses llama.cpp's vendored nlohmann JSON header for input parsing. No changes inside `vendor/llama.cpp` are required.

## Single-prompt mode

Capture full token activations matching the downloaded SAEs' module-output layer labels:

```bash
p4_residual_extract/build/p4-residual-extract \
  --model models/gemma-4-e4b-it-P4-Q4_K_M.gguf \
  --prompt "Hello" \
  --sae-module-output-layers 21,35 \
  --output-prefix results/p4-hello-sae-layers-21-35 \
  --threads 4
```

The outputs are:

```text
results/p4-hello-sae-layers-21-35.json
results/p4-hello-sae-layers-21-35.sae-output-layer-21.llama-input-22.npy
results/p4-hello-sae-layers-21-35.sae-output-layer-35.llama-input-36.npy
```

Each array has C-order shape `[n_tokens, n_embd]` and NumPy dtype `<f4`. Row `i` corresponds to `token_ids[i]` in the JSON manifest.

## Batch-mean mode

Pass `--batch-input` instead of `--prompt`. The input must be a non-empty JSON array whose IDs are non-empty and unique:

```json
[
  {"id": "example-a", "prompt": "Hello world."},
  {"id": "example-b", "prompt": "Two plus two is four."}
]
```

Run:

```bash
p4_residual_extract/build/p4-residual-extract \
  --model models/gemma-4-e4b-it-P4-Q4_K_M.gguf \
  --batch-input p4_residual_extract/validation_two_prompts.json \
  --sae-module-output-layers 21,35 \
  --output-prefix results/p4-batch-validation-layers-21-35 \
  --threads 4
```

The model and context are created once. Before every prompt, the tool calls `llama_memory_clear(llama_get_memory(ctx), true)`, clears and refills the public extended-batch object, and restarts token positions at zero. This isolates prompts without modifying llama.cpp core.

Each layer array has shape `[n_prompts, n_embd]`. Array row `i` matches `prompts[i]` in the manifest. The row is computed with float32 accumulation and division from activation rows `[1:n_tokens]`; row 0 is skipped to match `Gemma-SAE-Research/scripts/caa_steer_gen.py`. Prompts with no token after row 0 are rejected.

The batch manifest records, for every prompt:

- `id` and `prompt`
- `n_tokens`, including the skipped first token
- `n_mean_tokens`, the number of rows included in the mean
- `token_ids`

Tokenization uses `add_special=true` and `parse_special=true` in both modes. The tool refuses to overwrite existing final or `.tmp` output files.

## Validate outputs

```bash
uv run --with numpy python - <<'PY'
import json
from pathlib import Path

import numpy as np

manifest_path = Path("results/p4-batch-validation-layers-21-35.json")
manifest = json.loads(manifest_path.read_text())
assert manifest["mode"] == "batch_mean"
assert [p["id"] for p in manifest["prompts"]] == ["short-hello", "short-math"]
for layer in manifest["layers"]:
    array = np.load(manifest_path.parent / layer["file"], allow_pickle=False)
    assert array.dtype == np.dtype("<f4")
    assert list(array.shape) == layer["shape"] == [2, 2560]
    assert np.isfinite(array).all()
    print(layer["requested_layer"], layer["llama_layer_input"], array.shape)
PY
```

The checked-in two-prompt validation produced 4/3 total/included tokens for `short-hello` and 7/6 for `short-math`. SAE layers 21 and 35 mapped to llama inputs 22 and 36. Both arrays were finite float32 with shape `[2, 2560]`. The second batch row matched the independently run single-prompt result reduced as `array[1:].astype(np.float32).mean(axis=0)` exactly at both layers, confirming that context reuse did not leak state.

## Prepared neuroticism contrast

`data/neuroticism-first-50-high-low.json` contains, in order:

1. `neuroticism.high[:50]`, IDs `neuroticism-high-001` through `neuroticism-high-050`
2. `neuroticism.low[:50]`, IDs `neuroticism-low-001` through `neuroticism-low-050`

It was derived from `inputs/caa_contrast_texts.json` (a copy of `data/caa_contrast_texts.json` from the Gemma-SAE-Research repository). It was run through the pinned P4 GGUF; outputs are in `results/p4-neuroticism-first-50-caa-means-layers-21-35.*`.

`data/neuroticism-heldout-100-150.json` holds `neuroticism.high[100:150]` and `neuroticism.low[100:150]` (IDs `neuroticism-high-h001`...`neuroticism-low-h050`). These texts were never used to build the direction and are used only for held-out internal-actuation measurements.

From the repository root, the exact command to generate the P4 per-text residual means used for CAA at SAE output layers 21 and 35 is:

```bash
p4_residual_extract/build/p4-residual-extract \
  --model models/gemma-4-e4b-it-P4-Q4_K_M.gguf \
  --batch-input p4_residual_extract/data/neuroticism-first-50-high-low.json \
  --sae-module-output-layers 21,35 \
  --output-prefix results/p4-neuroticism-first-50-caa-means-layers-21-35 \
  --threads 4
```

The first 50 rows in each output array are the high-neuroticism per-text means and the next 50 are the low-neuroticism per-text means. To reproduce the research aggregation for a layer, compute `high_mean = array[:50].mean(0)`, `low_mean = array[50:].mean(0)`, and `direction = high_mean - low_mean`. This gives every text equal weight rather than weighting texts by token count.

To capture literal llama.cpp layer inputs instead, replace `--sae-module-output-layers 21,35` with `--layer-inputs 21,35`. Do not compare these two modes as though their layer numbers named the same tensor; they differ by one transformer block.
