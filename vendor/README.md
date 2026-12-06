# vendor/

llama.cpp source is **not stored in git**. `scripts/setup_llama_cpp.sh` downloads and builds it into `vendor/llama.cpp/` (git-ignored).

## What was used

A tarball of the `master` branch of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) downloaded on 2026-12-06 (version string `1.1.1-dev`, ggml `1.2.0`). **The commit was not recorded.** `LLAMA_CPP_PROVENANCE.json` holds SHA-256 hashes of nine key files and of the whole `gguf-py/` tree so a checkout can be compared:

```bash
scripts/verify_vendor.sh
```

If files differ, everything still builds, but edited-checkpoint hashes may not match `models/MANIFEST.json`. They depend on `gguf-py` (`dequantize`, `GGUFWriter`) and the llama.cpp Gemma 4 graph.

## What the repository relies on

| Component | Used by | Why it matters |
|---|---|---|
| `gguf-py` (`GGUFReader`, `GGUFWriter`, `quants.dequantize`) | `gguf_wsp.py` | Reading and rewriting GGUF, Q4_K dequantization |
| `libggml` (`ggml_quantize_chunk`) | `gguf_wsp.py --requantization native` | Diagnostic native requantization only |
| `llama_set_embeddings_layer_inp` / `llama_get_embeddings_layer_inp` | `p4_residual_extract` | Public layer-input capture |
| `src/models/gemma4.cpp` layer graph | Layer-mapping argument | SAE output N = llama input N+1 |
| `llama-server` | `generate_sweep.py` | OpenAI-compatible generation |

The build used CPU only (`-DGGML_CUDA=OFF -DGGML_NATIVE=OFF`). A GPU build should work but was not tested.

## Updating

If you move to a newer llama.cpp, rerun `scripts/verify_models.sh` and the layer-mapping validation in `p4_residual_extract/README.md` (the batch row must equal the single-prompt row) before trusting results.
