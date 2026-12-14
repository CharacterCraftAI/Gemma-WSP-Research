# scripts/

Shell entry points. All source `common.sh`, which `cd`s to the repository root and puts `vendor/llama.cpp/gguf-py` on `PYTHONPATH`, so they work from any directory.

| Script | Does | Needs | Writes |
|---|---|---|---|
| `download_models.sh` | Downloads the pinned base GGUF and verifies SHA-256 | network, 6 GB | `models/gemma-4-e4b-it-P4-Q4_K_M.gguf` |
| `download_saes.sh` | Downloads the three E4B SAE weight files at the pinned revision and verifies SHA-256 | network, 4 GB | `saes/gemma-4-e4b/*/sae_weights.safetensors` |
| `download_judges.sh` | Downloads the pinned Qwen3-4B independent judge and verifies SHA-256 | network, 2.5 GB | `judges/Qwen3-4B-Q4_K_M.gguf` |
| `setup_llama_cpp.sh` | Fetches llama.cpp (`LLAMA_CPP_REF`, default `master`), builds `llama-cli`, `llama-server`, and `p4_residual_extract` | cmake, C++ compiler | `vendor/llama.cpp/`, build dirs |
| `verify_vendor.sh` | Compares key llama.cpp files with `vendor/LLAMA_CPP_PROVENANCE.json` | Stage above | stdout |
| `build_models.sh [NAME]` | Rebuilds all 27 single-tensor checkpoints, including the B1 and B1.1 sparse-parameter arms, or one by output name; skips existing files | base GGUF, 5.4 GB each | `models/*.gguf`, `results/rebuild/*.json` |
| `build_b12_model.sh MODEL_NAME` | Builds one preregistered B1.2 threshold, random-support, or structured-support checkpoint | base GGUF, 5.4 GB | `models/*.gguf`, selected report directory |
| `build_b13_model.sh MODEL_NAME` | Builds one B1.3 exact magnitude-preserving location control | base GGUF, 5.4 GB | `models/*.gguf`, selected report directory |
| `build_b2_models.sh [ARM]` | Builds the matched two-layer control, layer-35-only, and norm-matched distributed B2 pilot arms | base GGUF, about 5.5 GB each | `models/*.gguf`, `results/rebuild/*.json` |
| `run_perplexity.sh MODEL...` | Neutral-text perplexity (WikiText-2, 16×512 tokens), about 3 minutes per model | built llama.cpp, base text downloaded on first use | `data/wikitext2-test.raw` (git-ignored) |
| `verify_models.sh` | Hashes checkpoints in `models/` and compares with `models/MANIFEST.json`; exit 1 on mismatch | none | stdout |

## Notes

- `build_models.sh` writes reports to `results/rebuild/` (git-ignored) so committed reports are not overwritten. It uses `--requantization promote-f32` and the same `--max-relative-change` values as the original runs: 0.01 for gains up to 1.40, 0.3 for the dense, SAE, B1, and B1.1 gain-8 builds, and 0.5 for gain −6 and the random-direction controls. B1 uses global top-magnitude masks. B1.1 adds deterministic random and bottom-magnitude masks plus optional post-mask norm matching.
- Rebuilds of `neuroticism-gain-1.20-f32`, `p4-n35-dense-gain-8-f32`, `p4-n35-sae-k32-gain-8-f32`, `p4-n35-sae-k128-gain-8-f32`, and every B1/B1.1 mask checkpoint were tested for bit-identical output against the manifest. Fifteen earlier checkpoints have not been re-hashed from a rebuild.
- `setup_llama_cpp.sh` does not pin a commit by default because the original snapshot's commit is unknown; see `vendor/README.md`.
- The scripts do not read credentials. Hugging Face downloads here are anonymous.
