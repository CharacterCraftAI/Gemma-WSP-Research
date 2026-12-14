# Gemma-WSP-Research

Weight-space programming (WSP) on a **quantized** Gemma 4 E4B fine-tune, using steering directions and sparse-autoencoder (SAE) features from the sibling [Gemma-SAE-Research](https://github.com/CharacterCraftAI/Gemma-SAE-Research) study and the weight-editing approach of [OpenWSP](https://github.com/openwsp/openwsp).

The only surviving copy of the studied model is a Q4_K_M GGUF ([`charconnai/gemma-4-e4b-it-p4`](https://huggingface.co/charconnai/gemma-4-e4b-it-p4)); the original safetensors were lost. OpenWSP edits floating-point safetensors, so this repository develops a GGUF-native alternative and uses it to ask: *can a direction found by activation steering be written into the weights, and does the resulting model express the trait?*

**Status: exploratory, single-trait (neuroticism), single-tensor, replacement probe.** Read [Limitations](#limitations) before citing anything below.

## Results at a glance

| Question | Result | Where |
|---|---|---|
| Can a quantized GGUF be edited without the original weights? | Yes. Promote one tensor to F32, edit it, copy the other 719 tensor payloads byte-for-byte. Verified on every build. | [docs/METHODS.md](docs/METHODS.md) |
| Do small edits survive Q4_K requantization? | No. Native requantization kept about 1.6% of a gain-1.05 edit along its target direction, and fixed-codebook requantization about 1.1% at gain 1.40. F32 promotion kept about 100%. | [results/PILOT_FINDINGS.md](results/PILOT_FINDINGS.md) |
| Where does the neuroticism direction live in the SAE? | At SAE layers 21 and 35 the top-32 features are 24× and 26× enriched in the first 2,048-feature Matryoshka prefix (tail p ≈ 5e-30 and 5e-34). Top-32 reconstruction cosine 0.62 (L21) and 0.76 (L35). Decoder geometry only; SAE not validated on P4 activations (see Limitations 6). | [results/SAE_FINDINGS.md](results/SAE_FINDINGS.md) |
| Is the direction stable across layers? | No. P4 layer-21 and layer-35 directions have cosine 0.008, though each separates the contrast texts (Cohen's d 2.5 and 2.9). | [results/SAE_FINDINGS.md](results/SAE_FINDINGS.md) |
| Does the edit move internal representations? | Yes, on held-out texts: +3.9% (CI 2.8–5.0%) at dense gain 1.20; about +90% at gain 8. | [results/p4-n35-heldout-internal-actuation.json](results/p4-n35-heldout-internal-actuation.json) |
| Does it change expressed text? | Not at gain 1.20 (about 0.4% weight change). At gain 8 (12.7%): neuroticism probe score +0.45 sd (95% CI +0.17 to +0.74), rank 1 of 8 traits. Dose curve: null through gain 4, significant from gain 6, +0.80 sd at gain 12 (degeneration 23%). Three random directions with matched weight change: −0.04, −0.03 and −0.08 sd. The exactly sign-reversed edit: −0.31 sd. | [results/BEHAVIOR_FINDINGS.md](results/BEHAVIOR_FINDINGS.md) |
| Does SAE compression preserve gain-8 actuation with less weight modification? | Weight reduction: no substantial reduction. Top-32 and top-128 changed the tensor by 12.42% and 12.32%, nearly the dense edit's 12.67%. Their neuroticism point estimates were +0.12 and +0.19 sd versus +0.45 sd dense. Paired dense-minus-sparse intervals were [+0.011, +0.769] and [-0.070, +0.630] sd. No preservation margin was specified, so behavioral preservation is not classified. | [results/EXPERIMENT_A_FINDINGS.md](results/EXPERIMENT_A_FINDINGS.md) |
| Can the weight update itself be sparsified? | Yes, in this exploratory sample. Keeping the largest 5% of gain-8 delta entries modified 1.31M rather than 26.21M parameters and produced +0.43 sd neuroticism (95% CI +0.15 to +0.70), versus +0.45 sd dense. All 5–50% masks ranked neuroticism first; direct dense-minus-sparse intervals included zero. No equivalence margin was specified. | [results/EXPERIMENT_B1_FINDINGS.md](results/EXPERIMENT_B1_FINDINGS.md) |
| Does sparse-update location matter after norm matching? | Yes in one random-mask comparison. Top-magnitude 5% produced +0.43 sd versus +0.14 sd for a random 5% mask with the same support size and Frobenius norm. The paired difference was +0.28 sd (95% CI +0.03 to +0.56). Top 1%, unscaled random 5%, and bottom 5% did not have intervals excluding zero. | [results/EXPERIMENT_B11_FINDINGS.md](results/EXPERIMENT_B11_FINDINGS.md) |
| Does sparse actuation replicate, and where does it collapse? | On 20 new prompts, dense shifted +0.289 sd and top 5% +0.223 sd; both intervals excluded zero. Top 3% and below did not. The top-5% point estimate retained 77.4% of dense, but the preregistered 75% non-inferiority lower bound was -0.119 sd, so non-inferiority was not established. Five random supports and four simple structured supports did not reproduce the global top-5% point estimate. | [results/EXPERIMENT_B12_FINDINGS.md](results/EXPERIMENT_B12_FINDINGS.md) |
| Do exact sparse coordinates and values matter? | Yes in an exploratory magnitude-preserving screen. Moving the exact top-5% values, shuffling them within fixed support, shuffling signs, or relocating within row/column energy strata removed the positive point estimate across three construction seeds per family. The result depends on precise signed value-to-coordinate pairing, not only support, norm, or value distribution. | [results/EXPERIMENT_B13_FINDINGS.md](results/EXPERIMENT_B13_FINDINGS.md) |
| Does it damage the model? | Little on neutral text: WikiText-2 perplexity 27.19 (control), 27.59 (gain 8, +1.5%), 27.93 (gain 12, +2.7%); a random direction at gain 8 gives 27.61. This is not a test of instruction following. | [results/perplexity-wikitext2.json](results/perplexity-wikitext2.json) |

## Limitations

1. **Replacement probe.** The original corpus-trained probe is unavailable. Probes here are logistic regressions on bge-small embeddings of the contrast texts. For neuroticism, text length alone gives validation AUC 0.95, so the probe partly detects text genre. A length-adjusted estimate is reported, but style confounds remain. No human or LLM judge has read the outputs.
2. **The edit acts before a normalization.** In Gemma 4's graph, `ffn_down` output passes through `ffn_post_norm` (RMS norm with per-channel weights) before joining the residual. The direction was measured after that point and applied before it, so "adds the direction to the residual" is approximate. The random and sign-reversal controls support direction specificity empirically; the mechanism is not isolated. See [docs/METHODS.md](docs/METHODS.md#known-approximation).
3. **Large edit.** The behavioral effect appears at a 12.7% relative change in one tensor. Neutral-text perplexity rose 1.5% at gain 8, the same as a random direction at that dose, but instruction following and other capabilities were not measured.
4. **Small sample, exploratory dose choice.** 20 prompts, 5 seeds, one layer, one tensor, three random-direction controls, no multiple-comparison correction across 8 traits. Gain 8 was chosen after gain 1.20 gave no effect on the same 20 prompts, so the gain-8 result is not a clean confirmatory test, and 8 was not tuned against alternatives. Layer 35 was chosen without a development-split comparison with other layers.
5. **Covarying traits.** At gain 8, agreeableness, openness, extraversion and conscientiousness fall 0.3–0.4 sd. This may be real trait covariance or probe overlap; the study cannot tell.
6. **SAE validity.** The public SAEs were trained on the base model. A third-party report says they reconstruct instruction-tuned activations poorly, and reconstruction on P4 activations was not measured here; only decoder geometry is used, so feature-level conclusions (including the Matryoshka-prefix enrichment) are unvalidated. The SAE is also not shown to be the dictionary behind the sibling study's feature IDs: old and new top-feature IDs do not overlap.
7. **Construction texts.** Contrast texts have confounded length (high ≈ 86 words, low ≈ 41) and contain generated hostile content.
8. **Unpinned llama.cpp.** The exact llama.cpp commit was not recorded; see [vendor/README.md](vendor/README.md).

## Repository layout

| Path | Contents | Guide |
|---|---|---|
| `gguf_wsp.py` | Selective GGUF editor and validator | [docs/METHODS.md](docs/METHODS.md) |
| `sae_decompose.py` | Sparse SAE reconstruction of a direction, Matryoshka-prefix enrichment | [docs/METHODS.md](docs/METHODS.md) |
| `build_caa_from_means.py` | CAA directions from extracted residual means | [docs/METHODS.md](docs/METHODS.md) |
| `generate_sweep.py` | Managed `llama-server` generation sweeps | [docs/REPRODUCE.md](docs/REPRODUCE.md) |
| `train_trait_probes.py`, `score_behavior.py` | Replacement probes and behavioral scoring | [docs/METHODS.md](docs/METHODS.md) |
| `rank_one_edit.py` | OpenWSP/safetensors edit builder; kept for reference, unused in results | [docs/METHODS.md](docs/METHODS.md#openwsp-path-not-used-for-results) |
| `p4_residual_extract/` | C++ tool that captures per-layer residuals from a GGUF | [README](p4_residual_extract/README.md) |
| `scripts/` | Setup, download, rebuild, verification | [README](scripts/README.md) |
| `inputs/` | Data copied from Gemma-SAE-Research | [README](inputs/README.md) |
| `prompts/` | Evaluation prompts | [README](prompts/README.md) |
| `results/` | Every output, report and finding | [README](results/README.md) |
| `saes/` | SAE configs and hash manifest (weights not stored) | [README](saes/README.md) |
| `models/` | Checkpoint hash manifest (weights not stored) | [README](models/README.md) |
| `judges/` | Independent judge model manifest (weights not stored) | [README](judges/README.md) |
| `vendor/` | llama.cpp provenance (source not stored) | [README](vendor/README.md) |
| `docs/` | Methods, reproduction guide, protocol and deviations | [README](docs/README.md) |

## Quick start

Requirements: Linux x86-64, CMake ≥ 3.22, a C++17 compiler, Python ≥ 3.11 with [uv](https://docs.astral.sh/uv/), about 40 GB free disk (6 GB base model + 3.8 GB SAEs + 5.4 GB per edited checkpoint), 16 GB RAM or more. Everything ran on 8 CPU cores without a GPU; generation is about 7–10 tokens/s.

```bash
scripts/download_models.sh        # base GGUF, hash-verified
scripts/setup_llama_cpp.sh        # builds llama.cpp and the residual extractor
scripts/download_saes.sh          # optional: only needed to rerun SAE decomposition
scripts/build_models.sh p4-n35-dense-gain-8-f32   # one edited checkpoint (~5.4 GB)
scripts/verify_models.sh          # compare hashes with models/MANIFEST.json
```

The full pipeline, from residual extraction to scored behavior, is in [docs/REPRODUCE.md](docs/REPRODUCE.md). The committed `results/` contain every intermediate file, so any stage can be re-run independently.

## Provenance and licensing

- Base model: `charconnai/gemma-4-e4b-it-p4`, revision `231953af666a9fc5b890ee0494a9506b74c2269b`, SHA-256 `0866945c…894a44`. It derives from Gemma and is subject to the Gemma terms of use.
- SAEs: `decoderesearch/gemma-4-saes`, revision `bb8e6b333def5cf2667f2cd4b9e67258dae7029b`.
- Code in this repository is MIT-licensed ([LICENSE](LICENSE)). Third-party notices are in [NOTICE](NOTICE). Model and SAE weights are not redistributed here.

## Security notes

- `results/trait_probes.pkl` is deliberately not committed. Pickles execute code on load; regenerate with `train_trait_probes.py`.
- Never commit access tokens. Scripts read none.
