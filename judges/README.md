# judges/

Independent evaluation models are downloaded locally and excluded from git. `MANIFEST.json` pins their source revisions, files, sizes, hashes, licenses, and research roles.

```bash
scripts/download_judges.sh
```

Stage 2 uses the official Qwen3-4B Q4_K_M GGUF as a deterministic blinded judge. The edited research model is Gemma-family, so the judge is from a different model family. Raw judge outputs and evidence strings are committed; model weights are not.
