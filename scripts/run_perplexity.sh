#!/usr/bin/env bash
# Neutral-text perplexity check for one or more checkpoints (about 3 minutes each on 8 cores).
# Usage: scripts/run_perplexity.sh models/a.gguf [models/b.gguf ...]
source "$(dirname "$0")/common.sh"
if [ ! -f data/wikitext2-test.raw ]; then
  mkdir -p data
  uv run --with pandas --with pyarrow python - <<'PY'
import pandas as pd, urllib.request
u = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet"
urllib.request.urlretrieve(u, "/tmp/wt2.parquet")
open("data/wikitext2-test.raw", "w").write("".join(pd.read_parquet("/tmp/wt2.parquet")["text"].tolist()))
PY
fi
cmake --build vendor/llama.cpp/build --target llama-perplexity -j"$(nproc)" > /dev/null
for m in "$@"; do
  printf '%s: ' "$m"
  vendor/llama.cpp/build/bin/llama-perplexity -m "$m" -f data/wikitext2-test.raw -c 512 --chunks 16 -t 8 2>&1 | grep "Final estimate"
done
