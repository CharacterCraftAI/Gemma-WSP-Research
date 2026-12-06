#!/usr/bin/env bash
# Fetch and build llama.cpp (CPU) plus the standalone residual extractor.
# The study used a master snapshot downloaded 2026-12-06 whose commit was not recorded.
# Set LLAMA_CPP_REF to a commit/branch to pin; vendor/LLAMA_CPP_PROVENANCE.json lets you
# check whether your checkout matches the study snapshot (scripts/verify_vendor.sh).
source "$(dirname "$0")/common.sh"
REF="${LLAMA_CPP_REF:-master}"
if [ ! -d vendor/llama.cpp ]; then
  mkdir -p vendor
  curl -fL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$REF" -o /tmp/llama.cpp.tar.gz
  tar -xzf /tmp/llama.cpp.tar.gz -C vendor
  mv vendor/llama.cpp-* vendor/llama.cpp
fi
cmake -S vendor/llama.cpp -B vendor/llama.cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build vendor/llama.cpp/build --target llama-cli llama-server -j"$(nproc)"
cmake -S p4_residual_extract -B p4_residual_extract/build -DCMAKE_BUILD_TYPE=Release
cmake --build p4_residual_extract/build --parallel
echo "built: vendor/llama.cpp/build/bin/{llama-cli,llama-server}, p4_residual_extract/build/p4-residual-extract"
