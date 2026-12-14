#!/usr/bin/env bash
# Download and verify the pinned independent stage-2 judge.
source "$(dirname "$0")/common.sh"
REPO=Qwen/Qwen3-4B-GGUF
REV=bc640142c66e1fdd12af0bd68f40445458f3869b
FILE=Qwen3-4B-Q4_K_M.gguf
SHA=7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5
mkdir -p judges
curl -fL --continue-at - "https://huggingface.co/$REPO/resolve/$REV/$FILE" -o "judges/$FILE"
check_sha256 "judges/$FILE" "$SHA"
