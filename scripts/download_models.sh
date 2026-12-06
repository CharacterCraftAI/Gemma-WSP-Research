#!/usr/bin/env bash
# Download the pinned P4 GGUF (5.3 GB) into models/ and verify its hash.
source "$(dirname "$0")/common.sh"
REV=231953af666a9fc5b890ee0494a9506b74c2269b
FILE=gemma-4-e4b-it-P4-Q4_K_M.gguf
SHA=0866945cb718a70c852a202214d9dd1990bb25db5f1b7188cc644f2708894a44
mkdir -p models
curl -fL --continue-at - "https://huggingface.co/charconnai/gemma-4-e4b-it-p4/resolve/$REV/$FILE" -o "models/$FILE"
check_sha256 "models/$FILE" "$SHA"
