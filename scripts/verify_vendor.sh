#!/usr/bin/env bash
# Compare key vendored llama.cpp files to the hashes recorded for the study snapshot.
source "$(dirname "$0")/common.sh"
python3 - <<'PY'
import json, hashlib
prov = json.load(open("vendor/LLAMA_CPP_PROVENANCE.json"))
bad = 0
for rel, want in prov["key_file_sha256"].items():
    got = hashlib.sha256(open("vendor/llama.cpp/" + rel, "rb").read()).hexdigest()
    status = "ok  " if got == want else "DIFF"
    bad += got != want
    print(status, rel)
print("\nAll key files match the study snapshot." if not bad else
      f"\n{bad} file(s) differ. Rebuilds may not be bit-identical; compare against models/MANIFEST.json.")
PY
