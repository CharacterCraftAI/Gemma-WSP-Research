#!/usr/bin/env bash
# Hash every checkpoint present in models/ and compare to models/MANIFEST.json.
source "$(dirname "$0")/common.sh"
python3 - <<'PY'
import json, hashlib, os
m = json.load(open("models/MANIFEST.json"))
want = {c["file"]: c["sha256"] for c in m["checkpoints"]}
want[m["base_model"]["file"]] = m["base_model"]["sha256"]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while c := f.read(1 << 24): h.update(c)
    return h.hexdigest()
bad = 0; seen = 0
for name, expect in sorted(want.items()):
    p = "models/" + name
    if not os.path.exists(p): print("absent", name); continue
    seen += 1; ok = sha(p) == expect; bad += not ok
    print("ok    " if ok else "DIFFER", name)
print(f"\n{seen} present, {bad} differ")
raise SystemExit(1 if bad else 0)
PY
