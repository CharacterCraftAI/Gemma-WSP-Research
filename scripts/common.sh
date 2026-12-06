# Sourced by the other scripts. Resolves the repo root and defines helpers.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/vendor/llama.cpp/gguf-py${PYTHONPATH:+:$PYTHONPATH}"

check_sha256() {  # check_sha256 FILE EXPECTED
  local actual
  actual="$(sha256sum "$1" | cut -d' ' -f1)"
  if [ "$actual" != "$2" ]; then
    echo "SHA-256 mismatch for $1" >&2; echo "  expected $2" >&2; echo "  actual   $actual" >&2
    return 1
  fi
  echo "ok  $1"
}
