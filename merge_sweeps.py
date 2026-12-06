"""Merge per-model generation sweeps into one file for score_behavior.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path, help="Sweeps to merge; the first provides config and prompts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    merged = json.loads(args.inputs[0].read_text(encoding="utf-8"))
    seen = {m["label"] for m in merged["models"]}
    for path in args.inputs[1:]:
        part = json.loads(path.read_text(encoding="utf-8"))
        if part["config"] != merged["config"] or part["prompts"] != merged["prompts"]:
            raise SystemExit(f"{path} used a different config or prompt set")
        for model in part["models"]:
            if model["label"] in seen:
                raise SystemExit(f"duplicate model label {model['label']!r}")
            seen.add(model["label"])
        merged["models"] += part["models"]
        merged["generations"] += part["generations"]
    args.output.write_text(json.dumps(merged, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(merged['generations'])} generations from {len(args.inputs)} sweeps to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
