"""Train replacement trait probes from the shipped contrast texts.

Each trait gets a logistic probe over normalized sentence embeddings
(high vs low). Training uses texts 0-99 and 150-199 per class; texts 100-149
are validation. Length is reported as a confound baseline.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

TRAIN = list(range(100)) + list(range(150, 200))
VALID = list(range(100, 150))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contrast", type=Path, required=True)
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.contrast.read_text(encoding="utf-8"))
    encoder = SentenceTransformer(args.model, device="cpu")
    encoder.max_seq_length = 256

    def embed(texts: list[str]) -> np.ndarray:
        return encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    probes, report = {}, {}
    for trait, sides in data.items():
        highs, lows = sides["high"], sides["low"]
        x_tr = embed([highs[i] for i in TRAIN] + [lows[i] for i in TRAIN])
        y_tr = np.array([1] * len(TRAIN) + [0] * len(TRAIN))
        x_va = embed([highs[i] for i in VALID] + [lows[i] for i in VALID])
        y_va = np.array([1] * len(VALID) + [0] * len(VALID))
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(x_tr, y_tr)
        lengths = np.array([len(highs[i].split()) for i in VALID] + [len(lows[i].split()) for i in VALID])
        report[trait] = {
            "validation_auc": float(roc_auc_score(y_va, clf.decision_function(x_va))),
            "length_only_validation_auc": float(roc_auc_score(y_va, lengths)),
            "n_train": len(y_tr),
            "n_validation": len(y_va),
        }
        probes[trait] = clf

    with args.output.open("wb") as handle:
        pickle.dump({"model": args.model, "probes": probes}, handle)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
