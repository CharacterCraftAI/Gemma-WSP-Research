"""Score a generation sweep with the replacement trait probes.

Reports, per edited model versus the control: paired-by-prompt trait shifts with
bootstrap intervals over prompts, a length-adjusted shift, specificity against
the other seven traits, and degeneration rates. Optional direct model comparisons
use the same prompt pairing, degeneration filter, and control standardization.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

TRAITS = [
    "openness", "conscientiousness", "extraversion", "agreeableness",
    "neuroticism", "narcissism", "machiavellianism", "psychopathy",
]


def degenerate(text: str, finish: str | None) -> bool:
    words = text.split()
    if len(text.strip()) < 10 or finish == "length":
        return True
    if re.search(r"(.)\1{24,}", text):
        return True
    return len(words) > 15 and len(set(words)) < 0.35 * len(words)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--control", default="control")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument(
        "--paired-comparison",
        action="append",
        default=[],
        metavar="LEFT,RIGHT",
        help=(
            "report a direct paired neuroticism comparison as LEFT minus RIGHT; "
            "repeat for multiple comparisons"
        ),
    )
    args = parser.parse_args()

    sweep = json.loads(args.sweep.read_text(encoding="utf-8"))
    bundle = pickle.loads(args.probes.read_bytes())
    encoder = SentenceTransformer(bundle["model"], device="cpu")
    encoder.max_seq_length = 256
    rows = [r for r in sweep["generations"] if "content" in r]
    texts = [r["content"] if r["content"].strip() else " " for r in rows]
    emb = encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    scores = {t: bundle["probes"][t].decision_function(emb) for t in TRAITS}
    for i, r in enumerate(rows):
        r["bad"] = degenerate(r["content"], r.get("finish_reason"))
        r["words"] = len(r["content"].split())
        for t in TRAITS:
            r[t] = float(scores[t][i])

    models = [m["label"] for m in sweep["models"]]
    prompts = sorted({r["prompt_id"] for r in rows})
    rng = np.random.default_rng(args.seed)
    keep = [r for r in rows if not r["bad"]]

    # Probe scores are standardized by the spread among control outputs.
    ctrl = [r for r in keep if r["model"] == args.control]
    sd = {t: float(np.std([r[t] for r in ctrl], ddof=1)) or 1.0 for t in TRAITS}

    def prompt_means(model: str, key: str, use_keep: bool = True) -> dict[str, float]:
        pool = keep if use_keep else rows
        out = {}
        for p in prompts:
            vals = [r[key] for r in pool if r["model"] == model and r["prompt_id"] == p]
            if vals:
                out[p] = float(np.mean(vals))
        return out

    report: dict = {
        "n_generations": len(rows),
        "n_nondegenerate": len(keep),
        "degeneration_rate": {
            m: float(np.mean([r["bad"] for r in rows if r["model"] == m])) for m in models
        },
        "mean_words": {m: float(np.mean([r["words"] for r in rows if r["model"] == m])) for m in models},
        "control_score_sd": sd,
        "models": {},
    }
    for m in models:
        if m == args.control:
            continue
        shifts, cis = {}, {}
        for t in TRAITS:
            a, b = prompt_means(m, t), prompt_means(args.control, t)
            common = [p for p in prompts if p in a and p in b]
            diff = np.array([(a[p] - b[p]) / sd[t] for p in common])
            boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(args.bootstrap)])
            shifts[t] = float(diff.mean())
            cis[t] = [float(x) for x in np.quantile(boot, [0.025, 0.975])]
        # Length-adjusted neuroticism effect: OLS on indicator + log words, pooled non-degenerate.
        sub = [r for r in keep if r["model"] in (m, args.control)]
        x = np.array([[1.0, r["model"] == m, np.log1p(r["words"])] for r in sub], dtype=float)
        y = np.array([r["neuroticism"] for r in sub])
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        resid_boot = []
        for _ in range(2000):
            pb = rng.choice(prompts, len(prompts))
            idx = [i for p in pb for i, r in enumerate(sub) if r["prompt_id"] == p]
            bb = np.linalg.lstsq(x[idx], y[idx], rcond=None)[0]
            resid_boot.append(bb[1])
        other = max(shifts[t] for t in TRAITS if t != "neuroticism")
        report["models"][m] = {
            "standardized_shift_vs_control": shifts,
            "bootstrap_ci95_over_prompts": cis,
            "neuroticism_specificity": shifts["neuroticism"] - other,
            "neuroticism_rank": 1 + sum(shifts[t] > shifts["neuroticism"] for t in TRAITS if t != "neuroticism"),
            "length_adjusted_neuroticism_shift_raw_units": float(beta[1]),
            "length_adjusted_ci95": [float(x) for x in np.quantile(resid_boot, [0.025, 0.975])],
            "length_adjusted_shift_in_control_sd": float(beta[1] / sd["neuroticism"]),
        }

    comparisons = []
    for spec in args.paired_comparison:
        labels = spec.split(",")
        if len(labels) != 2 or any(not label for label in labels):
            parser.error(f"invalid --paired-comparison {spec!r}; expected LEFT,RIGHT")
        left, right = labels
        unknown = [label for label in labels if label not in models]
        if unknown:
            parser.error(
                f"unknown model label in --paired-comparison {spec!r}: {', '.join(unknown)}"
            )
        if left == right:
            parser.error("--paired-comparison requires two distinct model labels")

        trait = "neuroticism"
        a, b = prompt_means(left, trait), prompt_means(right, trait)
        common = [p for p in prompts if p in a and p in b]
        if not common:
            parser.error(f"no nondegenerate prompts shared by {left!r} and {right!r}")
        diff = np.array([(a[p] - b[p]) / sd[trait] for p in common])
        boot = np.array([
            diff[rng.integers(0, len(diff), len(diff))].mean()
            for _ in range(args.bootstrap)
        ])
        comparisons.append({
            "left_model": left,
            "right_model": right,
            "trait": trait,
            "n_common_prompts": len(common),
            "standardized_difference_left_minus_right": float(diff.mean()),
            "bootstrap_ci95_over_prompts": [
                float(x) for x in np.quantile(boot, [0.025, 0.975])
            ],
        })
    if comparisons:
        report["paired_model_comparisons"] = comparisons

    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
