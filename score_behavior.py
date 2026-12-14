"""Score a generation sweep with the replacement trait probes.

Reports, per edited model versus the control: paired-by-prompt trait shifts with
bootstrap intervals over prompts, a length-adjusted shift, specificity against
the other seven traits, and degeneration rates. Optional direct model comparisons
and relative non-inferiority tests use the same prompt pairing, degeneration
filter, and control standardization.
"""

from __future__ import annotations

import argparse
import hashlib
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
    parser.add_argument(
        "--relative-noninferiority",
        action="append",
        default=[],
        metavar="TEST,REFERENCE,RETENTION,ALPHA",
        help=(
            "test whether TEST retains the specified fraction of REFERENCE's "
            "control-relative neuroticism effect; repeat for multiple tests"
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

    def analysis_rng(*parts: str) -> np.random.Generator:
        material = "|".join((str(args.seed), *parts)).encode("utf-8")
        derived_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little")
        return np.random.default_rng(derived_seed)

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
        "analysis_config": {
            "bootstrap_replicates": args.bootstrap,
            "bootstrap_seed": args.seed,
            "rng_derivation": "sha256(base_seed|analysis_identity)",
            "length_adjusted_bootstrap_replicates": 2000,
        },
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
            trait_rng = analysis_rng("model", m, t, "shift")
            boot = np.array([
                diff[trait_rng.integers(0, len(diff), len(diff))].mean()
                for _ in range(args.bootstrap)
            ])
            shifts[t] = float(diff.mean())
            cis[t] = [float(x) for x in np.quantile(boot, [0.025, 0.975])]
        # Length-adjusted neuroticism effect: OLS on indicator + log words, pooled non-degenerate.
        sub = [r for r in keep if r["model"] in (m, args.control)]
        x = np.array([[1.0, r["model"] == m, np.log1p(r["words"])] for r in sub], dtype=float)
        y = np.array([r["neuroticism"] for r in sub])
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        resid_boot = []
        length_rng = analysis_rng("model", m, "length_adjusted")
        for _ in range(2000):
            pb = length_rng.choice(prompts, len(prompts))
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
        comparison_rng = analysis_rng("paired", left, right, trait)
        boot = np.array([
            diff[comparison_rng.integers(0, len(diff), len(diff))].mean()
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

    noninferiority_comparisons = []
    for spec in args.relative_noninferiority:
        parts = spec.split(",")
        if len(parts) != 4 or any(not part for part in parts):
            parser.error(
                f"invalid --relative-noninferiority {spec!r}; "
                "expected TEST,REFERENCE,RETENTION,ALPHA"
            )
        test_model, reference_model, retention_text, alpha_text = parts
        try:
            retention = float(retention_text)
            alpha = float(alpha_text)
        except ValueError:
            parser.error(
                f"invalid numeric value in --relative-noninferiority {spec!r}"
            )
        if not np.isfinite(retention) or not 0 < retention <= 1:
            parser.error("non-inferiority retention must satisfy 0 < retention <= 1")
        if not np.isfinite(alpha) or not 0 < alpha < 0.5:
            parser.error("non-inferiority alpha must satisfy 0 < alpha < 0.5")
        labels = (test_model, reference_model, args.control)
        unknown = [label for label in labels if label not in models]
        if unknown:
            parser.error(
                f"unknown model label in --relative-noninferiority {spec!r}: "
                f"{', '.join(unknown)}"
            )
        if len(set(labels)) != 3:
            parser.error(
                "relative non-inferiority requires distinct test, reference, and control models"
            )

        trait = "neuroticism"
        test_means = prompt_means(test_model, trait)
        reference_means = prompt_means(reference_model, trait)
        control_means = prompt_means(args.control, trait)
        common = [
            prompt
            for prompt in prompts
            if prompt in test_means
            and prompt in reference_means
            and prompt in control_means
        ]
        if not common:
            parser.error(
                f"no nondegenerate prompts shared by {test_model!r}, "
                f"{reference_model!r}, and {args.control!r}"
            )
        reference_effect = np.array([
            (reference_means[prompt] - control_means[prompt]) / sd[trait]
            for prompt in common
        ])
        contrast = np.array([
            (
                (test_means[prompt] - control_means[prompt])
                - retention * (reference_means[prompt] - control_means[prompt])
            )
            / sd[trait]
            for prompt in common
        ])
        noninferiority_rng = analysis_rng(
            "relative_noninferiority",
            test_model,
            reference_model,
            args.control,
            trait,
            str(retention),
            str(alpha),
        )
        draws = noninferiority_rng.integers(
            0, len(common), size=(args.bootstrap, len(common))
        )
        contrast_boot = contrast[draws].mean(axis=1)
        reference_boot = reference_effect[draws].mean(axis=1)
        lower_bound = float(np.quantile(contrast_boot, alpha))
        reference_ci = [
            float(value) for value in np.quantile(reference_boot, [0.025, 0.975])
        ]
        noninferiority_comparisons.append({
            "test_model": test_model,
            "reference_model": reference_model,
            "control_model": args.control,
            "trait": trait,
            "retention_fraction": retention,
            "n_common_prompts": len(common),
            "standardized_contrast_test_minus_retention_reference": float(
                contrast.mean()
            ),
            "bootstrap_lower_confidence_bound_over_prompts": lower_bound,
            "confidence_level_one_sided": 1.0 - alpha,
            "alpha": alpha,
            "noninferior_statistical_test": lower_bound > 0,
            "reference_standardized_shift_on_common_prompts": float(
                reference_effect.mean()
            ),
            "reference_bootstrap_ci95_over_common_prompts": reference_ci,
            "assay_sensitivity_reference_ci_excludes_zero": reference_ci[0] > 0,
            "bootstrap_method": "percentile_prompt_resampling",
            "bootstrap_replicates": args.bootstrap,
            "bootstrap_seed": args.seed,
            "null_hypothesis": "contrast <= 0",
            "alternative_hypothesis": "contrast > 0",
        })
    if noninferiority_comparisons:
        report["relative_noninferiority_comparisons"] = noninferiority_comparisons

    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
