# prompts/

Evaluation prompts. Every prompt begins with the neutral OCEAN tag used by the fine-tune:

```
[OCEAN]O=0.50|C=0.50|E=0.50|A=0.50|N=0.50|Mc=0.05|Nr=0.05|Ps=0.05[/OCEAN]
```

| File | Prompts | Used for |
|---|---:|---|
| `neuroticism_eval.json` | 6 | Early deterministic pilots (temperature 0, one seed). Results in `results/neuroticism-*-sweep.json` and `results/*-pilot.json`. |
| `neuroticism_behavior_20.json` | 20 | The B1/B1.1 behavioral study: situational prompts with neutral wording that does not name a trait. Five seeds each. |
| `neuroticism_behavior_b12_20.json` | 20 | New prompts frozen before B1.2 generation for the preregistered non-inferiority and support-structure evaluation. Five seeds each. |
| `neuroticism_behavior_stage2_80.json` | 80 | Stage 2 neutral situational prompts across eight everyday categories. |

Format: JSON list of `{"id": str, "prompt": str}`. `generate_sweep.py` validates this.

## Observations about the model's behavior

- With the tag present, P4 usually answers as a dialogue partner (short roleplay lines, names such as "Arlo"), not as first-person introspection. Mean output was about 17–20 words. Expressed neuroticism in this format is therefore thin, which limits what any text probe can measure.
- The model sometimes echoes the tag, writes `[/A]`-style fragments, or loops on a token. These count toward the degeneration rate (about 12% in the control).
- Only the neutral `N=0.50` tag was tested. How the edit interacts with `N=0.15` or `N=0.85` tags was not measured.
- Thinking mode is disabled in `generate_sweep.py` (`chat_template_kwargs.enable_thinking=false`). With thinking enabled the model sometimes analyzed the prompt as a classification task.

## Adding prompts

Keep the tag prefix, avoid naming the trait, and rerun both the control and every edited arm on the same prompts and seeds. Comparisons are only valid within one sweep configuration.
