# inputs/

Data copied from the sibling repository [CharacterCraftAI/Gemma-SAE-Research](https://github.com/CharacterCraftAI/Gemma-SAE-Research) (MIT) so this repository runs standalone. They were taken from its `main` branch on 2026-12-06; the commit was not recorded. Do not edit these files.

| File | SHA-256 | What it is |
|---|---|---|
| `caa_contrast_texts.json` | `fe4bc382…06985` | 8 traits × `high`/`low` × 200 texts each. Selected by the sibling study as the top and bottom 200 labeled assistant responses per trait, filtered to 15–220 words. The labeling corpus is not available, so the selection cannot be audited or regenerated. |
| `e4b_mlx_directions.npz` | `e8a3d62e…57da7` | 16 unit vectors of shape `(2560,)`: 8 traits × layers 15 and 20, built by the sibling study on an abliterated base plus MLX LoRA adapters. **Not built on P4.** Used only for the early layer-20 series and as a comparison baseline (cosine 0.302 with the P4 layer-21 direction). |
| `e4b_dense_actuate_results.json` | `b2f98c90…65703` | Sibling results: layer-35 top control feature IDs and actuation slopes. Used for the feature-ID overlap check (zero overlap with the new top-32 set). |
| `e4b_split_neuroticism.json` | `0dafb1ae…36952` | Sibling results: encoder/control feature rankings. Not used in any computation here; kept for reference. |

Full hashes: run `sha256sum inputs/*`.

## Things to know

- **Length confound.** For neuroticism, high texts average about 86 words and low texts about 41. A length-only classifier reaches validation AUC 0.95. Anything learned from these texts may reflect style or length.
- **Content.** Many high-class texts are hostile, manipulative or distressing generated dialogue. They are research data, not examples to imitate.
- **Index use.** Indices 0–49 build directions; 100–149 are held out; probes train on 0–99 and 150–199 and validate on 100–149. The probe training set overlaps the direction-construction set (0–49).
