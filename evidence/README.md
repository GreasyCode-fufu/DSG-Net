# Evidence index and protocol map

This directory contains publishable aggregate records derived from the read-only source snapshot, plus original summary documents retained byte-for-byte. Per-image rows, image paths, raw runs, weights, feature banks, and caches are excluded; see [LINEAGE.json](LINEAGE.json) for per-file source paths and SHA-256 values and [PROVENANCE.md](PROVENANCE.md) for the full provenance/limits narrative.

## Where the final scheme lives

| Item | File |
| --- | --- |
| Dataset split/class counts, zero cross-split byte/filename-suffix groups | `aggregate/round2/dataset_provenance.json` |
| Final selected recipe and mean test metrics | `aggregate/round4/final/selection.json`, `aggregate/指标总表.csv` |
| Final per-seed metrics (val/test) | `aggregate/round4/final/per_seed.csv` (filter `family=final_calibration_grid`, `recipe=affine_natural_gate1.01_penalty0.06`) |
| Final metrics/confusion matrices | `aggregate/round4/selected/final_affine/live/seed{42,43,44}/{val,test}/results.json` |
| Final fitted parameters (affine) | `aggregate/round4/selected/final_affine/fit/seed{42,43,44}/val/provenance.json` |
| Normal-boundary fitted parameters | `aggregate/round4/selected/fit/seed{42,43,44}/val/provenance.json` |
| Base lesion-gallery trust parameters | `aggregate/round4/selected/base/cap0.775_penalty0.075_gate0.998_balanced_k36/seed{42,43,44}/val/provenance.json` |
| Interpolated/deployment checkpoint source hashes and alphas | `aggregate/round4/interpolated_checkpoint_sources.json` |
| Live replay equality with cached evaluation (six prediction hashes) | `aggregate/round4/final/archive_replay.json`, `aggregate/迁移复现校验.json` |
| Selected result manifest | `aggregate/round4/selected/final_affine/result_manifest.json` |

Final mean test metrics (CLE_ac_v1, fixed test split, seeds 42/43/44): Macro-F1 `0.9722560905539376`, Accuracy `0.9722222222222222`, Macro-AUROC `0.9973290870465208`, mean backbone forwards `1.0`. These are archived aggregate values; they were not recomputed from images here because data/weights are external.

## Baseline vs intermediate DSG-Net vs final scheme

- **ConvNeXt-T baseline** (`convnext_tiny`, code `code/DSG-Net-copy/models/Convnext.py`): historical test Macro-F1 `0.9558274397885306`; matched 64-epoch `r4_plain` test Macro-F1 `0.9573867882548789`; same-loader seed-42 test Macro-F1 `0.9581604784771051`.
- **Original intermediate DSG-Net** (`convnext_tiny_cle_oca_strip`, code snapshot `code/DSG-Net-original/`, not baseline): historical test Macro-F1 `0.9623417870313056`; matched 64-epoch `r4_dsg` test Macro-F1 `0.9563036694465501`; same-loader seed-42 test Macro-F1 `0.9650027479295772`.
- **Final round-4 system** (`affine_natural_gate1.01_penalty0.06`, interpolated weights + train-gallery retrieval + normal check + affine calibration): test Macro-F1 `0.9722560905539376`.

Key files: `aggregate/round4/historical/comparison.csv`, `aggregate/round4/final/training/models.csv`, `aggregate/round4/final/training/per_seed.csv`, `aggregate/round4/final/per_seed.csv`.

## Protocols that differ (do not mix rows)

1. **Historical pair (300-epoch metadata, old archive)**: `historical/convnext/*` (`M1_bl_s42/43/44`) and `historical/dsg/*` (`DSG_oca_strip_s42/43/44`), single original-image evaluation (`recipe=raw`), ImageNet init, unweighted CE, lr 1e-4, wd 0.05, batch 32, early stop 30. Archived manifest records `protocol_version=v2_independent_loader_rng`; the round-4 narrative separately notes the old training directory had one train image byte mismatch vs the current tree (val/test identical) and that a later `same_loader` revalidation used independent loader RNGs. Keep historical rows separate from matched/same-loader rows.
2. **Round-4 matched controls (64 epochs, early stop 12)**: `family=matched` rows in `round4/final/training/*`, trained from current train split through `train_dsg_trial.py`; `r4_plain` is the ConvNeXt-T control, `r4_dsg` the original DSG-Net architecture, `r4_joint` the round-4 OCA/DOSE variant. In `models.csv`, only three-seed complete families appear (historical, matched, distillation); `per_seed.csv` additionally contains `same_loader` and partial architectures (also listed in `training/incomplete.json`).
3. **Same-loader revalidation (seed 42 only)**: `family=same_loader` rows in `round4/final/training/per_seed.csv`; independent loader RNGs (`seed`, `seed+100000`). Do not average these with the seed-42/43/44 matched rows.
4. **Rounds 1-3 inference policies** (multi-view/rotation/flip/gallery) are in `round1/`–`round3/`; their forward counts exceed 1 and are not single-forward results. Round-4 final reports mean backbone forwards 1.0, but train-gallery retrieval still adds non-backbone compute.
5. **Round-1 probe labels**: the original round-1 probe tables used `model=baseline` for the intermediate DSG-Net reference rows; staged copies in `round1/` were relabeled `original_dsg` with explicit lineage. `baseline` in `指标总表.csv`/`逐种子对比.csv` is genuinely the ConvNeXt-T baseline.
6. **Selected provenance labels**: staged `provenance.json` files whose legacy `checkpoint` identifies an intermediate DSG-Net (`DSG_oca_strip_*`) or historical ConvNeXt-T (`M1_bl_*`) were normalized to `original_dsg_oca_strip` / `convnext_tiny` with `_staging_label_normalization` notes; other internal recipe tags such as `r4_dsg` are retained as recipe identifiers.

## Selection and process records

- Round-4 complete/partial counts: `aggregate/round4/final/selection.json` (1,327 complete; 13 partial), `aggregate/round4/final/partial.json`.
- Sanitized process stop summary (counts/window only; original PIDs/commands excluded): `aggregate/round4/final/stop_summary.json`.
- Ranking and per-seed tables: `aggregate/round4/final/ranking.csv`, `aggregate/round4/final/per_seed.csv`, `aggregate/round1/`, `aggregate/round2/`, `aggregate/round3/`.
- Paired/bootstrap records: `aggregate/round4/selected/bootstrap_vs_round3.json`, `bootstrap_vs_convnext.json`, `paired_vs_round3.json`, `aggregate/round3/paired_vs_round2.json`, `aggregate/round3/bootstrap_vs_round2.json`.
- Migration replay verification: `aggregate/迁移复现校验.json`; source code `aggregate/replay_round4.py` (expects the original server archive's sibling checkout layout and external runs/weights/galleries; run from that archive when external artifacts are available); original summary `优化说明.md`.

## Transformations and exclusions

- **Excluded per-image predictions**: 42 `predictions.csv` files under `round3/selected/live/`, `round4/historical/**/raw|turns_gallery/`, `round4/selected/live/`, `round4/selected/final_affine/live/` (each contained `image_path` and per-image probabilities/labels). Counts/source pattern in `LINEAGE.json`.
- **Sanitized historical manifest**: `aggregate/round4/historical/manifest.json` removes one mismatched sample filename from `dataset_comparison.train.byte_mismatches`; it is replaced by `byte_mismatch_count: 1`. Pairs/checkpoint metadata preserved.
- **Sanitized stop record**: original `round4/final/stop.json` (PIDs, command lines, working directories) excluded and replaced by aggregate `stop_summary.json`.
- **Normalized labels**: 36 provenance JSONs and three round-1 probe CSVs transformed as described above; transformations and source hashes recorded in `LINEAGE.json`.
- **Not staged here**: raw `runs/`/`audit/` trees, weights, feature banks, datasets/images, both `docs/writing/` directories (unrelated unpublished prior manuscript drafting artifacts, including `.docx`/text files), caches, nested `.git`, duplicate copy `experiment_data/` (identical CSVs are staged once under `code/DSG-Net-original/experiment_data/`, not as final CLE evidence).

See [PROVENANCE.md](PROVENANCE.md) for exact checkpoint/hash tables, external paths, and limits.
