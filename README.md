# DSG-Net

DSG-Net is a research repository documenting the DSG-Net CLE image-classification experiments: the final round-4 scheme code, the ConvNeXt-T baseline comparison, the original intermediate DSG-Net snapshot, the original analysis files, and aggregate experimental records with provenance. Dataset images, model weights, and feature banks are external and are not included in this repository.

## Repository map

| What you need | Where to look |
| --- | --- |
| Final round-4 scheme code | [`code/DSG-Net-copy/run_dsg_round4_onepass_live.py`](code/DSG-Net-copy/run_dsg_round4_onepass_live.py) plus `dsg_round4_*.py`, `dsg_round2_*.py`, [`models/`](code/DSG-Net-copy/models/) (entry point described in [`code/README.md`](code/README.md)) |
| ConvNeXt-T baseline code | [`models/Convnext.py`](code/DSG-Net-copy/models/Convnext.py) (`convnext_tiny`), registry in [`cle_fair_common.py`](code/DSG-Net-copy/cle_fair_common.py) / [`evaluate.py`](code/DSG-Net-copy/evaluate.py), training [`train_cle_fair.py`](code/DSG-Net-copy/train_cle_fair.py), evaluation [`evaluate.py`](code/DSG-Net-copy/evaluate.py) |
| Original intermediate DSG-Net source (not baseline) | [`code/DSG-Net-original/`](code/DSG-Net-original/) (byte copy of the pre-round-4 `DSG-Net` directory) |
| Original two-file analysis (byte-for-byte) | [`analysis/创新性分析/DSG-Net最终方案创新性分析.md`](analysis/创新性分析/DSG-Net最终方案创新性分析.md), [`analysis/创新性分析/HANDOFF.md`](analysis/创新性分析/HANDOFF.md) |
| Aggregate metrics, selections, histories, provenance | [`evidence/aggregate/`](evidence/aggregate/), index in [`evidence/README.md`](evidence/README.md) |
| Protocol, weights, external resources, lineage, limits | [`evidence/PROVENANCE.md`](evidence/PROVENANCE.md), [`evidence/LINEAGE.json`](evidence/LINEAGE.json), [`evidence/优化说明.md`](evidence/优化说明.md) |

## Final scheme (round 4)

- **Dataset**: `CLE_ac_v1` three-class CLE classification; fixed split 2,077 train / 427 val / 576 test. This fixed test split was reused for multi-round development selection; it is not an independent patient test set.
- **Selected configuration**: `final_calibration_grid/affine_natural_gate1.01_penalty0.06` (top of 1,327 complete three-seed configurations; 13 partial configurations retained in the source archive).
- **Inference entry point**: `code/DSG-Net-copy/run_dsg_round4_onepass_live.py`. The recorded sources are in `evidence/aggregate/round4/selected/base/`, `evidence/aggregate/round4/selected/fit/`, and `evidence/aggregate/round4/selected/final_affine/fit/`.
- **What the final scheme does**: (1) per-seed tensor interpolation of the original DSG-Net checkpoint with an independently trained same-architecture `r2_full_decay` checkpoint (alpha 0.35 / 0.65 / 0.65 for seeds 42/43/44); (2) one backbone forward; for max probability below 0.998, a 36-neighbor lesion gallery query from train-only features updates the benign/malignant odds with validation-fitted trust bounds; (3) a 24-neighbor all-train gallery check adjusts the normal-vs-lesion boundary; (4) validation-fitted bounded affine calibration (threshold 1.01, regularization 0.06). Per-seed fitted parameters and hashes are in the provenance JSON files linked above.
- **Mean test metrics over seeds 42/43/44**: Macro-F1 `0.9722560905539376` (97.2256%), Accuracy `0.9722222222222222` (97.2222%), Macro-AUROC `0.9973290870465208` (99.7329%), mean backbone forwards `1.0`. See `evidence/aggregate/指标总表.csv`, `evidence/aggregate/round4/final/selection.json`, and `evidence/aggregate/round4/final/per_seed.csv`.
- **Interpretation limit**: the final headline is for the full system (interpolated weights + gallery/retrieval checks + calibration). The round-4 matched 64-epoch training controls report `r4_plain` (ConvNeXt-T) test Macro-F1 `0.957387` vs `r4_dsg` `0.956304` (and `r4_joint` `0.956879`), so the training-only comparison does not show a positive DSG architecture delta in that protocol. See `evidence/aggregate/round4/final/training/models.csv` and `evidence/PROVENANCE.md`.

## Baseline clarification (important)

- The **ConvNeXt-T baseline** is `convnext_tiny` from `code/DSG-Net-copy/models/Convnext.py` (also present byte-identically in `code/DSG-Net-original/models/Convnext.py`), registered in `cle_fair_common.py` and `evaluate.py`, trained by `train_cle_fair.py --model convnext_tiny`, and evaluated by `evaluate.py --model convnext_tiny`. Historical baseline weights are external (`/home/login/data/cle/auto/codex/Classification/weights/cle_auto/M1_bl_s{42,43,44}/convnext_tiny/model_best.pth`); hashes and training metadata are archived in `evidence/aggregate/round4/historical/manifest.json`.
- The **original DSG-Net** (`convnext_tiny_cle_oca_strip`, ConvNeXt-T + OCA + DOSE-Strip) is an intermediate architecture and is **not** the baseline. Its byte snapshot is in `code/DSG-Net-original/`; historical metrics are the `original_dsg` stage in `evidence/aggregate/指标总表.csv` (test Macro-F1 `0.962342`). Some legacy source metadata/scripts used the internal tag `baseline` for this intermediate checkpoint; staged provenance files were normalized to `original_dsg_oca_strip` / `convnext_tiny` with lineage, and the legacy code strings are documented in `code/README.md`.
- **Protocol differences to keep separate**: the historical pair (`M1_bl_s*` vs `DSG_oca_strip_s*`) records 300-epoch training metadata and one training image with differing bytes in the old archive (val/test identical); the round-4 matched controls use 64 epochs / early stop 12 on the current train directory; a separate `same_loader` seed-42 revalidation used independent loader RNGs. See `evidence/PROVENANCE.md` for the exact table and file pointers.

## Original analysis notice

`analysis/创新性分析/` preserves the two original analysis files byte-for-byte as requested. They are the original authors' analysis/claims and are not rewritten or endorsed here. Citation beliefs and novelty statements in original docs should be checked against the cited primary sources.

## Included vs excluded

- **Included**: runtime source code, model definitions, training/evaluation scripts, retained original docs (excluding `docs/writing/`), the two original analysis files, and aggregate experimental records with provenance.
- **Excluded**: raw datasets/images; model weights (`.pth`/`.pt`); feature banks/embeddings (`.npz`); raw `runs/` and `audit/` trees; 42 per-image `predictions.csv` files containing image paths and individual-level rows; process IDs/command lines from `stop.json` (replaced by aggregate `stop_summary.json`); both `docs/writing/` directories (unrelated unpublished prior manuscript drafting artifacts, including `.docx`/text files); caches; nested `.git` metadata; credentials/secrets. Details and per-file source hashes are in `evidence/README.md` and `evidence/LINEAGE.json`.

## External resources required for execution (not in repository)

- Dataset root: `/home/login/data/cle/auto/ZCode/Classification/datasets/cle_ac_v1` (train/val/test counts 2,077/427/576).
- ImageNet initialization: `/home/login/data/cle/sunfuxiang/classifyML/pth/convnext_tiny_1k_224_ema.pth`, SHA-256 `14f3164e3ea6ac32ab3f574f528ce817696c9176fad4221e0a77a905a7360595`.
- Historical checkpoints, interpolated checkpoints, and training feature galleries: external paths and SHA-256 values are listed in `evidence/PROVENANCE.md` and the source provenance JSON files.

## Quick validation

```powershell
python -m compileall -q code
```

On the original server with the external weights available:

```bash
cd code/DSG-Net-copy
python smoke_test.py --checkpoint /data/cle/sunfuxiang/classifyML/pth/convnext_tiny_1k_224_ema.pth
```

`smoke_test.py` asserts DSG-Net output shape, parameter count, strict ImageNet-weight loading, and zero-init identity against ConvNeXt-T; the external ImageNet checkpoint is required for the loading and identity checks. Preparation checks also covered syntax, evidence/lineage hash mapping, leakage screening, and byte comparison of staged blobs; no model retraining was performed in this repository.

## Original replay helper and verification

The original replay helper [`evidence/aggregate/replay_round4.py`](evidence/aggregate/replay_round4.py) expects the archived source checkout's sibling layout (the source checkout alongside the root `实验数据/` directory and external `runs/`, weights, and galleries) and should be run from the original server archive when those external artifacts are available. Parent verification independently reproduced the six archived prediction SHA-256 values with the original replay helper and confirmed strict baseline identity with the ImageNet checkpoint and the baseline/train/evaluation/round-4 entrypoints (`models/Convnext.py`, `train_cle_fair.py`, `evaluate.py`, `run_dsg_round4_onepass_live.py`). Raw weights, data, and galleries remain external and are not published in this repository.
