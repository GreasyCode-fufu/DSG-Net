# Code map and entry points

All source files under `code/DSG-Net-copy/` and `code/DSG-Net-original/` are byte-preserved from the source snapshot (except the excluded generated `.docx`; see root README). The two trees keep their original relative import layout so local modules resolve when running from inside the directory.

## Final round-4 scheme (active source: `code/DSG-Net-copy/`)

- **Inference entry point**: `run_dsg_round4_onepass_live.py`
  - Imports `evaluate.py`, `dsg_round2_*`, `dsg_round3_*`, `dsg_round4_*`, `run_dsg_round2_local.py`, `run_dsg_round3_reciprocal.py`, `run_dsg_round4_live.py`, and `models/*`.
  - Requires external checkpoint weights and train feature galleries (not included).
- **Network definition**: `models/optimize/convnext_cle_dsg.py` (`DSGConvNeXt`, `_OCACore`, `_DOSECore`, `DOSEBlock`, factory `convnext_tiny_cle_oca_strip`), with base layers in `models/Convnext.py`.
- **Weight interpolation**: `dsg_round4_weight_blend.py` (per-seed tensor `torch.lerp` over all floating parameters; source anchor/donor verification and tensor reconstruction archived in `evidence/aggregate/round4/interpolated_checkpoint_sources.json`).
- **One-pass memory/normal/calibration pieces**:
  - `dsg_round4_extended_gallery.py`, `dsg_round4_trust_limits.py`, `dsg_round2_memory_gate.py`, `dsg_round2_memory.py`
  - `dsg_round4_normal_evidence.py`, `dsg_round3_coarse.py`
  - `dsg_round2_calibration.py`, `dsg_round4_final_calibration.py`
  - `dsg_round2_fusion.py`, `dsg_round2_views.py`, `dsg_round4_onepass_memory.py`, `dsg_round4_paired_policy.py`
- **Training / base framework**: `train_cle_fair.py`, `cle_fair_common.py`, `evaluate.py`, `my_dataset.py`, `train_utils.py`, `utils.py`, `consensus_manifest.py`, `models/dsg_warm.py`, `models/dsg_round2.py`, `models/dsg_round4.py`, `train_dsg_trial.py`, `run_dsg_round3_trial.sh`.
- **Other `dsg_*` and `run_dsg_*` scripts**: retained byte-for-byte because they are part of the recorded experiment trail; they are not all required for final inference.

The repository root `README.md` links to the final selected configuration, per-seed parameters, and aggregate metrics.

## ConvNeXt-T baseline (same tree)

- **Model definition**: `models/Convnext.py`
  - `class ConvNeXt` (stem, four stages, LayerNorm, GAP + `Linear` classification head)
  - factory `convnext_tiny(num_classes)` with `depths=[3, 3, 9, 3]`, `dims=[96, 192, 384, 768]`
  - `models/Convnext.py` is byte-identical to `code/DSG-Net-original/models/Convnext.py` (SHA-256 `9a401bb0f4081d5a0ef4e1431dfd72c30c6882455218df86697223a218acff1a`).
- **Registry / build entry points**:
  - `cle_fair_common.py`: `MODEL_REGISTRY["convnext_tiny"] = ("models.Convnext", "convnext_tiny")`; `build_model("convnext_tiny", num_classes)`
  - `evaluate.py`: `MODEL_REGISTRY["convnext_tiny"] = ("models.Convnext", "convnext_tiny")`; `load_model(...)`
- **Training / evaluation CLI**:
  - `python train_cle_fair.py --model convnext_tiny --num_classes 3 --img_size 224 ...`
  - `python evaluate.py --model convnext_tiny --weights <model_best.pth> --data-path <test dir> ...`
- **Matched round-4 control**: `r4_plain` is trained through `train_dsg_trial.py` / `run_dsg_round3_trial.sh` (not the `train_cle_fair.py` CLI); its results are in `evidence/aggregate/round4/final/training/per_seed.csv` and `models.csv`. Historical ConvNeXt-T weights (`M1_bl_s*`) are external and are not the same checkpoints as the matched `r4_plain` controls.
- **Legacy internal tag warning**: some original DSG experiment scripts (e.g., `dsg_round2_pooling.py`, `dsg_round3_field.py`, `run_dsg_round2_local.py`, `run_dsg_round3_reciprocal.py`) pass `model="baseline"` as an internal recipe tag when producing metadata for the intermediate `convnext_tiny_cle_oca_strip` checkpoints. That tag does **not** mean ConvNeXt-T. Source bytes were preserved; staged evidence provenance was normalized to avoid ambiguity (see `evidence/LINEAGE.json`).

## Original intermediate DSG-Net (not baseline): `code/DSG-Net-original/`

- Byte snapshot of the earlier `DSG-Net` directory (before round-4 optimization edits to `models/optimize/convnext_cle_dsg.py`).
- `model.py` builds `convnext_tiny_cle_oca_strip` (ConvNeXt-T + OCA + DOSE-Strip). This is the intermediate DSG-Net architecture, **not** the ConvNeXt-T baseline.
- Copy provenance archived in `COPY_MANIFEST.json`: network source copied byte-for-byte from `/home/login/data/cle/auto/codex/Classification` at Git commit `d51211b2644671c169bb9aec8be53610da324106`; `models/Convnext.py` and the original `models/optimize/convnext_cle_dsg.py` match the manifest SHA-256 values.
- `experiment_data/` here contains the legacy cross-dataset tables from the original snapshot; it is separate from the CLE `evidence/aggregate/` records.

## Self-contained vs optional registry entries

The original `cle_fair_common.py` and `evaluate.py` registries list other models whose implementation files are outside this snapshot. In this repository only the staged local modules are present: `convnext_tiny` (ConvNeXt-T baseline) and the DSG family in `models/optimize/convnext_cle_dsg.py` (including `convnext_tiny_cle_oca_strip`). Other registry names may raise import errors if selected. External weights, datasets, and feature banks are not included.

## Replay script and original docs

- `evidence/aggregate/replay_round4.py` is the original replay helper from the root experiment archive (byte-identical to source); it still contains server-specific paths and expects the archived source checkout's sibling layout (source checkout alongside root `实验数据/` and external runs/weights/galleries). Run it from the original server archive when those external artifacts are available.
- Original tuning docs and manifests are retained under `code/DSG-Net-copy/docs/`, `code/DSG-Net-copy/README.md`, `code/DSG-Net-copy/创新说明.md`, `code/DSG-Net-copy/运行与测试说明.md`, and the original snapshot under `code/DSG-Net-original/`. The unrelated `docs/writing/` directories are excluded from the public release. Retained docs are source documents, not rewritten conclusions.
