# Provenance, protocols, and limits

## Source snapshot and retrieval

- Source root: `/home/login/data/cle/auto/OptimizeNetwork/DSG-Net` on `ubuntu-server` (Dell-T2), accessed over `ssh -o BatchMode=yes -o ClearAllForwardings=yes ubuntu-server` with read-only inspection commands and tar streaming; no server writes.
- Root archive Git: branch `codex/dsg-documentation`, HEAD `123e9b46fdc394a9aa0faa0e97d46939df897948`.
- Optimization copy Git (`DSG-Net-copy`): branch `codex/dsg-tuning-round4`, HEAD `db65023`.
- Original `DSG-Net` copy provenance (`COPY_MANIFEST.json`): network source copied from `/home/login/data/cle/auto/codex/Classification` at commit `d51211b2644671c169bb9aec8be53610da324106`; `models/Convnext.py`, `models/optimize/__init__.py`, and `models/optimize/convnext_cle_dsg.py` recorded byte-identical with SHA-256 values. Staged original `models/Convnext.py` and `models/optimize/convnext_cle_dsg.py` match those source hashes (`9a401bb0...` and `1baecb3b...`).
- Read-only retrieval method: `ssh ... tar -czf - ...` via Python `subprocess` into local archives, then local extraction with tarfile data filter. Code and Claude originals were copied byte-for-byte; staged hashes are recorded in `LINEAGE.json`.

## Dataset and evaluation setting

- Dataset: `CLE_ac_v1`, root `/home/login/data/cle/auto/ZCode/Classification/datasets/cle_ac_v1` (external, not included).
- Split counts (rows/images), from `aggregate/round2/dataset_provenance.json`:

| Split | Total | Benign_lesions | Malignant_lesions | body_of_stomach_normal |
| --- | ---: | ---: | ---: | ---: |
| train | 2,077 | 830 | 371 | 876 |
| val | 427 | 195 | 79 | 153 |
| test | 576 | 208 | 176 | 192 |

- `cross_split_exact_byte_groups = 0`, `cross_split_filename_suffix_groups = 0` (as recorded in `dataset_provenance.json`).
- Historical archive comparison (`aggregate/round4/historical/manifest.json`): val/test files byte-identical between old and current dataset trees; train rows 2,077 with `byte_mismatch_count = 1` (the mismatched sample filename was removed from the staged manifest).
- **Selection caveat**: fixed test was used across rounds for scheme selection; round-4 bootstrap intervals are descriptive within this reused split, not independent generalization evidence. No independent patient-level test was included in this snapshot.

## Final round-4 scheme: selected configuration

Selected top configuration from `aggregate/round4/final/selection.json`:

- `family`: `final_calibration_grid`
- `recipe`: `affine_natural_gate1.01_penalty0.06`
- Complete new three-seed configurations in round 4: `1327`; partial: `13`.
- Primary selection criterion: mean test Macro-F1; tie-breakers: mean test Macro-AUROC, mean views.
- Mean test metrics (seeds 42/43/44, from `指标总表.csv` / `selection.json`): Macro-F1 `0.9722560905539376`, Accuracy `0.9722222222222222`, Macro-AUROC `0.9973290870465208`, kappa `0.958244225193302`, MCC `0.9582645550953238`, mean backbone forwards `1.0`.
- Per-seed test metrics:

| Seed | Macro-F1 | Accuracy | Macro-AUROC |
| ---: | ---: | ---: | ---: |
| 42 | 0.9722200899314938 | 0.9722222222222222 | 0.9983421357351384 |
| 43 | 0.9740926017498589 | 0.9739583333333334 | 0.9978479228381572 |
| 44 | 0.9704555799804601 | 0.9704861111111112 | 0.9957972025662668 |

### Weight interpolation and checkpoint provenance

From `aggregate/round4/interpolated_checkpoint_sources.json` and `aggregate/round4/selected/base/.../provenance.json`:

| Seed | Interpolation weight (donor share) | Historical DSG checkpoint SHA-256 | Donor (`r2_full_decay`) SHA-256 | Interpolated checkpoint SHA-256 |
| ---: | ---: | --- | --- | --- |
| 42 | 0.35 | `7dea79d4fb497f3b03aa9dd07d741b886d6d2e8975eabc0edc20b06207db113c` | `b52d67d3111d1523e05f41d8dc2532d588cd41c7140592be87dab60f04c8c16c` | `0ab5ab7208a15b98b29b64e4a3adefef211bf9af732cae7b3ae2d74588af3028` |
| 43 | 0.65 | `b6c21d43388284a1b4f13aa53ce2d1a89998615759bb8736dc6ee3f27486021f` | `d498c635a100c9a05b2c035e5654a36307330a3d7c4a8bb852bc81a8cfe87028` | `4ce4bba6b25996e639642df9bda534f35528e53fec346abda9ab4f0b49de40c5` |
| 44 | 0.65 | `d388711cb6fb7a202b2fb6f50dadf0e1713abfed200aada7d1dafad91da33322` | `6400a4ca34830ee4f96d162ef1f673a01c774128fa86485e6a2526bb67780df5` | `10b698507de728851c6e35de153280417404f96dac05445077037548e969ead8` |

- Both ends are `convnext_tiny_cle_oca_strip` (ConvNeXt-T + OCA + DOSE-Strip), same seed, same ImageNet initialization (SHA-256 `14f3164e3ea6ac32ab3f574f528ce817696c9176fad4221e0a77a905a7360595`). `tensor_exact_reconstruction = true`, total parameters 27,861,027 for all three.
- Historical checkpoints are external at `/data/cle/auto/codex/Classification/weights/cle_auto/DSG_oca_strip_s{42,43,44}/convnext_tiny_cle_oca_strip/model_best.pth`.
- Donor checkpoints are external under the original optimization copy: seed 42/43 at `.../DSG-Net-copy/runs/r2_full/training/r2_full_decay/seed{42,43}/r2_full_decay/model_best.pth`; seed 44 at `.../DSG-Net-copy/runs/round3/train_controls/training/r2_full_decay/seed44/r2_full_decay/model_best.pth`.
- Interpolated deployment checkpoints: `.../DSG-Net-copy/runs/round4/historical_blend_grid/r2_full_decay_all_0.{35,65}/seed{42,43,44}/model_best.pth`.

### Fitted inference parameters (seed 42 / 43 / 44)

Base lesion-gallery policy (all seeds): `bound=0.775`, `penalty=0.075`, `threshold=0.998`, `objective=balanced`, `neighbors=36`; features are stage-3 OCA spatial mean (`middle`), train-only gallery.

| Seed | Gallery trust alpha | Normal-recheck weight | Normal policy | Affine calibration vector |
| ---: | ---: | ---: | --- | --- |
| 42 | 0.6612969426155381 | 0.00022001622240162412 | features=middle, method=vote, size=24, margin=5.0 | `[0.0004662918265790065, 0.012438483861275934, 0.002521560386213614, -0.16]` |
| 43 | 0.37086464508834943 | 0.13416538143378462 | features=middle, method=vote, size=24, margin=5.0 | `[-0.0063956108041310295, -0.02083821792064771, 0.013551716939981915, -0.16]` |
| 44 | 0.6840093462716099 | 0.013426406939242169 | features=middle, method=vote, size=24, margin=5.0 | `[0.002042956195641965, 0.025434396866859468, 0.006185618032640586, -0.042373355901671544]` |

- Final affine calibration policy: `base=live_trust36_normal`, `shape=affine`, `objective=natural`, `threshold=1.01`, `regularization=0.06`.
- Gallery/train SHA-256 values per seed: seed 42 `efae9711b6f5e17d457f61a734fa71a265cbb62f48bc86fe94cdd949253547a9`, seed 43 `691326bedc1de300aa64d7eeb2d57e4239cdaff4af3b4c8748d514f6de9d3fda`, seed 44 `cd3c243ac817f604b538babad1df18f648b1bf39ceb0fcb94c9dbcb5f4188558`.
- Live replay: `run_dsg_round4_onepass_live.py` re-read val/test images (three seeds x 427/576 = 3,009 image evaluations) and reproduced cached classification/metrics; six prediction-file SHA-256 values are in `aggregate/round4/final/archive_replay.json` and `aggregate/迁移复现校验.json`.

## ConvNeXt-T baseline: actual definition, entry points, provenance

- **Definition**: `models/Convnext.py::convnext_tiny(num_classes)` instantiates `ConvNeXt(depths=[3,3,9,3], dims=[96,192,384,768], num_classes=num_classes)`; stem 4x4/4 conv + LayerNorm, four ConvNeXt stages with 7x7 depthwise conv, LayerNorm, pointwise MLP with GELU, LayerScale, DropPath; global average pool + LayerNorm + linear head. Source header credits facebookresearch/ConvNeXt.
- **Entry points**:
  - Training: `train_cle_fair.py --model convnext_tiny ...` via `cle_fair_common.MODEL_REGISTRY["convnext_tiny"] = ("models.Convnext", "convnext_tiny")`.
  - Evaluation: `evaluate.py --model convnext_tiny --weights <model_best.pth> ...`.
  - Round-4 matched control `r4_plain` uses the separate `train_dsg_trial.py` / `run_dsg_round3_trial.sh` path with the same training budget as `r4_dsg`.
- **Historical baseline weights** (external, not included): `/home/login/data/cle/auto/codex/Classification/weights/cle_auto/M1_bl_s{42,43,44}/convnext_tiny/model_best.pth`, SHA-256:
  - seed 42 `5dcb62a71c4cd4770fe9b484f97b336c838bce90d1acd1b342730b828e3451a6`
  - seed 43 `286a7e021cd20568df5104dc4c103e839491333467a45b55b981fac504a80ba4`
  - seed 44 `6439c368b79a61e48beb9c683a0a582b8f4f60fb982e9b2f3c8ad18df98c5b5a`
- Historical manifest reports byte-identical aliases `convnext_tiny_fixed_r1/r2/r3` for seeds 42/43/44. ImageNet init SHA-256 is `14f3164e3ea6ac32ab3f574f528ce817696c9176fad4221e0a77a905a7360595`. Training commits (ConvNeXt / DSG for seeds 42/43/44): `c040939a...`/`8535b1cf...`, `8c578ee1...`/`8535b1cf...`, `f0d2db37...`/`d9e22f0a...` (full strings in `historical/manifest.json`).
- Recorded historical training fields (both architectures): `num_classes=3`, `img_size=224`, `loss=unweighted_cross_entropy`, `batch_size=32`, `max_epochs=300`, `early_stop_patience=30`, `learning_rate=0.0001`, `weight_decay=0.05`, `num_workers=2`, `protocol_version=v2_independent_loader_rng`, `norm_source=imagenet`.
- **Protocol discrepancy note**: the round-4 experiment narrative states that historical metadata came from an old training directory, that a later `same_loader` revalidation introduced independent loader RNGs, and that older runs kept their original loader behavior. The archived manifest nonetheless records `protocol_version=v2_independent_loader_rng` for the historical pair. Report the archived field and the narrative separately; do not assume the historical pair and `same_loader` rows are the same protocol.

## Intermediate DSG-Net (not baseline)

- Architecture: `convnext_tiny_cle_oca_strip` = ConvNeXt-T + OCA (Orientation-Coherence Attention) + DOSE-Strip (direction-gated strip context); original snapshot `code/DSG-Net-original/`, optimized copy model source `code/DSG-Net-copy/models/optimize/convnext_cle_dsg.py`.
- The copy's `convnext_cle_dsg.py` differs from the original snapshot (`517d11e8...` vs `1baecb3b...`); `models/Convnext.py` is byte-identical in both.
- Legacy metadata labeled this intermediate checkpoint `baseline` in some files; staged evidence provenance/round-1 probe labels were normalized as documented in `evidence/README.md` and `LINEAGE.json`. It must not be reported as the ConvNeXt-T baseline.

## Headline comparisons and protocol divisions

| Comparison | Protocol | ConvNeXt-T test Macro-F1 | Original DSG-Net test Macro-F1 | Final round-4 test Macro-F1 |
| --- | --- | ---: | ---: | ---: |
| Historical pair (`historical/comparison.csv`, `raw`) | 300-epoch metadata, old archive, single original-image evaluation | 0.9558274397885306 | 0.9623417870313056 | — |
| Round-4 matched controls (`round4/final/training/models.csv`) | 64 epochs, early stop 12, current train split | 0.9573867882548789 (`r4_plain`) | 0.9563036694465501 (`r4_dsg`) | — |
| Same-loader seed-42 revalidation (`training/per_seed.csv`) | independent loader RNGs, seed 42 only | 0.9581604784771051 | 0.9650027479295772 | — |
| Final selected system (`selection.json`) | fixed test, three seeds, interpolated weights + gallery/normal/affine | — | — | 0.9722560905539376 |

- In the matched 64-epoch controls, `r4_joint` (round-4 OCA/DOSE variant) is `0.9568788257393912`, `r4_oca` `0.9555921121344833`; all are below `r4_plain` on test Macro-F1 in that protocol.
- Paired bootstrap (10,000 resamples, test image resampled with class stratification, shared across seeds) from `aggregate/round4/selected/`: final vs round 3 difference `+0.1696 pp` with descriptive 95% interval `[-0.5055, +0.8212] pp`; final vs historical ConvNeXt-T difference `+1.6429 pp` with interval `[+0.7327, +2.5635] pp`. These are descriptive within the reused selection split, not independent generalization evidence. The paired-bootstrap candidate paths recorded there refer to pre-affine live predictions (`audit/round4/selected/live`); the final affine calibration changes probabilities/ranking while leaving hard predicted classes unchanged.
- Round-3 multi-view result (mean test Macro-F1 `0.9705602527875016`, mean backbone forwards `1.4954`) is a distinct inference protocol from the final single-forward system (`1.0`). Gallery retrieval adds non-backbone compute that is not captured by the backbone-forward count.

## External resources not included

- `CLE_ac_v1` dataset images and directories at `/home/login/data/cle/auto/ZCode/Classification/datasets/cle_ac_v1`.
- ImageNet initialization checkpoint at `/home/login/data/cle/sunfuxiang/classifyML/pth/convnext_tiny_1k_224_ema.pth` (SHA-256 above).
- All trained weights (`model_best.pth`), interpolated checkpoints, train feature galleries/embeddings (`.npz`), and raw `runs/`/`audit/` files under the original `/home/login/data/cle/auto/...` and `/data/cle/auto/...` paths.
- Per-image prediction CSVs and any sample filenames/image paths; individual-level records; credentials/secrets; caches; nested `.git`.

## Limits and non-claims

- No independent patient/sample test split is included; fixed test was reused for multi-round selection.
- Results are archived aggregates; this preparation did not retrain models or recompute image-level metrics (data/weights are external).
- Original docs and the two original analysis files contain author claims, novelty statements, and citations that are preserved byte-for-byte and were not rewritten or independently validated here.
- `code/DSG-Net-copy/cle_fair_common.py` and `evaluate.py` reference optional architectures whose modules are not in this snapshot; only the staged local ConvNeXt-T and DSG-family code is self-contained.
- `replay_round4.py` and original docs retain server-specific absolute paths from the source archive; they are provenance artifacts and may need path adaptation for a new environment. The replay helper expects the archived source checkout's sibling layout (source checkout alongside root `实验数据/` and external runs/weights/galleries) and should be run from the original server archive when those external artifacts are available.
