# MSF-EfficientNet-B0 — Steel Surface Defect Classification

Clean 3-seed experimental results for **MSF-EfficientNet-B0** (`MSFEfficientNetSteel`), trained from scratch on `roi224-v1.0.0` without online blur augmentation (`blur_aug.enabled = false`).

## 1. Architecture & Training Contract

- **Model**: `MSFEfficientNetSteel` (`msf_steel.py`)
  - Backbone: `torchvision.models.efficientnet_b0(weights=None)`
  - Multi-scale feature pyramid from feature stages `(3, 5, 8)` (channels `40, 112, 1280`)
  - `1x1 Conv + BN + SiLU` projection to `96` channels per stage, aligned to `7x7` via `AdaptiveAvgPool2d((7, 7))`, concatenated (`288` ch) and fused via `1x1 Conv + BN + SiLU` to `256` channels.
- **Input & Dataset**: `roi224-v1.0.0` (`fusion_3ch`: Gray + CLAHE + Bilateral/Sobel, `224x224`, 6 classes)
  - `train_raw`: 1,938 | `train_aug` (offline `BORDER_REFLECT_101`): 6,600
  - `val`: 342 | `test_neu_clean`: 360 | `test_enriched`: 210
- **Online Blur Augmentation**: Disabled (`blur_aug.enabled = false`, `prob = 0.0`)
- **Optimization**:
  - `epochs = 80`, `early_stopping_patience = 0`, `batch_size = 32`
  - `AdamW(lr=1e-3, weight_decay=5e-4)`
  - 5-epoch linear warmup + cosine annealing (`eta_min=1e-5`)
  - `CrossEntropyLoss(label_smoothing=0.05)`, `grad_clip_norm = 2.0`
- **Seeds**: `[42, 123, 2026]` (statistics reported as Mean ± Std with `ddof=1`)

## 2. Main Results (3 Seeds)

| Split | Samples | Accuracy (%) | Macro-F1 (%) |
| --- | ---: | --- | --- |
| `val` | 342 | 97.56 ± 0.17 | 97.57 ± 0.16 |
| `test_neu_clean` | 360 | 98.61 ± 0.28 | 98.61 ± 0.28 |
| `test_enriched` | 210 | 87.62 ± 0.82 | 87.47 ± 0.82 |
| `test_glare` | 360 | 94.81 ± 5.14 | 94.76 ± 5.24 |
| `test_blur_7px` | 360 | 75.46 ± 2.10 | 70.17 ± 1.90 |
| `test_blur_11px` | 360 | 63.06 ± 2.47 | 57.58 ± 2.67 |
| `test_blur` (combined) | 720 | 69.26 ± 2.28 | 64.00 ± 2.28 |

## 3. Hardware & Complexity (Kaggle Tesla T4, FP32, `batch_size=1`)

Measured with `thop` and `50` warmup + `200` timed runs per seed (`tables/hardware_per_seed.csv`):

| Seed | Params (M) | MACs (G) | GPU Latency (ms) | GPU FPS |
| --- | ---: | ---: | ---: | ---: |
| 42 | 4.221 | 0.429 | 8.20 | 122.02 |
| 123 | 4.221 | 0.429 | 8.87 | 112.74 |
| 2026 | 4.221 | 0.429 | 8.28 | 120.81 |
| **Mean ± Std** | **4.221** | **0.429** | **8.45 ± 0.37** | **118.52 ± 5.05** |

## 4. Repository Structure

- `config.json`, `run_status.json`, `environment.json`, `normalization.json` — full configuration, environment, and run status (`COMPLETE`, `task: "train"`)
- `msf_steel.py` — standalone training and evaluation script
- `checkpoints/` — `*_best.pth` and `*_last.pth` for seeds `42`, `123`, `2026`
- `histories/` — 80-epoch training logs (`.csv`, `.json`, `.md`) per seed
- `tables/` — `per_seed_metrics.csv`, `metrics_mean_std.csv`, `per_class_mean_std.csv`, `hardware_per_seed.csv`, and baseline comparisons
- `figures/`, `evaluation/`, `predictions/`, `data_audit/` — plots, per-seed evaluations, predictions, and dataset integrity audit
