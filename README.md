# MSF-EfficientNet-B0 — Phân loại Khuyết tật Bề mặt Thép

Kho lưu trữ kết quả thực nghiệm chuẩn hóa (3 seeds độc lập, không dùng online blur augmentation) cho mô hình **MSF-EfficientNet-B0** (`MSFEfficientNetSteel`) trên bài toán phân loại khuyết tật bề mặt thép.

---

## 1. Giới thiệu bài toán & Dữ liệu

### Bài toán
Phân loại **6 lớp khuyết tật bề mặt thép**: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches` từ ảnh ROI kích thước `224 × 224`, đồng thời kiểm tra khả năng chống chịu của mô hình trước các điều kiện nhiễu thực tế trong nhà máy:
- **Clean (`test_neu_clean`)**: Ảnh chuẩn từ nguồn `NEU-DET` (360 ảnh).
- **Enriched (`test_enriched`)**: Ảnh đa nguồn từ `Severstal` và `XSDD` (210 ảnh).
- **Glare (`test_glare`)**: Biến đổi lóa sáng (`amplitude = 0.35`, 360 ảnh).
- **Blur (`test_blur_7px`, `test_blur_11px`, `test_blur`)**: Biến đổi nhòe chuyển động ngang ở mức `7px` và `11px` (360 ảnh/mức, gộp 720 ảnh).

### Bộ dữ liệu (`roi224-v1.0.0`) & Tiền xử lý (`fusion_3ch`)
- **Phân chia cố định** (không chia lại, kiểm tra không trùng lặp `origin_id`/pixel qua `data_audit/`):
  - `train_raw`: `1.938` ảnh gốc (`323` ảnh/lớp) → `train_aug`: `6.600` ảnh tăng cường offline bằng `BORDER_REFLECT_101` theo `train_aug.csv` (`1.100` ảnh/lớp).
  - `val`: `342` ảnh (`57` ảnh/lớp).
  - `test_neu_clean`: `360` ảnh (`60` ảnh/lớp) | `test_enriched`: `210` ảnh (`35` ảnh/lớp).
- **Biểu diễn đầu vào `fusion_3ch`**: Ghép 3 kênh `Gray + CLAHE + Bilateral/Sobel` (`224 × 224 × 3`), chuẩn hóa theo `mean/std` tính duy nhất trên `train_aug`.

---

## 2. Kiến trúc mô hình (`MSFEfficientNetSteel`)

Mô hình sử dụng backbone **EfficientNet-B0** học từ đầu (`weights=None`), trích xuất đặc trưng đa tỷ lệ tại 3 tầng `(3, 5, 8)` để giữ lại cả chi tiết biên nhỏ (vết nứt, trầy xước) lẫn ngữ cảnh toàn cục:

```mermaid
flowchart LR
    X["Input 3ch (224x224x3)\nGray + CLAHE + Sobel"] --> B["EfficientNet-B0 Backbone\n(weights=None)"]
    B --> F3["Stage 3 (40 ch, 28x28)"]
    B --> F5["Stage 5 (112 ch, 14x14)"]
    B --> F8["Stage 8 (1280 ch, 7x7)"]
    F3 --> P3["1x1 Conv-BN-SiLU -> 96 ch\nAdaptiveAvgPool (7x7)"]
    F5 --> P5["1x1 Conv-BN-SiLU -> 96 ch\nAdaptiveAvgPool (7x7)"]
    F8 --> P8["1x1 Conv-BN-SiLU -> 96 ch\nAdaptiveAvgPool (7x7)"]
    P3 --> CAT["Concat (288 ch, 7x7)"]
    P5 --> CAT
    P8 --> CAT
    CAT --> HEAD["conv_head: 1x1 Conv-BN-SiLU\n288 -> 256 ch"]
    HEAD --> POOL["Global AvgPool + Dropout(0.2)\nLinear(256 -> 6)"]
```

---

## 3. Cấu hình huấn luyện chuẩn

- **Chế độ chạy**: `task = "train"`, `resume_dir = ""` (train độc lập cả 3 seeds)
- **Tắt blur online**: `blur_aug.enabled = false`, `prob = 0.0`
- **Lịch học**: `80` epochs (`early_stopping_patience = 0`), `batch_size = 32`
- **Optimizer & Scheduler**: `AdamW(lr=1e-3, weight_decay=5e-4)`, 5 epochs linear warmup + Cosine Annealing (`eta_min=1e-5`)
- **Regularization**: `CrossEntropyLoss(label_smoothing=0.05)`, `grad_clip_norm = 2.0`, `dropout = 0.2`, `stochastic_depth_prob = 0.2`
- **Seeds**: `[42, 123, 2026]` (báo cáo `Mean ± Std` với `ddof=1`)

---

## 4. Kết quả thực nghiệm (3 Seeds)

### Độ chính xác trên 7 tập đánh giá (`tables/metrics_mean_std.csv`)

| Tập đánh giá | Số mẫu | Accuracy (%) | Macro-F1 (%) | Precision (%) | Recall (%) |
| --- | ---: | --- | --- | --- | --- |
| `val` | 342 | 97.56 ± 0.17 | 97.57 ± 0.16 | 97.60 ± 0.15 | 97.56 ± 0.17 |
| `test_neu_clean` | 360 | 98.61 ± 0.28 | 98.61 ± 0.28 | 98.68 ± 0.29 | 98.61 ± 0.28 |
| `test_enriched` | 210 | 87.62 ± 0.82 | 87.47 ± 0.82 | 87.64 ± 0.79 | 87.62 ± 0.82 |
| `test_glare` | 360 | 94.81 ± 5.14 | 94.76 ± 5.24 | 95.64 ± 3.91 | 94.81 ± 5.14 |
| `test_blur_7px` | 360 | 75.46 ± 2.10 | 70.17 ± 1.90 | 73.99 ± 9.16 | 75.46 ± 2.10 |
| `test_blur_11px` | 360 | 63.06 ± 2.47 | 57.58 ± 2.67 | 60.11 ± 2.58 | 63.06 ± 2.47 |
| `test_blur` (gộp) | 720 | 69.26 ± 2.28 | 64.00 ± 2.28 | 69.69 ± 9.67 | 69.26 ± 2.28 |

> So với `EfficientNet-B0` gốc (58.98% Accuracy / 54.10% Macro-F1 trên `test_blur`), việc hợp nhất đa tầng giúp **tăng +10.28% Accuracy (+9.90% Macro-F1)** trên tập `test_blur` (riêng `test_blur_11px` tăng **+14.35%**).

### Thông số phần cứng (Kaggle Tesla T4, FP32, `batch_size=1`)

Đo bằng `thop` với `50` lần warmup + `200` lần đo mỗi seed (`tables/hardware_per_seed.csv`):

| Seed | Params (M) | MACs (G) | GPU Latency (ms) | GPU FPS | CPU Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 4.221 | 0.429 | 8.20 | 122.02 | 29.04 |
| 123 | 4.221 | 0.429 | 8.87 | 112.74 | 32.60 |
| 2026 | 4.221 | 0.429 | 8.28 | 120.81 | 29.16 |
| **Mean ± Std** | **4.221** | **0.429** | **8.45 ± 0.37** | **118.52 ± 5.05** | **30.27 ± 2.02** |

---

## 5. Cấu trúc thư mục dự án

```text
efficientnet_b0_results/
├── README.md                        # Tài liệu tổng quan dự án & kết quả
├── Bao_cao_MSF.html                 # Báo cáo HTML tổng hợp trực quan
├── REPORT_MSF_EFFICIENTNET_B0.md    # Báo cáo Markdown tự động sinh từ thực nghiệm
├── msf_steel.py                     # Mã nguồn train, đánh giá & xuất biểu đồ/bảng
├── predict_example.py               # Ví dụ suy luận từ checkpoint *_best.pth
├── project_reference_models.py      # Định nghĩa các mô hình tham chiếu để đối chiếu
├── config.json                      # Toàn bộ siêu tham số & cấu hình thực nghiệm
├── run_status.json                  # Trạng thái hoàn thành (COMPLETE, task: train)
├── environment.json                 # Thông tin Python, PyTorch, CUDA, GPU Tesla T4
├── normalization.json               # Mean/Std 3 kênh tính từ train_aug
├── DATA_PROVENANCE.json             # Nguồn gốc & mã SHA256 của roi224-v1.0.0.zip
├── ARTIFACTS_SHA256.json            # Kiểm tra toàn vẹn SHA256 của mọi file xuất ra
├── checkpoints/                     # Trọng số mô hình cho 3 seeds (42, 123, 2026)
│   ├── msf_efficientnet_b0_seed{42,123,2026}_best.pth
│   └── msf_efficientnet_b0_seed{42,123,2026}_last.pth
├── histories/                       # Log huấn luyện 80 epochs/seed (.csv, .json, .md)
├── tables/                          # Bảng tổng hợp (.csv, .json, .md)
│   ├── per_seed_metrics.csv         # Độ chính xác từng seed trên 7 tập
│   ├── metrics_mean_std.csv         # Mean ± Std tổng hợp
│   ├── per_class_mean_std.csv       # Chi tiết theo từng lớp khuyết tật
│   ├── hardware_per_seed.csv        # Params, MACs, T4 latency & FPS
│   └── vs_b0.csv / comparison_with_project.csv
├── figures/                         # Biểu đồ (PNG & PDF) training, CM, ROC/PR, Grad-CAM
├── evaluation/                      # Kết quả chi tiết, embedding t-SNE, ROC/PR từng seed
├── predictions/                     # Dự đoán từng ảnh & xác suất 6 lớp
├── data_audit/                      # Kiểm toán dữ liệu (PASS, zero overlap) & manifests
├── baseline_b0/                     # Kết quả EfficientNet-B0 gốc để đối chiếu trực tiếp
└── vendor/                          # Thư viện thop đóng gói kèm (MIT License)
```
