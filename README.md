# MSF-EfficientNet-B0 (V3 Balanced) — Phân loại Khuyết tật Bề mặt Thép

Kho lưu trữ kết quả thực nghiệm chuẩn hóa (3 seeds độc lập, không dùng online blur/glare augmentation, đối chiếu trực tiếp 100% `RECIPE` với `EfficientNet-B0` gốc) cho phiên bản **MSF-EfficientNet-B0 V3 Balanced** (`MSFEfficientNetSteel`).

---

## 1. Giới thiệu bài toán & Dữ liệu

### Bài toán
Phân loại **6 lớp khuyết tật bề mặt thép**: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches` từ ảnh ROI kích thước `224 × 224`, đánh giá độ chính xác và khả năng chống chịu trước điều kiện nhiễu thực tế:
- **Clean (`test_neu_clean`)**: Ảnh chuẩn từ nguồn `NEU-DET` (360 ảnh).
- **Enriched (`test_enriched`)**: Ảnh đa nguồn từ `Severstal` và `XSDD` (210 ảnh).
- **Glare (`test_glare`)**: Biến đổi lóa sáng (`amplitude = 0.35`, 360 ảnh).
- **Blur (`test_blur_7px`, `test_blur_11px`, `test_blur`)**: Biến đổi nhòe chuyển động ngang ở mức `7px` và `11px` (360 ảnh/mức, gộp 720 ảnh).

### Bộ dữ liệu (`roi224-v1.0.0`) & Tiền xử lý (`fusion_3ch`)
- **Phân chia cố định** (không chia lại, kiểm toán `zero_origin_overlap = true` và `cross_split_exact_duplicates = 0` trong `data_audit/`):
  - `train_raw`: `1.938` ảnh gốc (`323` ảnh/lớp) → `train_aug`: `6.600` ảnh tăng cường offline bằng `BORDER_REFLECT_101` theo `train_aug.csv` (`1.100` ảnh/lớp).
  - `val`: `342` ảnh (`57` ảnh/lớp).
  - `test_neu_clean`: `360` ảnh (`60` ảnh/lớp) | `test_enriched`: `210` ảnh (`35` ảnh/lớp).
- **Biểu diễn đầu vào `fusion_3ch`**: Ghép 3 kênh `Gray + CLAHE + Bilateral/Sobel` (`224 × 224 × 3`), chuẩn hóa theo `mean/std` tính duy nhất trên `train_aug`.

---

## 2. Kiến trúc mô hình (`MSFEfficientNetSteel` — V3 Balanced)

Kế thừa backbone **EfficientNet-B0** học từ đầu (`weights=None`), phiên bản V3 nâng cấp khối hợp nhất đa tỷ lệ tại 3 tầng `(3, 5, 8)` kết hợp:
- **Top-down Semantic Gating (`b8 → b3, b5`)**: Dùng đặc trưng ngữ nghĩa sâu `b8` lọc nhiễu nền và đốm lóa trên tầng nông.
- **Tích chập không gian đa tầng `DWSepConv 3×3` + Pooling hỗn hợp `0.5*(MaxPool + AvgPool)` + Coordinate Attention (`_CoordAtt`)**: Bảo toàn vết nứt mảnh (`crazing`), hướng vết xước dài (`scratches`) và độ bền trước nhòe/lóa.
- **Dual-Head Auxiliary Supervision + Bounded Residual Gate**: Giữ nguyên vector đặc trưng `1280d` nguyên bản của `EfficientNet-B0` (không áp `LayerNorm` gây méo), tách `head_main(1280→6)` và `head_msf(256→6)`, kết hợp `logits = logits_main + sigmoid(gate) * logits_msf` với hàm mục tiêu chuẩn hóa `0.60·CE(fused) + 0.25·CE(main) + 0.15·CE(msf)`.
- **Warmup Model EMA (`max_decay = 0.995`)**: Làm mượt trọng số và buffer BatchNorm, ổn định chọn checkpoint trên tập `val`.

```mermaid
flowchart LR
    X["Input 3ch (224x224x3)\nGray + CLAHE + Sobel"] --> B["EfficientNet-B0 Backbone\n(weights=None)"]
    B --> F3["Stage 3 (40 ch, 28x28)"]
    B --> F5["Stage 5 (112 ch, 14x14)"]
    B --> F8["Stage 8 (1280 ch, 7x7)"]
    F8 --> P8["1x1 Conv-BN-SiLU -> 96 ch (b8)"]
    F3 --> P3["1x1 + DWSepConv 3x3 (96 ch)\n* gate3(b8) -> Max/AvgPool -> mid3 -> 7x7"]
    F5 --> P5["1x1 + DWSepConv 3x3 (96 ch)\n* gate5(b8) -> Max/AvgPool -> 7x7"]
    P3 --> CAT["Concat (288 ch, 7x7)"]
    P5 --> CAT
    P8 --> CAT
    CAT --> FUSE["fuse: DWSepConv(288->256) + CoordAtt(256)"]
    F8 --> GAPM["GAP -> feat_main (1280d)\nDropout(0.2) -> head_main(1280->6)"]
    FUSE --> GAPS["GAP -> feat_msf (256d)\nDropout(0.2) -> head_msf(256->6)"]
    GAPM --> OUT["logits_main + alpha * logits_msf\nalpha = sigmoid(fusion_gate)"]
    GAPS --> OUT
```

---

## 3. Cấu hình huấn luyện chuẩn (`comparison_status.json`: `full_comparison = true`)

- **Chế độ chạy**: `task = "train"`, `official_data = true`, `training_history_complete = true`, `mismatches = []`
- **Tắt blur/glare online**: `blur_aug.enabled = false`, `prob = 0.0`
- **Lịch học**: `80` epochs (`early_stopping_patience = 0`), `batch_size = 32`
- **Optimizer & Scheduler**: `AdamW(lr=1e-3, weight_decay=5e-4)`, 5 epochs linear warmup + Cosine Annealing (`eta_min=1e-5`), Warmup EMA (`max_decay=0.995`)
- **Regularization**: `CrossEntropyLoss(label_smoothing=0.05)`, `grad_clip_norm = 2.0`, `dropout = 0.2`, `stochastic_depth_prob = 0.2`
- **Seeds**: `[42, 123, 2026]` (báo cáo `Mean ± Std` với `ddof=1`)

---

## 4. Kết quả thực nghiệm (3 Seeds)

### Độ chính xác trên 7 tập đánh giá & Đối chiếu trực tiếp với `EfficientNet-B0` (`tables/metrics_mean_std.csv`, `tables/vs_b0.csv`)

| Tập đánh giá | Số mẫu | Accuracy (%) | Macro-F1 (%) | Macro-F1 B0 (%) | Chênh lệch vs B0 (pp) |
| --- | ---: | --- | --- | --- | ---: |
| `val` | 342 | 97.76 ± 0.61 | **97.77 ± 0.60** | 97.47 ± 0.45 | **+0.30 pp** |
| `test_neu_clean` | 360 | **99.81 ± 0.16** | **99.81 ± 0.16** | 99.07 ± 0.42 | **+0.74 pp** |
| `test_enriched` | 210 | 88.73 ± 0.73 | 88.54 ± 0.72 | 89.93 ± 1.44 | -1.39 pp |
| `test_glare` | 360 | **97.50 ± 2.17** | **97.49 ± 2.19** | 97.12 ± 1.15 | **+0.37 pp** |
| `test_blur_7px` | 360 | 70.65 ± 3.47 | **64.92 ± 3.88** | 63.94 ± 5.21 | **+0.97 pp** |
| `test_blur_11px` | 360 | 52.59 ± 4.43 | **45.52 ± 6.77** | 42.74 ± 11.49 | **+2.78 pp** |
| `test_blur` (gộp) | 720 | **61.62 ± 3.95** | **55.84 ± 4.99** | 54.10 ± 7.51 | **+1.74 pp** |

> Trên bộ thử nghiệm suy thoái lũy tiến (`tables/stress_vs_b0.csv`), **MSF-EfficientNet-B0 V3 vượt `EfficientNet-B0` gốc ở cả 11/11 mức nhiễu** — nổi bật tại `Blur 5px` (**+5.88 pp**: 85.07% vs 79.20%) và `Glare 0.50` (**+4.27 pp**: 89.73% vs 85.45%).

### Chẩn đoán sức khỏe 2 nhánh trên `test_neu_clean` (`tables/branch_health_diagnostics.csv`)

| Seed | `best_epoch` | Fused Acc (%) | `main1280_only` (%) | `msf256_only` (%) | `logit_std_main` | `logit_std_msf` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 65 | **100.00** | **100.00** | 99.72 | 1.788 | 1.795 |
| 123 | 27 | **99.72** | **99.72** | 99.72 | 1.728 | 1.781 |
| 2026 | 63 | **99.72** | **99.72** | 99.72 | 1.785 | 1.808 |

### Thông số phần cứng (Tesla T4, FP32, `batch_size=1`, `tables/hardware_per_seed.csv`)

| Seed | Params (M) | MACs (G) | GPU Latency (ms) | GPU FPS | CPU Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 4.317 | 0.442 | 10.36 | 96.52 | 35.25 |
| 123 | 4.317 | 0.442 | 10.21 | 97.94 | 33.05 |
| 2026 | 4.317 | 0.442 | 10.12 | 98.77 | 31.07 |
| **Mean ± Std** | **4.317** | **0.442** | **10.23 ± 0.12** | **97.75 ± 1.14** | **33.12 ± 2.09** |

---

## 5. Cấu trúc thư mục dự án

```text
efficientnet_b0_results/
├── README.md                        # Tài liệu tổng quan kiến trúc & kết quả V3
├── Bao_cao_MSF.html                 # Báo cáo HTML tổng hợp trực quan
├── REPORT_MSF_EFFICIENTNET_B0.md    # Báo cáo Markdown tự động sinh từ thực nghiệm
├── msf_steel.py                     # Mã nguồn train, đánh giá & xuất biểu đồ/bảng (V3)
├── predict_example.py               # Ví dụ suy luận từ checkpoint *_best.pth
├── project_reference_models.py      # Định nghĩa các mô hình tham chiếu để đối chiếu
├── config.json                      # Toàn bộ siêu tham số & cấu hình thực nghiệm
├── comparison_status.json           # Xác nhận full_comparison=true, mismatches=[]
├── run_status.json                  # Trạng thái hoàn thành (COMPLETE, 3 seeds)
├── environment.json                 # Thông tin Python, PyTorch, CUDA, GPU Tesla T4
├── normalization.json               # Mean/Std 3 kênh tính từ train_aug
├── DATA_PROVENANCE.json             # Nguồn gốc & mã SHA256 của roi224-v1.0.0.zip
├── ARTIFACTS_SHA256.json            # Kiểm tra toàn vẹn SHA256 của mọi file xuất ra
├── checkpoints/                     # Trọng số mô hình cho 3 seeds (42, 123, 2026)
│   ├── msf_efficientnet_b0_seed{42,123,2026}_best.pth
│   └── msf_efficientnet_b0_seed{42,123,2026}_last.pth
├── histories/                       # Log huấn luyện 80 epochs/seed (.csv, .json, .md)
├── tables/                          # Bảng tổng hợp (.csv, .json, .md), gồm branch_health_diagnostics
├── figures/                         # Biểu đồ (PNG & PDF) training, CM, ROC/PR, Grad-CAM, t-SNE
├── evaluation/                      # Kết quả chi tiết, embedding t-SNE, progressive stress từng seed
├── predictions/                     # Dự đoán từng ảnh & xác suất 6 lớp
├── data_audit/                      # Kiểm toán dữ liệu (PASS, zero overlap) & manifests
├── baseline_b0/                     # Kết quả EfficientNet-B0 gốc để đối chiếu trực tiếp
└── vendor/                          # Thư viện thop đóng gói kèm (MIT License)
```
