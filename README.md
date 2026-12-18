# MSF-EfficientNet-B0 V5 — thí nghiệm phân loại khuyết tật thép

Nhánh này bổ sung kết quả **V5** vào repository EfficientNet-B0. Toàn bộ đầu ra V5 nằm trong [`msf_efficientnet_b0_v5_results/`](msf_efficientnet_b0_v5_results/), gồm checkpoint, lịch sử train, dự đoán, audit dữ liệu, bảng metric và báo cáo HTML.

## Tóm tắt V5

V5 là biến thể MSF của EfficientNet-B0. Các đặc trưng từ stages 3/5/8 được chiếu và căn chỉnh để fusion tại `14×14`; nhánh có Coordinate Attention, khối depthwise multi-scale và hạ mẫu về `7×7` trước pooling/classifier. Mô hình được khởi tạo từ đầu (`weights=None`).

Kết quả dưới đây là macro-F1 phần trăm, mean ± sample standard deviation (`ddof=1`) trên ba seed `[42, 123, 2026]`:

| Split | Macro-F1 |
| --- | ---: |
| Clean | **99.81 ± 0.16** |
| Glare | **98.89 ± 0.55** |
| Enriched | 89.76 ± 1.08 |
| Blur gộp (7px + 11px) | **63.50 ± 3.52** |
| Blur 7px | 73.21 ± 4.97 |
| Blur 11px | 52.79 ± 3.13 |

Trong cùng gói kết quả, EfficientNet-B0 baseline có macro-F1 lần lượt `99.07 ± 0.42` Clean, `97.12 ± 1.15` Glare, `89.93 ± 1.44` Enriched và `54.10 ± 7.51` Blur gộp. V5 tăng Clean, Glare và Blur gộp; Enriched thấp hơn baseline khoảng `0.17` điểm phần trăm.

### Lưu ý về crazing dưới blur

Macro-F1 của lớp `crazing` trên Blur gộp là **8.70 ± 15.06%**; trên Blur 7px là `14.72 ± 25.49%`, và trên Blur 11px là `1.09 ± 1.89%`. Mức trung bình Blur gộp tăng không có nghĩa mọi lớp đều được cải thiện; `crazing` vẫn rất yếu và dao động mạnh giữa các seed.

## Protocol và tính tái lập

- Dataset: `roi224-v1.0.0`, giữ manifest/split chính thức; input `fusion_3ch`.
- `blur_aug` tắt (`enabled=false`, `prob=0`); không online augmentation.
- Một `CrossEntropyLoss(label_smoothing=0.05)`; không EMA và không auxiliary loss.
- 80 epochs, batch size 32, AdamW (`lr=1e-3`, `weight_decay=5e-4`), warmup 5 epochs + cosine (`eta_min=1e-5`), gradient clip 2.0.
- Ba seed: `42`, `123`, `2026`; cả ba có đủ 80 epoch và được đánh giá sau khi train hoàn tất.
- Trạng thái lưu trong `run_status.json`; `comparison_status.json` ghi nhận đủ seed và không mismatch cấu hình so với baseline.

**Đây là thí nghiệm phát triển tiếp nối.** Kết quả trên các split test đã được xem trong quá trình phát triển những phiên bản trước, vì vậy không diễn giải chúng như đánh giá mù/độc lập.

## Tài nguyên tính toán

| Chỉ số | V5 |
| --- | ---: |
| Parameters | 4.263M |
| MACs | 0.444G |
| Tesla T4 latency | khoảng 9.61–9.97 ms (FP32, batch 1, forward only) |

Latency được đo trên T4 với 50 warmup và 200 lần đo mỗi seed. So sánh tốc độ chỉ có ý nghĩa khi thiết bị và quy trình đo tương đồng.

## Các tệp nên xem

- [`Bao_cao_MSF.html`](msf_efficientnet_b0_v5_results/Bao_cao_MSF.html): báo cáo trực quan.
- [`tables/metrics_mean_std.csv`](msf_efficientnet_b0_v5_results/tables/metrics_mean_std.csv): mean/std cho các split.
- [`tables/per_seed_metrics.csv`](msf_efficientnet_b0_v5_results/tables/per_seed_metrics.csv): kết quả từng seed.
- [`tables/per_class_mean_std.csv`](msf_efficientnet_b0_v5_results/tables/per_class_mean_std.csv): kết quả theo lớp, gồm crazing.
- [`tables/vs_b0.csv`](msf_efficientnet_b0_v5_results/tables/vs_b0.csv): đối chiếu V5 với EfficientNet-B0.
- [`tables/hardware_per_seed.csv`](msf_efficientnet_b0_v5_results/tables/hardware_per_seed.csv): Params, MACs, latency từng seed.
- `checkpoints/*_best.pth`: checkpoint tốt nhất theo validation.
- `histories/`: log đủ 80 epoch cho từng seed.

Các con số đầy đủ và metadata nằm trong thư mục V5; README tóm tắt không thay thế bảng CSV/JSON nguồn.
