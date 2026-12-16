# MSF-EfficientNet-B0: bao cao thuc nghiem

MSF-EfficientNet-B0 học từ đầu. Ba mức 28, 14 và 7 được chiếu về 96 kênh, gộp ở 7 × 7 và trộn thành 256 kênh.
So seed da danh gia: 3; ke hoach: [42, 123, 2026]; epochs theo cau hinh: 80.

## Du lieu va giao thuc
Dung nguyen split du an. Train 6.600 mau tao tu 1.938 anh goc; val 342; clean test 360; enriched test 210.
Gray + CLAHE + bilateral/Sobel; mean/std chi tinh tu train. Augmentation chinh xac theo manifest, khong chia lai.
Test blur 7/11 px va glare 0.35 la bien doi cua clean test, khong phai nguon du lieu doc lap.

## Ket qua

Sample std ddof=1; N/A for one seed, not an invented zero uncertainty.

| model | split | num_seeds | seeds | accuracy_mean | accuracy_std | macro_f1_mean | macro_f1_std | macro_precision_mean | macro_precision_std | macro_recall_mean | macro_recall_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MSF-EfficientNet-B0 | val | 3 | 42,123,2026 | 97.56335282651072 | 0.1688158681841059 | 97.56630934237899 | 0.16317388457754997 | 97.60080012844632 | 0.14573885905679543 | 97.56335282651071 | 0.1688158681841059 |
| MSF-EfficientNet-B0 | test_neu_clean | 3 | 42,123,2026 | 98.61111111111113 | 0.27777777777777857 | 98.61001152399042 | 0.2800698760523805 | 98.67518865469685 | 0.288233070663069 | 98.6111111111111 | 0.27777777777777857 |
| MSF-EfficientNet-B0 | test_enriched | 3 | 42,123,2026 | 87.6190476190476 | 0.8247860988423155 | 87.47488271594206 | 0.8172828925914443 | 87.64481062728834 | 0.786951198480688 | 87.6190476190476 | 0.8247860988423155 |
| MSF-EfficientNet-B0 | test_blur_7px | 3 | 42,123,2026 | 75.46296296296295 | 2.1032993873334322 | 70.16907099058297 | 1.8994724500182643 | 73.99433565060711 | 9.163889358816505 | 75.46296296296298 | 2.103299387333436 |
| MSF-EfficientNet-B0 | test_blur_11px | 3 | 42,123,2026 | 63.05555555555555 | 2.468942893698778 | 57.582826365991316 | 2.66598704466196 | 60.113729539373956 | 2.5839269995605334 | 63.05555555555555 | 2.4689428936987787 |
| MSF-EfficientNet-B0 | test_glare | 3 | 42,123,2026 | 94.81481481481482 | 5.139514476436268 | 94.75531930094172 | 5.237850872125831 | 95.63612891013838 | 3.9071806912023193 | 94.81481481481482 | 5.1395144764362595 |
| MSF-EfficientNet-B0 | test_blur | 3 | 42,123,2026 | 69.25925925925925 | 2.2835856398404744 | 64.00437578584929 | 2.275891912751146 | 69.68729392533594 | 9.671007381951705 | 69.25925925925925 | 2.2835856398404744 |


## So sanh va gioi han
- Xem tables/comparison_with_project.csv. So lieu cu duoc danh dau published_project_reference_NOT_recomputed.
- Khong ket luan model nhanh hon dua tren latency RTX 3050 cu va GPU Kaggle khac nhau.
- Neu can so toc do, cung cap checkpoint cu va xem tables/same_device_latency.csv.
- Do lech chuan dung ddof=1; chi mot seed thi de trong/N/A, khong ghi thanh do on dinh 0.
- Chi chon checkpoint bang validation; test khong duoc dung de dieu chinh hyperparameter.
- Khong co lop khong-loi. Grad-CAM la minh hoa, chua phai danh gia localization.
- Khong tu tao ablation kien truc hoac CA profiles cho MSF-EfficientNet-B0: cac thi nghiem do khong ap dung.

## File de viet bao cao
- config.json, environment.json, normalization.json: cau hinh va moi truong.
- histories/: log tung epoch va thong tin checkpoint tot nhat.
- tables/: CSV, JSON, Markdown; predictions/: du doan tung anh va xac suat 6 lop.
- figures/: PNG va PDF; evaluation/: ket qua seed, ROC/PR, embedding.
- checkpoints/*_best.pth de inference; *_last.pth de resume epoch da luu.

Khong su dung file last/resume tu nguon khong tin cay: chung chua Python/NumPy RNG state.
