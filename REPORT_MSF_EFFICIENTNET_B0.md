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
| MSF-EfficientNet-B0 | val | 3 | 42,123,2026 | 97.75828460038986 | 0.6086742688497501 | 97.76702647858214 | 0.6045551414012228 | 97.8137635204909 | 0.5772199722329778 | 97.75828460038986 | 0.6086742688497342 |
| MSF-EfficientNet-B0 | test_neu_clean | 3 | 42,123,2026 | 99.81481481481482 | 0.16037507477489238 | 99.81480195383938 | 0.16038621270633335 | 99.81785063752277 | 0.1577459751884197 | 99.81481481481482 | 0.16037507477489238 |
| MSF-EfficientNet-B0 | test_enriched | 3 | 42,123,2026 | 88.73015873015873 | 0.7273929674533162 | 88.53938921805486 | 0.7175469384958576 | 88.63084286264997 | 0.7578056585870316 | 88.73015873015872 | 0.7273929674533085 |
| MSF-EfficientNet-B0 | test_blur_7px | 3 | 42,123,2026 | 70.64814814814815 | 3.473148024724273 | 64.91620702864866 | 3.87621624264111 | 70.70713969724723 | 7.288155236824569 | 70.64814814814815 | 3.473148024724273 |
| MSF-EfficientNet-B0 | test_blur_11px | 3 | 42,123,2026 | 52.59259259259259 | 4.429953227372478 | 45.51574932997994 | 6.766913178087525 | 55.8541331420814 | 3.727912781692609 | 52.59259259259259 | 4.429953227372472 |
| MSF-EfficientNet-B0 | test_glare | 3 | 42,123,2026 | 97.5 | 2.1695137988629596 | 97.49017152479819 | 2.1859902813994774 | 97.62487954227464 | 1.9999751030452668 | 97.5 | 2.1695137988629556 |
| MSF-EfficientNet-B0 | test_blur | 3 | 42,123,2026 | 61.620370370370374 | 3.9512200543244234 | 55.83937936824751 | 4.989856852501361 | 66.38760052795114 | 7.89164380110491 | 61.620370370370374 | 3.9512200543244247 |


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
