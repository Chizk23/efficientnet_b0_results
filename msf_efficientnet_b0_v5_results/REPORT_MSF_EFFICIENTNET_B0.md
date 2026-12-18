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
| MSF-EfficientNet-B0 | val | 3 | 42,123,2026 | 97.46588693957115 | 0.1688158681841059 | 97.47359503411745 | 0.16850760491190458 | 97.52334362086441 | 0.17099041486063338 | 97.46588693957115 | 0.1688158681840977 |
| MSF-EfficientNet-B0 | test_neu_clean | 3 | 42,123,2026 | 99.81481481481482 | 0.16037507477489238 | 99.81480195383938 | 0.16038621270633335 | 99.81785063752277 | 0.1577459751884197 | 99.81481481481482 | 0.16037507477489238 |
| MSF-EfficientNet-B0 | test_enriched | 3 | 42,123,2026 | 89.84126984126983 | 0.9912695235553023 | 89.7618852084197 | 1.0822384922129433 | 89.839740036975 | 1.0569502219939069 | 89.84126984126983 | 0.9912695235553046 |
| MSF-EfficientNet-B0 | test_blur_7px | 3 | 42,123,2026 | 77.5 | 2.649831115047073 | 73.20813013201699 | 4.973400975685931 | 74.74947359361117 | 11.363158666720246 | 77.50000000000001 | 2.649831115047081 |
| MSF-EfficientNet-B0 | test_blur_11px | 3 | 42,123,2026 | 58.148148148148145 | 3.0471264207230186 | 52.789885466359316 | 3.127146781022711 | 65.28739598599778 | 12.805073570942795 | 58.148148148148145 | 3.047126420723027 |
| MSF-EfficientNet-B0 | test_glare | 3 | 42,123,2026 | 98.8888888888889 | 0.5555555555555571 | 98.8908608518499 | 0.5525234977912159 | 98.91801075268818 | 0.5209236538635027 | 98.8888888888889 | 0.5555555555555571 |
| MSF-EfficientNet-B0 | test_blur | 3 | 42,123,2026 | 67.82407407407408 | 2.333719103912693 | 63.50474622838678 | 3.5212365725665866 | 69.68929789501597 | 12.109368026272513 | 67.82407407407408 | 2.333719103912693 |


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
