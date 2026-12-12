# EfficientNet-B0: bao cao thuc nghiem

Mo hinh: EfficientNet-B0 chuan cua torchvision; chi doi classifier thanh 6 lop. Khong pretrained.
So seed da danh gia: 3; ke hoach: [42, 123, 2026]; epochs theo cau hinh: 80.

## Du lieu va giao thuc
Dung nguyen split du an. Train 6.600 mau tao tu 1.938 anh goc; val 342; clean test 360; enriched test 210.
Gray + CLAHE + bilateral/Sobel; mean/std chi tinh tu train. Augmentation chinh xac theo manifest, khong chia lai.
Test blur 7/11 px va glare 0.35 la bien doi cua clean test, khong phai nguon du lieu doc lap.

## Ket qua

Sample std ddof=1; N/A for one seed, not an invented zero uncertainty.

| model | split | num_seeds | seeds | accuracy_mean | accuracy_std | macro_f1_mean | macro_f1_std | macro_precision_mean | macro_precision_std | macro_recall_mean | macro_recall_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EfficientNet-B0 | val | 3 | 42,123,2026 | 97.46588693957113 | 0.44664480457659755 | 97.46691932066699 | 0.4518083207726218 | 97.51310960620519 | 0.422397108827935 | 97.46588693957113 | 0.44664480457659755 |
| EfficientNet-B0 | test_neu_clean | 3 | 42,123,2026 | 99.07407407407408 | 0.42431256434776105 | 99.07464471440206 | 0.4223205756742209 | 99.09512897350021 | 0.42216816247980277 | 99.07407407407408 | 0.42431256434776105 |
| EfficientNet-B0 | test_enriched | 3 | 42,123,2026 | 90.0 | 1.4285714285714306 | 89.93097485053 | 1.444850267418774 | 90.05714739656592 | 1.3684905755205885 | 90.0 | 1.4285714285714306 |
| EfficientNet-B0 | test_blur_7px | 3 | 42,123,2026 | 69.25925925925927 | 5.5160633365209195 | 63.9427321236524 | 5.207759160136854 | 65.89548277821973 | 2.1584638434454786 | 69.25925925925927 | 5.5160633365209195 |
| EfficientNet-B0 | test_blur_11px | 3 | 42,123,2026 | 48.7037037037037 | 9.498754520912714 | 42.7378728115136 | 11.493879742136853 | 53.92203796311378 | 7.439900628521179 | 48.7037037037037 | 9.498754520912714 |
| EfficientNet-B0 | test_glare | 3 | 42,123,2026 | 97.12962962962963 | 1.1226255234242632 | 97.1210205735487 | 1.1474734246106564 | 97.2382833449961 | 1.0664021099990535 | 97.12962962962963 | 1.1226255234242715 |
| EfficientNet-B0 | test_blur | 3 | 42,123,2026 | 58.98148148148149 | 7.490134114520111 | 54.1029436129196 | 7.506335133441841 | 61.32754157008838 | 2.107309183129191 | 58.98148148148149 | 7.490134114520103 |


## So sanh va gioi han
- Xem tables/comparison_with_project.csv. So lieu cu duoc danh dau published_project_reference_NOT_recomputed.
- Khong ket luan model nhanh hon dua tren latency RTX 3050 cu va GPU Kaggle khac nhau.
- Neu can so toc do, cung cap checkpoint cu va xem tables/same_device_latency.csv.
- Do lech chuan dung ddof=1; chi mot seed thi de trong/N/A, khong ghi thanh do on dinh 0.
- Chi chon checkpoint bang validation; test khong duoc dung de dieu chinh hyperparameter.
- Khong co lop khong-loi. Grad-CAM la minh hoa, chua phai danh gia localization.
- Khong tu tao ablation kien truc hoac CA profiles cho EfficientNet-B0: cac thi nghiem do khong ap dung.

## File de viet bao cao
- config.json, environment.json, normalization.json: cau hinh va moi truong.
- histories/: log tung epoch va thong tin checkpoint tot nhat.
- tables/: CSV, JSON, Markdown; predictions/: du doan tung anh va xac suat 6 lop.
- figures/: PNG va PDF; evaluation/: ket qua seed, ROC/PR, embedding.
- checkpoints/*_best.pth de inference; *_last.pth de resume epoch da luu.

Khong su dung file last/resume tu nguon khong tin cay: chung chua Python/NumPy RNG state.
