# MSF-EfficientNet-B0: bao cao thuc nghiem

MSF-EfficientNet-B0 (+BlurAug) học từ đầu, có augmentation nhòe Gaussian/defocus khi huấn luyện. Ba mức 28, 14 và 7 được chiếu về 96 kênh, gộp ở 7 × 7 và trộn thành 256 kênh.
So seed da danh gia: 3; ke hoach: [42, 123, 2026]; epochs theo cau hinh: 80.

## Du lieu va giao thuc
Dung nguyen split du an. Train 6.600 mau tao tu 1.938 anh goc; val 342; clean test 360; enriched test 210.
Gray + CLAHE + bilateral/Sobel; mean/std chi tinh tu train. Augmentation chinh xac theo manifest, khong chia lai.
Test blur 7/11 px va glare 0.35 la bien doi cua clean test, khong phai nguon du lieu doc lap.

## Ket qua

Sample std ddof=1; N/A for one seed, not an invented zero uncertainty.

| model | split | num_seeds | seeds | accuracy_mean | accuracy_std | macro_f1_mean | macro_f1_std | macro_precision_mean | macro_precision_std | macro_recall_mean | macro_recall_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MSF-EfficientNet-B0 (+BlurAug) | val | 3 | 42,123,2026 | 97.66081871345028 | 0.5064476045523013 | 97.65925769423033 | 0.5054426587906021 | 97.69922453585086 | 0.48131779532435576 | 97.66081871345028 | 0.5064476045523013 |
| MSF-EfficientNet-B0 (+BlurAug) | test_neu_clean | 3 | 42,123,2026 | 98.79629629629629 | 0.42431256434776726 | 98.78882046089586 | 0.4341406800553509 | 98.81578182974629 | 0.4084775222199732 | 98.7962962962963 | 0.4243125643477595 |
| MSF-EfficientNet-B0 (+BlurAug) | test_enriched | 3 | 42,123,2026 | 90.95238095238096 | 1.259881576697417 | 90.811759726942 | 1.3050473364923911 | 90.9862114172459 | 1.246825336131711 | 90.95238095238095 | 1.2598815766974223 |
| MSF-EfficientNet-B0 (+BlurAug) | test_blur_7px | 3 | 42,123,2026 | 97.5 | 0.7349309197401634 | 97.4775274017636 | 0.745003395757271 | 97.5917133352649 | 0.6960793979618086 | 97.5 | 0.7349309197401688 |
| MSF-EfficientNet-B0 (+BlurAug) | test_blur_11px | 3 | 42,123,2026 | 91.2962962962963 | 1.312726562847949 | 91.23227995409724 | 1.3227788950129225 | 92.8689848978663 | 0.8545088811754546 | 91.2962962962963 | 1.3127265628479412 |
| MSF-EfficientNet-B0 (+BlurAug) | test_glare | 3 | 42,123,2026 | 95.27777777777777 | 3.8490017945975077 | 95.1577255584296 | 4.036732292157138 | 95.8489983786152 | 3.0622694076982584 | 95.27777777777779 | 3.849001794597512 |
| MSF-EfficientNet-B0 (+BlurAug) | test_blur | 3 | 42,123,2026 | 94.39814814814815 | 0.42431256434776726 | 94.39483030537883 | 0.4122136444296499 | 94.9795353806016 | 0.21885266820088686 | 94.39814814814815 | 0.42431256434776726 |


## So sanh va gioi han
- Xem tables/comparison_with_project.csv. So lieu cu duoc danh dau published_project_reference_NOT_recomputed.
- Khong ket luan model nhanh hon dua tren latency RTX 3050 cu va GPU Kaggle khac nhau.
- Neu can so toc do, cung cap checkpoint cu va xem tables/same_device_latency.csv.
- Do lech chuan dung ddof=1; chi mot seed thi de trong/N/A, khong ghi thanh do on dinh 0.
- Chi chon checkpoint bang validation; test khong duoc dung de dieu chinh hyperparameter.
- Khong co lop khong-loi. Grad-CAM la minh hoa, chua phai danh gia localization.
- BlurAug: Gaussian/defocus tren anh xam truoc CLAHE/Sobel, xac suat 0.5 moi mau; val van sach (chon checkpoint tren val sach). Test blur 7/11 px la nhoe chuyen dong ngang, khong dung khi huan luyen.
- Chua co doi chung B0 + BlurAug: khong the tach hieu qua cua MSF khoi hieu qua cua augmentation neu thieu.
- Khong tu tao ablation kien truc hoac CA profiles cho MSF-EfficientNet-B0: cac thi nghiem do khong ap dung.

## File de viet bao cao
- config.json, environment.json, normalization.json: cau hinh va moi truong.
- histories/: log tung epoch va thong tin checkpoint tot nhat.
- tables/: CSV, JSON, Markdown; predictions/: du doan tung anh va xac suat 6 lop.
- figures/: PNG va PDF; evaluation/: ket qua seed, ROC/PR, embedding.
- checkpoints/*_best.pth de inference; *_last.pth de resume epoch da luu.

Khong su dung file last/resume tu nguon khong tin cay: chung chua Python/NumPy RNG state.
