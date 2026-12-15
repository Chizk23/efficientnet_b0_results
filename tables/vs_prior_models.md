Macro-F1 %. Prior rows are copied from earlier reports (not recomputed, not paired). Deltas are unpaired differences of means; with 3 seeds treat them as indicative, not significant.

| split | EfficientNet-B0_mean | EfficientNet-B0_std | MSF-EfficientNet-B0 (no aug)_mean | MSF-EfficientNet-B0 (no aug)_std | Gated-MSF-EfficientNet-B0_mean | Gated-MSF-EfficientNet-B0_std | MSF-EfficientNet-B0 (+BlurAug)_mean | MSF-EfficientNet-B0 (+BlurAug)_std | delta_vs_MSF_pp | delta_vs_B0_pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val | 97.467 | 0.452 | 97.566 | 0.163 | 97.856 | 0.446 | 97.65925769423032 | 0.5054426587906021 | 0.09325769423031716 | 0.1922576942303209 |
| test_neu_clean | 99.075 | 0.422 | 98.61 | 0.28 | 99.627 | 0.646 | 98.78882046089586 | 0.4341406800553509 | 0.17882046089586368 | -0.28617953910413974 |
| test_enriched | 89.931 | 1.445 | 87.475 | 0.817 | 87.623 | 1.692 | 90.811759726942 | 1.3050473364923911 | 3.336759726942006 | 0.8807597269420029 |
| test_blur_7px | 63.943 | 5.208 | 70.169 | 1.899 | 68.366 | 8.589 | 97.4775274017636 | 0.745003395757271 | 27.308527401763598 | 33.5345274017636 |
| test_blur_11px | 42.738 | 11.49 | 57.583 | 2.666 | 42.116 | 6.956 | 91.23227995409724 | 1.3227788950129225 | 33.64927995409724 | 48.49427995409724 |
| test_glare | 97.121 | 1.147 | 94.755 | 5.238 | 95.343 | 1.186 | 95.1577255584296 | 4.036732292157138 | 0.40272555842960855 | -1.963274441570391 |
| test_blur | 54.103 | 7.506 | 64.004 | 2.276 | 56.229 | 7.722 | 94.39483030537885 | 0.4122136444296499 | 30.39083030537884 | 40.291830305378845 |
