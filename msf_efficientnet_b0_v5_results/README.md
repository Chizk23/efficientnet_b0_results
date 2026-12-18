# MSF-EfficientNet-B0 V5 results

This directory contains the complete V5 experiment bundle. See the repository [README](../README.md) for the architecture summary, protocol, headline metrics, and interpretation notes.

Useful files:

- `Bao_cao_MSF.html` — visual report.
- `config.json`, `environment.json`, `run_status.json` — experiment configuration and run metadata.
- `data_audit/` — split manifests, counts, provenance, and content hashes.
- `checkpoints/*_best.pth` — best validation checkpoints for seeds 42, 123, and 2026.
- `histories/` — per-epoch training logs.
- `tables/metrics_mean_std.csv` — mean and sample standard deviation across seeds.
- `tables/per_seed_metrics.csv` — split metrics for each seed.
- `tables/per_class_mean_std.csv` — per-class scores, including `crazing` under blur.
- `tables/vs_b0.csv` — paired comparison with the bundled EfficientNet-B0 baseline.
- `tables/hardware_per_seed.csv` — parameter count, MACs, and measured latency.
- `ARTIFACTS_SHA256.json` — artifact integrity hashes.

The reported blur splits are transformed versions of the clean test images. V5 is a development experiment whose test results have been inspected during iterative model development; interpret them as such, not as a blind independent evaluation.
