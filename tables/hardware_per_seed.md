

| model | seed | params | params_m | macs_g | profile_error | gpu_latency_ms | gpu_fps | cpu_latency_ms | cpu_fps | timing_protocol | gpu_name | cpu_threads | profiler |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MSF-EfficientNet-B0 | 42 | 4221378 | 4.221378 | 0.429125312 | N/A | 8.195444670000143 | 122.01900449167239 | 29.040052720001768 | 34.43519919339661 | FP32 batch=1 forward only; excludes image IO/preprocessing/host-to-device transfer | Tesla T4 | 2 | thop; GMACs, not doubled FLOPs |
| MSF-EfficientNet-B0 | 123 | 4221378 | 4.221378 | 0.429125312 | N/A | 8.870185134996973 | 112.73721853386562 | 32.59939334000592 | 30.67541747081538 | FP32 batch=1 forward only; excludes image IO/preprocessing/host-to-device transfer | Tesla T4 | 2 | thop; GMACs, not doubled FLOPs |
| MSF-EfficientNet-B0 | 2026 | 4221378 | 4.221378 | 0.429125312 | N/A | 8.277741325000534 | 120.80590111940174 | 29.163257079999312 | 34.28972275822436 | FP32 batch=1 forward only; excludes image IO/preprocessing/host-to-device transfer | Tesla T4 | 2 | thop; GMACs, not doubled FLOPs |
