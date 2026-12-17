

| model | seed | params | params_m | macs_g | profile_error | gpu_latency_ms | gpu_fps | cpu_latency_ms | cpu_fps | timing_protocol | gpu_name | cpu_threads | profiler |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MSF-EfficientNet-B0 | 42 | 4316622 | 4.316622 | 0.442350112 | N/A | 10.36036258499962 | 96.52171840470741 | 35.250670360001095 | 28.368254838486678 | FP32 batch=1 forward only; excludes image IO/preprocessing/host-to-device transfer | Tesla T4 | 2 | thop; GMACs, not doubled FLOPs |
| MSF-EfficientNet-B0 | 123 | 4316622 | 4.316622 | 0.442350112 | N/A | 10.209852504999617 | 97.94460786875368 | 33.04555447999519 | 30.261256490804858 | FP32 batch=1 forward only; excludes image IO/preprocessing/host-to-device transfer | Tesla T4 | 2 | thop; GMACs, not doubled FLOPs |
| MSF-EfficientNet-B0 | 2026 | 4316622 | 4.316622 | 0.442350112 | N/A | 10.124047065000923 | 98.77472848353544 | 31.07273155999792 | 32.18255846188203 | FP32 batch=1 forward only; excludes image IO/preprocessing/host-to-device transfer | Tesla T4 | 2 | thop; GMACs, not doubled FLOPs |
