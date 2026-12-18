

| model | seed | params | params_m | macs_g | profile_error | gpu_latency_ms | gpu_fps | cpu_latency_ms | cpu_fps | timing_protocol | gpu_name | cpu_threads | profiler |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MSF-EfficientNet-B0 | 42 | 4262562 | 4.262562 | 0.444019072 | N/A | 9.965196394996383 | 100.34925157141 | 34.19933597999261 | 29.24033380604298 | FP32 batch=1 forward only; excludes image IO/preprocessing/host-to-device transfer | Tesla T4 | 2 | thop; GMACs, not doubled FLOPs |
| MSF-EfficientNet-B0 | 123 | 4262562 | 4.262562 | 0.444019072 | N/A | 9.60818108500007 | 104.07797179855012 | 33.55861736001316 | 29.79860550487256 | FP32 batch=1 forward only; excludes image IO/preprocessing/host-to-device transfer | Tesla T4 | 2 | thop; GMACs, not doubled FLOPs |
| MSF-EfficientNet-B0 | 2026 | 4262562 | 4.262562 | 0.444019072 | N/A | 9.644796960001258 | 103.68284621720741 | 33.92616942001041 | 29.475770978440547 | FP32 batch=1 forward only; excludes image IO/preprocessing/host-to-device transfer | Tesla T4 | 2 | thop; GMACs, not doubled FLOPs |
