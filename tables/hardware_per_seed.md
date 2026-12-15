

| model | seed | params | params_m | macs_g | profile_error | gpu_latency_ms | gpu_fps | cpu_latency_ms | cpu_fps | timing_protocol | gpu_name | cpu_threads | profiler |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MSF-EfficientNet-B0 (+BlurAug) | 42 | 4221378 | 4.221378 | 0.429125312 | N/A | 8.146675516666923 | 122.74945748779908 | 29.624354839997977 | 33.75600938488044 | FP32 batch=1 forward only; excludes image IO/preprocessing/host-to-device transfer | Tesla T4 | 2 | thop; GMACs, not doubled FLOPs |
| MSF-EfficientNet-B0 (+BlurAug) | 123 | 4221378 | 4.221378 | 0.429125312 | N/A | 8.258819680001276 | 121.08267751885892 | 30.420252880012413 | 32.87283652586099 | FP32 batch=1 forward only; excludes image IO/preprocessing/host-to-device transfer | Tesla T4 | 2 | thop; GMACs, not doubled FLOPs |
| MSF-EfficientNet-B0 (+BlurAug) | 2026 | 4221378 | 4.221378 | 0.429125312 | N/A | 8.23028451666687 | 121.50248244455388 | 30.533223479997105 | 32.75120953590501 | FP32 batch=1 forward only; excludes image IO/preprocessing/host-to-device transfer | Tesla T4 | 2 | thop; GMACs, not doubled FLOPs |
