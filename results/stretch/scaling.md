# GPU execution engine: throughput on deep books

Device: NVIDIA A100-SXM4-80GB, torch 2.15.0+cu132. float32 model input in GB/s (10^9 bytes/s); levels above 10 are synthetic (see `engine.py`). Error: largest relative deviation of the float32 log-likelihood from a float64 evaluation of the same circuit.

| Workload | Levels | Features | Batch | eager | CUDA graph | torch.compile | best GB/s | max rel. error | max abs. diff vs eager (graph / compile) | peak GPU mem (GB) | notes |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | :-- |
| DSPN windows | 10 | 41 | 1024 | 0.562 | 0.596 | 3.530 | 3.530 | 1.1e-06 | 0.0e+00 / 9.8e-04 | 4.35 | T = 100, K = 32, 30% missing |
| DSPN streaming | 10 | 41 | 4096 | 0.527 | 0.587 | 2.691 | 2.691 | 5.1e-06 | 0.0e+00 / 4.9e-04 | 0.18 | 16.41 M ticks/s |
| WEin spectra | 10 | 41 | 1024 | 0.438 | 0.449 | 1.132 | 1.132 | 1.4e-07 | 0.0e+00 / 4.9e-04 | 2.67 | 1435 coefficients, window 32, new stream data at hop 8: 0.283 GB/s |
| DSPN windows | 20 | 81 | 1024 | 0.635 | 0.656 | 4.004 | 4.004 | 1.1e-06 | 0.0e+00 / 2.0e-03 | 8.59 | T = 100, K = 32, 30% missing |
| DSPN streaming | 20 | 81 | 4096 | 0.596 | 0.632 | 3.247 | 3.247 | 9.5e-06 | 0.0e+00 / 1.2e-04 | 0.35 | 10.02 M ticks/s |
| WEin spectra | 20 | 81 | 1024 | 0.457 | 0.461 | 1.223 | 1.223 | 1.4e-07 | 0.0e+00 / 1.6e-02 | 5.26 | 2835 coefficients, window 32, new stream data at hop 8: 0.306 GB/s |
| DSPN windows | 50 | 201 | 621 | 0.663 | 0.679 | 4.558 | 4.558 | 7.3e-07 | 0.0e+00 / 3.9e-03 | 12.92 | T = 100, K = 32, 30% missing |
| DSPN streaming | 50 | 201 | 4096 | 0.653 | 0.671 | 4.197 | 4.197 | 1.7e-05 | 0.0e+00 / 9.8e-04 | 0.87 | 5.22 M ticks/s |
| WEin spectra | 50 | 201 | 1024 | 0.467 | 0.469 | 1.265 | 1.265 | 1.8e-07 | 0.0e+00 / 3.1e-02 | 13.06 | 7035 coefficients, window 32, new stream data at hop 8: 0.316 GB/s |
