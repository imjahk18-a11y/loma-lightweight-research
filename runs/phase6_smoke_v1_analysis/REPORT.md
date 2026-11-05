# Local LoMa measurements

Accuracy uses one prediction per unique k; five timing repeats do not increase accuracy n.

| Condition | Params | Weight MB | Compute mean / median / P95 ms | Disk E2E ms | FPS | Peak allocated MiB | Success <10m |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A_full_fp32 | 341,523,567 | 757.888 | 251.239 / 249.946 / 254.732 | 254.830 | 3.98 | 3447.1 | 5/5 (100.00%) |
| B_full_bf16 | 341,523,567 | 757.888 | 184.871 / 184.284 / 186.796 | 187.890 | 5.41 | 3381.3 | 5/5 (100.00%) |
| C_full_fp16 | 341,523,567 | 757.888 | 178.980 / 178.766 / 180.904 | 182.000 | 5.59 | 3381.3 | 4/5 (80.00%) |
| D_b128_fp32 | 31,784,303 | 127.498 | 135.625 / 135.303 / 137.336 | 138.534 | 7.37 | 1282.7 | 3/5 (60.00%) |
| E_b128_fp16 | 31,784,303 | 127.498 | 112.463 / 112.309 / 113.773 | 115.366 | 8.89 | 1216.9 | 3/5 (60.00%) |
