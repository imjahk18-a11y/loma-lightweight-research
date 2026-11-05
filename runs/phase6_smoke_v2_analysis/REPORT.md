# Local LoMa measurements

Accuracy uses one prediction per unique k; five timing repeats do not increase accuracy n.

| Condition | Params | Weight MB | Compute mean / median / P95 ms | Disk E2E ms | FPS | Peak allocated MiB | Success <10m |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A_full_fp32 | 341,523,567 | 757.888 | 250.505 / 249.703 / 254.126 | 253.469 | 3.99 | 3447.1 | 5/5 (100.00%) |
| B_full_bf16 | 341,523,567 | 757.888 | 186.062 / 185.559 / 188.569 | 189.143 | 5.37 | 3381.3 | 5/5 (100.00%) |
| C_full_fp16 | 341,523,567 | 757.888 | 177.484 / 177.413 / 178.585 | 180.551 | 5.63 | 3381.3 | 4/5 (80.00%) |
| D_b128_fp32 | 31,784,303 | 127.498 | 136.404 / 136.013 / 138.224 | 139.377 | 7.33 | 1282.7 | 3/5 (60.00%) |
| E_b128_fp16 | 31,784,303 | 127.498 | 111.525 / 111.342 / 112.922 | 114.521 | 8.97 | 1216.9 | 3/5 (60.00%) |
