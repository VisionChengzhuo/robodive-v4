| Run | Eps | SR (Delta pp) | Mean/Med/Succ Wall (s) | Speedup | Mean Turns | Prompt / Compl Tok | Mean TTFT (s) | Mean Wire (KB) | Mean Vis Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R2_full | 87 | 16.1% (14/87) (+0.0pp) | 77.1 / 68.3 / 71.0 | 1.00x | 20.8 | 303,602 / 2,174 | 0.278 | 485.0 | 2,358 |
| R2_homography_delta | 86 | 12.8% (11/86) (-3.3pp) | 78.4 / 74.8 / 51.7 | 0.98x | 20.5 | 310,922 / 2,308 | 0.277 | 297.1 | 1,959 |
| R2_foveated_roi | 84 | 9.5% (8/84) (-6.6pp) | 80.0 / 76.0 / 57.0 | 0.96x | 22.3 | 342,019 / 2,507 | 0.281 | 419.4 | 2,290 |
| R2_naive_diff | 57 | 8.8% (5/57) (-7.3pp) | 75.0 / 72.0 / 53.4 | 1.03x | 21.8 | 325,314 / 2,390 | 0.269 | 299.6 | 2,047 |

### R2 Camera Breakdown (Static vs Moving-Wrist)

| Run | R2 Mode | Static Wire (KB) | Moving Wire (KB) | Static Vis Tok | Moving Vis Tok | Early Aborts | DSL | Escalations |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| R2_full | full | 485.0 | 0.0 | 2,358 | 0 | 236 | 0 | 236 |
| R2_homography_delta | homography_delta | 297.1 | 0.0 | 1,959 | 0 | 221 | 0 | 237 |
| R2_foveated_roi | foveated_roi | 419.4 | 0.0 | 2,290 | 0 | 230 | 0 | 233 |
| R2_naive_diff | naive_diff | 299.6 | 0.0 | 2,047 | 0 | 140 | 0 | 140 |
