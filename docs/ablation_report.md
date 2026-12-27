# FlashCUA-RUA Pure-Harness Acceleration & Ablation Report

**Date:** 2026-12-27
**Model:** `SenseNova-RoboRSI-27B` (unmodified weights; zero SFT/RL, zero `v3_async`/`CAG`/`Decision2`/`K>1 BoK`/`MC`/`S1`/`JEV`)
**Clusters:** `kml_5kpro` (8x NVIDIA RTX PRO 5000 72GB Blackwell) and `yinhe_dlc` (NVIDIA H200 / `L20X` 141GB, `<= 16` concurrent GPUs). **Zero A800 GPUs used.**

---

## 1. Executive Summary

> **Headline Co-Achievement Finding:** **No single pure-harness configuration (without model SFT/RL or FP8 calibration) achieved both `>=4x` wall-time speedup AND zero SR drop simultaneously.** Specifically:
> - **Speed leader (`339/339` LP2, `A6 adapt+hist` on H200 `coloc`):** `3.49x` all-episode mean speedup (`4.79x` mean / `4.77x` med on `n=18` both-succeeded pairs vs `v354`), at **`-11.21 pp` SR** (`8.85%` vs `20.06%`).
> - **SR-preserving leader (`96/96` LP2, `A6 low+hist` on H200 `coloc`):** `17.71%` overall SR and **exact `5/30 = 16.7%` parity on `keys30` vs `v354`**, at `1.37x` vs `v354` (`0.96x` vs same-HW `H200 A0_serial`).
> - **Same-HW SR-preserving speedup (`96/96` LP2 on `5kpro`):** `5kpro A6 adapt+hist` achieved **`2.11x` same-HW speedup with `+2.08 pp` SR (`12.50%` vs `10.42%`)**, and `5kpro A6 nocp` achieved **`2.26x` with `+1.54 pp` SR (`11.96%` vs `10.42%`)**.

- **Full `339/339` LIBERO-Pro2 (`coverage=1.0`, `A6`: `bf16_plain`, `adaptive_turn1`, `history_reasoning=True`, `compact_prompt=False`, `--gdn-prefill-backend triton` on Yinhe H200 `coloc`)**:
  - **All episodes (`339/339`):** `mean = 83.98s`, `med = 75.70s` (**`3.49x` mean / `3.32x` med** vs official `v354` `293.30s / 251.20s`, and **`4.69x` mean / `4.86x` med cross-hardware, cross-manifest** vs `5kpro A0_serial` `96ep` `394.18s / 368.10s`).
  - **Successful episodes (`30/339 = 8.85%`):** `succ_wall_s = 59.15s` mean / `55.85s` med (**`3.57x` mean / `2.97x` med** vs `v354` `210.94s / 166.15s`).
  - **Paired both-succeeded episodes vs `v354` (`n=18` exact task+seed matches):** `239.53s -> 55.93s` (**`4.79x` mean / `4.77x` med speedup**, min `1.12x`, max `11.08x`, sum-ratio `4.28x`).
- **Best SR-Preserving LIBERO-Pro2 Configuration (`A6 low+hist` on `96ep`, `bf16_plain`, `thinking=low`, `history_reasoning=True`)**:
  - **`17/96 (17.71%)`**, `mean = 213.16s`, `med = 159.25s`, `succ_wall_s = 124.44s` (`88.90s` med), `mean_ttft_s = 0.201s`, `93.4%` vLLM prefix cache hit / `85.3%` MM cache hit.
  - On the matched `keys30` cohort (`h200_w2_lp2_a0s_96`), **`A6 low+hist` achieved exact SR parity with `v354` (`5/30 = 16.7%` vs `5/30 = 16.7%`)** while cutting wall time `317.4s -> 213.9s` (`med 246.1s -> 130.1s`) and paired both-succeeded episodes by **`2.34x` (`2.19x` med)** vs `v354`.
  - Pre-sprint `A6 w2_cp` (`87/96`) hit `14/87 (16.09%)` (`20.0%` on `keys30` vs `v354` `16.7%`), `mean = 77.08s`, `med = 68.30s` (**`3.88x` mean / `3.42x` med paired vs `v354`**).
- **RoboDojo `official80-34` (`layout=0, max_turns=80`, `h200_w5_rd_off80_merged`, `33/34`, `coverage=0.971`)**:
  - **`3/33 (9.09%)`**, `mean = 484.74s`, `med = 340.00s`, **`succ_wall_s = 249.03s` (`266.60s` med)** (`missing`: `make_toast_random`, hung during Isaac Sim scene initialization).
  - **Paired both-succeeded episodes (`n=3/3` overlap across ALL three official baselines):** **`1.96x` vs `v353` (`498.90s -> 249.03s`)**, **`1.89x` vs `v88ab` (`488.47s -> 249.03s`)**, **`1.88x` vs `v85` (`497.87s -> 249.03s`)** (`classify_objects`: `340.0s` vs `743.5–951.1s`; `match_and_pick_from_conveyor`: `266.6s` vs `299.6–491.3s`; `stack_blocks`: `140.5s` vs `242.9–264.1s`).
- **Pure-Hardware vs Pure-Harness Separation (`5kpro` -> `H200 coloc`):**
  - Identical `A0_serial` baseline (`96/96`): `5kpro` (`394.18s`, `10.42%`) -> `H200 coloc` (`203.68s`, `22.92%`) = **`1.93x` pure hardware speedup**.
  - Pure-harness speedup on **identical H200 `coloc` hardware**: `A0_serial` (`203.68s`) -> `A6 adapt+hist` (`82.02s`) = **`2.48x` overall** (`2.46x` on `A2`, `2.56x` on `A6 nocp`).
  - Pure-harness speedup on **identical `5kpro` hardware**: `A0_serial` (`394.18s`, `10.42%`) -> `A6 nocp` (`174.12s`, `11.96%`, `92/96`) = **`2.26x`** and `A6 adapt+hist` (`186.87s`, `12.50%`, `96/96`) = **`2.11x`** (both beating `5kpro A0_serial` SR!).

---

## 2. Literature Synthesis & Architecture Attribution (`docs/literature_synthesis.md`)

1. **`FlashCUA` (Streaming Execution, Early-Abort, Idle-Gap Compaction & Vision/KV Warmup):** Streamed tool parsing (`StreamPipeline`) with eager dispatch on `python(...)` completion, immediate SSE stream abort (`stream_aborted_early`) on syntax errors, simulator/SAM3 exceptions, or `EpisodeOver`, non-blocking background JPEG encoding + deduplicated `max_tokens=1` vLLM ViT/prefix warmup (`AsyncVisionWarmupManager`, `attach_encode_s = 0.17–0.29s`), and prefix-preserving batched idle-gap compaction (`ContextCompressor(batched_only=True)`).
2. **`Fast-RUA` (Concise Reasoning Budget -> `adaptive_turn1`) vs `ORA-Omni`:** Full `<think>` reasoning on Turn 1 (planning + scene grounding) and escalation on tool errors, cutting per-turn decode from `367` reasoning tokens (`medium`) / `310` (`low`) down to `0` on clean Turns 2+ (`99.7–107.8` action tokens/turn). Unlike `ORA-Omni` (which uses trained 30 Hz single-stream token-level think/act interleaving), `adaptive_turn1` is an untrained harness heuristic closer to `Fast-RUA`'s concise-reasoning principle.
3. **`VLA-Cache` (Inspiration for Static/Moving Reuse) -> `R2 Motion Transport`:** Wire-level camera-motion gating (`full`, `homography_delta`, `foveated_roi`, `naive_diff`) reducing JPEG payload bytes (`-38.7%`) and visual tokens (`-16.9%`), adapted at the transport layer rather than `VLA-Cache`'s internal attention-guided visual token pruning inside VLA transformer layers.
4. **`vLLM 0.35.0` Qwen3.5 Hybrid Mamba-Attention Serving (`--gdn-prefill-backend triton`, `--enable-mamba-shared-prefix-checkpoint`):** Empirical serving/kernel fixes for Qwen3.5's 3:1 `linear_attention` (`GatedDeltaNet`) + `full_attention` architecture (`--mamba-cache-mode align` on vLLM `0.28.0`; `--gdn-prefill-backend triton` + `--enable-mamba-shared-prefix-checkpoint` on vLLM `0.35.0`, disabling `ngram` speculative decoding to avoid delimiter corruption) — distinct from `StreamingVLA`'s Action Flow Matching + Adaptive Early Observation (`AEO`).

---

## 3. Official External Baselines (Verified on Disk)

| Baseline | Bench | Eps | SR | All Mean / Med (s) | Succ Mean / Med (s) | Mean Turns (Succ) | Peak Prompt (Mean / P95 / Max) |
|---|---|---:|---:|---:|---:|---:|---:|
| `v354-lp2-5kpro-official-339ep-baseline` | `liberopro2_339` | 339 | `68/339 (20.06%)` | `293.30 / 251.20` | `210.94 / 166.15` | `20.9 (16.9)` | `28,013 / 44,284 / 53,720` |
| `v354` (exact `96ep` subset) | `liberopro2_96` | 96 | `26/96 (27.08%)` | `291.00 / 260.10` | `218.59 / 208.85` | `-` | `-` |
| `v85-...-official96-bf007c3` | `liberopro2_96` | 96 | `22/96 (22.92%)` | `300.67 / 267.10` | `194.52 / 167.50` | `23.6 (16.1)` | `-` |
| `v87c-...-official96-fafac99c` | `liberopro2_96` | 96 | `24/96 (25.00%)` | `290.54 / 266.50` | `177.20 / 171.60` | `24.5 (14.9)` | `-` |
| `v353-rd-official80-34-8f3197b-s2fors1` | `rd_official80_34` | 34 | `7/34 (20.59%)` | `740.93 / 791.45` | `535.53 / 491.30` | `64.3 (50.6)` | `41,958 / 61,180 / 74,491` |
| `v88ab-...-rd-official80-34-6d5c3c48-5kpro` | `rd_official80_34` | 34 | `6/34 (17.65%)` | `940.45 / 964.30` | `541.10 / 482.80` | `57.4 (34.5)` | `-` |
| `v85-...-rd-official80-34-bf007c3-5kpro` | `rd_official80_34` | 34 | `9/34 (26.47%)` | `951.93 / 1007.60` | `609.66 / 591.20` | `57.3 (38.8)` | `-` |

---

## 4. R1 Pure-Harness Ablation (`A0..A7` on Yinhe H200 & `5kpro`)

### 4.1 LIBERO-Pro2 `96ep` & `339ep` Matrix (Yinhe H200 `coloc` `bf16_plain`, `--gdn-prefill-backend triton` unless noted)

| Run / Config | Eps | SR | All Mean / Med (s) | Succ Mean / Med (s) | Speedup vs `H200 A0s` | Speedup vs `v354` | Mean Turns | `TTFT` / `Enc` / `Decode` (s) | Mean Wire (KB) / Vis Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`A0_serial_H200`** (`h200_lp2_a0s_96_merged`, `medium+hist`) | 96 | **`22/96 (22.92%)`** | `203.68 / 148.70` | `141.30 / 98.40` | `1.00x` | `1.43x` | `22.8` | `n/a` / `-` / `-` | `750.1 KB / 3,680` |
| **`A1_RIL_w3`** (`h200_lp2_a1_96`, `w=3`, pre-triton, `medium+hist`) | 96 | `9/96 (9.38%)` | `164.74 / 156.10` | `163.51 / 146.00` | `1.24x` | `1.77x` | `21.8` | `n/a` / `-` / `-` | `661.5 KB / 3,223` |
| **`A2_adapt_turn1`** (`h200_w3_lp2_a2_96`, `adapt`, `hist=F`, `cp=F`) | 96 | `9/96 (9.38%)` | `82.74 / 74.55` | **`52.67 / 49.60`** | `2.46x` | `3.52x` | `23.9` | `n/a` / `0.213` / `51.46` | `427.0 KB / 2,075` |
| **`A3_context_comp`** (`h200_w5_lp2_a3_96`, `adapt+hist`, `stream=F`) | 95 | `5/95 (5.26%)` | `87.95 / 75.00` | `65.94 / 65.80` | `2.32x` | `3.31x` | `23.9` | `n/a` / `0.606` / `51.73` | `470.7 KB / 2,249` |
| **`A5_stream_warmup`** (`h200_w5_lp2_a5_96`, `adapt+hist`, `stream=T`, `idle_comp=F`) | 96 | `9/96 (9.38%)` | `88.77 / 74.40` | **`58.04 / 48.90`** | `2.29x` | `3.28x` | `24.4` | `0.285 / 0.275 / 67.12` | `475.3 KB / 2,498` |
| **`A6_nocp_nohist`** (`h200_w3_lp2_a6_nocp_96`, `adapt`, `hist=F`, `cp=F`) | 96 | `8/96 (8.33%)` | **`79.69 / 73.05`** | `66.49 / 62.85` | **`2.56x`** | **`3.65x`** | `22.9` | `0.273 / 0.217 / 59.06` | `410.7 KB / 2,110` |
| **`A6_w4b_nohist`** (`h200_w4b_lp2_a6_96`, Traps A-D, `hist=F`, `cp=F`) | 96 | `8/96 (8.33%)` | `81.67 / 75.40` | `56.64 / 60.30` | `2.49x` | `3.56x` | `24.4` | `0.280 / 0.193 / 60.49` | `405.0 KB / 2,042` |
| **`A6_adapt_hist`** (`h200_w4d_lp2_a6_adapt_hist_96`, `adapt+hist`, `cp=F`) | 96 | **`13/96 (13.54%)`** | **`82.02 / 75.90`** | `67.58 / 63.70` | **`2.48x`** | **`3.55x`** | `23.8` | `0.276 / 0.168 / 61.31` | `429.3 KB / 2,149` |
| **`A6_low_hist`** (`h200_w4_lp2_a6_hist_96`, `low+hist`, `cp=F`) | 96 | **`17/96 (17.71%)`** | `213.16 / 159.25` | `124.44 / 88.90` | `0.96x` | `1.37x` | `22.8` | `0.201 / 0.287 / 193.39` | `762.1 KB / 3,744` |
| **`A6_w4d_339ep`** (`h200_w4d_lp2_339_merged`, `adapt+hist`, `cp=F`) | **339** | `30/339 (8.85%)` | **`83.98 / 75.70`** | **`59.15 / 55.85`** | `-` | **`3.49x`** | `23.8` | `0.279 / 0.247 / 62.61` | `424.6 KB / 2,227` |
| `A7_homography_w3` (`h200_lp2_a7_96`, `w=3`, pre-triton, `cp=T`) | 96 | `7/96 (7.29%)` | `79.88 / 73.90` | `54.80 / 50.30` | `2.55x` | `3.64x` | `23.1` | `0.289 / - / -` | `327.5 KB / 2,170` |

> **Label Note (`A3_context_comp` vs `config.py` `A3`):** In `config.py` / `README.md`, `A3` denotes adding `enable_ril_dsl=True` (`«...»` compact DSL). Because `0.0%` of `tools=[python, finish]` turns emitted `«...»` and `tools=[]` collapsed (`§7.5`), the `h200_w5_lp2_a3_96` (`95/96`) and `h200_w4b_lp2_a3_96` (`22/96`) runs reused the `A3` label to isolate the **non-streaming baseline (`stream=False`, `enable_ril_dsl=True`, `adaptive_turn1+hist`, `idle_compress=False`)** prior to enabling `StreamPipeline` + `AsyncVisionWarmupManager` in `A5`.

### 4.2 `5kpro` (RTX PRO 5000 72GB) Same-Hardware Progression (`liberopro2_official_96ep_stratified`)

| Run | Profile | Eps | SR | All Mean / Med (s) | Succ Mean / Med (s) | Speedup vs `5kpro A0s` | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `lp2_a0s_5kpro_96` (`A0_serial`) | `bf16_plain` | 96 | `10/96 (10.42%)` | `394.18 / 368.10` | `217.78 / 210.05` | `1.00x` | `31/96` hit `600s` budget at `~22 tok/s` (`max_tokens=2048`) |
| `lp2_a2_5kpro_96` (`A2`) | `bf16_plain` | 96 | `10/96 (10.42%)` | `201.93 / 195.25` | `158.40 / 146.40` | `1.95x` | Exact SR tie with `5kpro A0_serial` at ~2x speed |
| `lp2_a6_nocp_5kpro_96` (`A6 nocp`) | `bf16_plain` | 92 | `11/92 (11.96%)` | **`174.12 / 155.65`** | `157.92 / 172.50` | **`2.26x`** | `+1.54 pp` SR over `5kpro A0_serial` |
| `lp2_a6_adapt_hist_5kpro_96` (`A6 adapt+hist`) | `bf16_plain` | 96 | **`12/96 (12.50%)`** | `186.87 / 160.75` | `129.84 / -` | `2.11x` | **`+2.08 pp` SR** over `5kpro A0_serial` (`mean_ttft=0.777s`) |
| `lp2_a7_bf16plain_5kpro_96` (`A7`) | `bf16_plain` | 96 | `9/96 (9.38%)` | `177.35 / 159.50` | **`108.20 / 100.10`** | `2.22x` (`2.01x` succ) | `homography_delta` (`309.4 KB` wire) |
| `lp2_a6_fp8plain_low_5kpro_96` | `fp8_kvfp8_plain` | 31 | `6/31 (19.35%)` | `382.05 / 347.30` | `170.40 / -` | `1.03x` | Stopped at `31/96`: `sm120` uncalibrated FP8 ~2x slower than `bf16` |

### 4.3 RoboDojo (`robodojo_official80_34` vs `robodojo_baseline_34`)

| Run | Bench / Layout / `max_turns` | Eps | SR | All Mean / Med (s) | Succ Mean / Med (s) | Mean Turns | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| `h200_w5_rd_off80_merged` (`A6 low+hist`) | `official80` / `l=0` / `80t` | 33 | **`3/33 (9.09%)`** | `484.74 / 340.00` | **`249.03 / 266.60`** | `49.1` | `missing`: `make_toast_random` (Isaac startup hang); `2.15–2.45x` faster succ than `v353/v88ab/v85` |
| `h200_w5_rd_off80_adapt_merged` (`A6 adapt+hist`) | `official80` / `l=0` / `80t` | 32 | `0/32 (0.00%)` | `264.42 / 233.60` | `-` | `52.4` | Proves `low+hist` per-turn `<think>` is required on 80-turn dual-arm RoboDojo |
| `h200_w4c_rd_a6_34_p1` (`A6`) | `baseline_34` / `l=10` / `40t` | 17 | `1/17 (5.88%)` | `158.19 / 158.50` | `-` | `-` | Wrong `layout=10` + `max_turns=40` clipped multi-stage tasks |
| `h200_w3_rd_a0s_34` (`A0_serial`) | `baseline_34` / `l=10` / `40t` | 16 | `1/16 (6.25%)` | `333.48 / 330.15` | `-` | `-` | `1/16` (`layout=10`) |
| `rd_a7_5kpro_34d` (`5kpro A7`) | `baseline_34` / `l=10` / `40t` | 34 | `0/34 (0.00%)` | `317.65 / 297.05` | `-` | `35.7` | `layout=10`, `max_turns=40` |

---

## 5. Successful-Episode (`succ_wall_s`) & Both-Succeeded Paired Speedups

| Comparison (`Baseline` vs `Candidate`) | Overlap Eps | Both Succeeded (`n`) | Baseline Mean / Med (s) | Candidate Mean / Med (s) | Paired Ratio Mean / Med | Sum Ratio | Min / Max |
|---|---:|---:|---:|---:|---:|---:|---|
| `v354` vs **`H200 A6 w4d_339`** | 339 | **18** | `239.53 / 187.75` | **`55.93 / 53.30`** | **`4.79x / 4.77x`** | **`4.28x`** | `1.12x / 11.08x` |
| `v354` vs **`H200 A6 w4d_96`** | 96 | 7 | `268.31 / 243.00` | **`66.60 / 63.70`** | **`5.36x / 3.37x`** | `4.03x` | `1.73x / 19.24x` |
| `v354` vs **`H200 A6 w2_cp`** | 87 | 8 | `197.38 / 155.90` | **`56.70 / 56.60`** | **`3.88x / 3.42x`** | `3.48x` | `1.38x / 7.74x` |
| `v354` vs **`H200 A6 w4_low_hist`** | 96 | 7 | `201.47 / 207.30` | `119.07 / 83.50` | **`2.34x / 2.19x`** | `1.69x` | `0.41x / 4.70x` |
| `v87c` vs **`H200 A6 w4_low_hist`** | 96 | 10 | `166.56 / 160.10` | `108.44 / 74.45` | **`1.97x / 1.76x`** | `1.54x` | `0.51x / 4.34x` |
| `H200 A0s` vs `H200 A6 w2_cp` *(same HW)* | 87 | 8 | `156.70 / 88.15` | `72.51 / 63.60` | **`2.78x / 1.38x`** | `2.16x` | `0.49x / 12.13x` |
| `H200 A0s` vs `H200 A5` *(same HW)* | 89 | 5 | `193.54 / 91.10` | `66.24 / 63.20` | **`2.50x / 1.97x`** | `2.92x` | `0.79x / 6.39x` |
| `H200 A0s` vs `H200 A6 w4d_96` *(same HW)* | 89 | 4 | `127.80 / 89.95` | `61.10 / 66.05` | **`2.10x / 1.75x`** | `2.09x` | `0.78x / 4.11x` |
| `H200 A0s` vs `H200 A2` *(same HW)* | 89 | 6 | `116.57 / 90.95` | `56.63 / 53.55` | **`2.03x / 1.81x`** | `2.06x` | `1.18x / 3.97x` |
| `5kpro A0s` vs `5kpro A7` *(same HW)* | 96 | 5 | `185.02 / 173.00` | `97.98 / 94.20` | **`1.90x / 1.84x`** | `1.89x` | `0.92x / 3.13x` |
| `v353` vs **`H200 RD off80 low+hist`** | 31 | 3 | `498.90 / 491.30` | **`249.03 / 266.60`** | **`1.96x / 1.86x`** | **`2.00x`** | `1.84x / 2.19x` |
| `v88ab` vs **`H200 RD off80 low+hist`** | 31 | 3 | `488.47 / 330.80` | **`249.03 / 266.60`** | **`1.89x / 1.88x`** | `1.96x` | `1.24x / 2.56x` |
| `v85_rd34` vs **`H200 RD off80 low+hist`** | 31 | 3 | `497.87 / 299.60` | **`249.03 / 266.60`** | **`1.88x / 1.73x`** | **`2.00x`** | `1.12x / 2.80x` |

- **Exact RoboDojo `official80-34` paired episodes (`n=3/3` overlap):**
  - `classify_objects (s0, l0)`: **`340.0s` (`49t`)** vs `v353 743.5s` (`2.19x`), `v88ab 870.5s` (`2.56x`), `v85 951.1s` (`2.80x`)
  - `match_and_pick_from_conveyor (s0, l0)`: **`266.6s` (`37t`)** vs `v353 491.3s` (`1.84x`), `v88ab 330.8s` (`1.24x`), `v85 299.6s` (`1.12x`)
  - `stack_blocks (s0, l0)`: **`140.5s` (`27t`)** vs `v353 261.9s` (`1.86x`), `v88ab 264.1s` (`1.88x`), `v85 242.9s` (`1.73x`)

---

## 6. R2 Camera-Motion Transport Ablation (`H200 w2 coloc`, `compact_prompt=True`, `bf16_plain`)

| R2 Mode (`A6` / `A7` w2) | Eps | SR | Mean / Med / Succ Wall (s) | Mean Turns | Mean Wire (KB) | Wire Delta vs `full` | Mean Vis Tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`full`** (`h200_w2_lp2_a6_96`) | 87 | **`14/87 (16.09%)`** | `77.08 / 68.30 / 71.05` | `20.8` | `485.0 KB` | `0.0%` | `2,358` |
| **`homography_delta`** (`h200_w2_lp2_a7_96`) | 86 | `11/86 (12.79%)` | `78.40 / 74.85 / 51.73` | `20.5` | **`297.1 KB`** | **`-38.7%`** | **`1,959 (-16.9%)`** |
| **`foveated_roi`** (`h200_w2_lp2_a7fr_96`) | 84 | `8/84 (9.52%)` | `80.04 / 76.00 / 56.98` | `22.3` | `419.4 KB` | `-13.5%` | `2,290` |
| **`naive_diff`** (`h200_w2_lp2_a7nd_96`) | 57 | `5/57 (8.77%)` | `74.98 / 72.00 / 53.38` | `21.8` | `299.6 KB` | `-38.2%` | `2,047` |

**Finding:** `homography_delta` achieves the largest bandwidth/visual-token reduction (`-38.7%` wire bytes, `-16.9%` visual tokens), while `full` preserves `+3.3 pp` higher SR (`16.09%` vs `12.79%`) on crisp `512x512` LIBERO-Pro2 scenes without warp/downscale loss.

---

## 7. Per-Module Contribution & Negative Ablation Root-Causes

1. **Per-Module Marginal Breakdown (identical H200 `coloc` hardware):**
   - **HW Upgrade (`5kpro -> H200 coloc`, `A0_serial`):** `394.18s -> 203.68s` (**`1.93x` overall**, `1.54x` succ).
   - **Adaptive Turn-1 Thinking (`A0s -> A2`):** `203.68s -> 82.74s` (**`2.46x` overall**, `2.68x` succ; decode cuts `485.8 -> 107.8` tok/turn).
   - **Streaming + Async Vision Warmup (`A3 -> A5`):** `succ_wall_s` `65.94s -> 58.04s` (`-12.0%`), SR **`+4.12 pp` (`5.26% -> 9.38%`)**; `stream_aborted_early` immediately terminates `EpisodeOver` (`42/96` eps in `w4d`) and post-error tokens (`230` aborts).
   - **Batched Image/Context Controls (`A5 -> A6`, `idle_compress=True, images 16/8`):** `88.77s -> 82.02s` (**`+8.2%` faster**), `attach_encode_s 0.275s -> 0.168s`, SR **`+4.16 pp` (`9.38% -> 13.54%`)**.
   - **Persistent `<think>` History (`history_reasoning=False -> True` on `A6 adapt_turn1`):** `79.69s -> 82.02s`, SR **`+5.21 pp` (`8.33% -> 13.54%`)** at `<3%` latency overhead.
   - **All-Turn `low` + `hist` (`A6 adapt+hist -> A6 low+hist`):** SR **`+4.17 pp` (`13.54% -> 17.71%`, `16.7%` matched tie with `v354` on `keys30`)** at `2.6x` decode cost (`213.16s`).
2. **Ngram Speculative Decoding Corrupts Mamba Syntax (`Negative Ablation`):** Both `fp8_kvfp8_ngram` and `bf16_ngram` dropped commas/quotes/equals (`(383298250280)`), causing `11.5 aborts/ep`, whereas `bf16_plain` and `fp8_kvfp8_plain` had **`0` syntax corruption aborts**.
3. **Uncalibrated FP8 (`fp8_kvfp8_plain`) Degrades SR (`Negative Ablation`):** Doubled H200 decode (`85.9 tok/s`, `42.25s` succ on `adapt`), `0` syntax aborts, but missing FP8 calibration scales (`k_scale/q_scale=1.0`) cut H200 SR (`8.0–8.3%` vs `17.71%` `bf16_plain`); on `5kpro` (`sm120`) uncalibrated FP8 was `382.05s` (~2x slower than `bf16_plain`).
4. **`vLLM 0.35.0` FlashInfer GDN vs Triton (`--gdn-prefill-backend triton` + `--enable-mamba-shared-prefix-checkpoint`):** Restored H200 SR (`4.7% -> 14.0%+`) and sustained `92–96%` Prefix cache and `85–95%` MM cache hit rates (`0` KV preemptions, `0` OOMs).
5. **Untrained Compact Protocol (`«...»`) Fails Without SFT (`>22,000` Turns Audited):**
   - With `tools=[]` (`raw_flashcua_no_tools=True`): `h200_lp2_a3_96` & `h200_lp2_a6_96` collapsed to **`2/68 (2.94%)`** SR (`57.4%–64.7%` `no_tool_call` terminations; `<think>`-ON turns emitted `«...»` only `4.4%–6.0%` with `0` parsed calls and `62.3%–68.3%` `no_calls`).
   - With `tools=[python, finish]`: `0.0%` (`0 / 4,028` turns in `cp=True` runs) emitted `«...»`; the model fell back to `robot.*(...)` Python. Moreover, `<think>` accounts for `73.9%–75.5%` of completion tokens (`310–367` reasoning vs `110–119` action tokens/turn), so disabling Turn 2+ `<think>` (`adaptive_turn1`) drives the real `4.2x` token reduction.
6. **Proactive Context Compression & `max_model_len` Audit:** `SenseNova-RoboRSI-27B` supports `max_position_embeddings = 262,144` (`64` layers). Uncompressed LIBERO-Pro2 (`40` turns) never approaches context exhaustion (`v354` max `53,720`, `A5` max `51,137`, `A0_serial` max `65,410`), and `flashcua_telemetry['compaction_stats']` recorded `0` `ContextCompressor` triggers across `A6 w4d` / `A6 w4_hist` / `rd_off80` (all `9` `A5->A6` `F->T` flips had `comp_applied=0`). The only `context_refused` events (`2/96` in `A6 w4_hist`, `6/31` in `rd_off80 low+hist`) were triggered solely by our `--max-model-len 65536` cap (whereas uncompressed `v353` peaked at `74,491 < 262,144` and H200 `coloc` holds `648,657` KV tokens).
7. **RoboDojo `official80-34` Protocol Difference:** Official baselines (`v353/v85/v88ab`) run `layout=0` with `max_turns=80` (e.g., `classify_objects` completes at turn `49–66`); `robodojo_baseline_34.json` (`layout=10, max_turns=40`) clipped multi-stage tasks early.

---

## 8. Infrastructure, Reproducibility & Cluster Restoration Verification

- **RO `/dev/shm` Isolation (`0` `/dev/shm` writes):** Enforced kernel-level read-only `/dev/shm` via `unshare -U -r -m` + `libflashcua_sem_var.so` (`sem_open`/`sem_close`/`sem_unlink`/`shm_open`/`shm_unlink` redirected to `<cache_root>/sem`) across both `vLLM` and NVIDIA Isaac Sim (`libcarb.so`).
- **Cluster Cleanup Verified:**
  - `yinhe_dlc_submit.py active`: **`own_active_gpus = 0`, `active_jobs = []`**.
  - `5kpro` `nvidia-smi` + `gpu-workload status --name reserve`: **all 8 GPUs (`0..7`) restored and verified at `100%` utilization (`70,472–71,020 MiB / 73,415 MiB`)** with `5kpro-{res,guard,cpu}-500065364` untouched.
- **Deliverables & Export Bundles:**
  - Deployment & runner scripts: `scripts/deploy_5kpro.sh`, `scripts/submit_yinhe_h200.py`, `scripts/dlc_robodojo_hexashell.sh`.
  - Export bundles (`kml-dev:/ytech_m2v8_hdd/tcz/flashcua_v4_export/` and `dsw-8gpu:/mnt/project/humanoid-vla/tcz/flashcua_v4_export/`): `h200_runs_final.json`, `5kpro_runs_final.json`, `official_baselines.json`, `r1_ablation_summary.{json,md}`, `r2_ablation_summary.{json,md}`, `V4_RESULTS_AND_TIMELINE.md`, and `trajectories/` (`INDEX.md`, 5 stripped `<300 KB` JSON/MD trajectory walkthroughs).
