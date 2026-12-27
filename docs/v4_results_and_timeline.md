# FlashCUA-RUA v4 Verified Results & Wave 1-5 Timeline (Finalized 14:43Z)

> **Status:** **Superseded / Finalized by [`docs/ablation_report.md`](./ablation_report.md).** All Wave 1–5 runs have completed or cleanly checkpointed as of `2026-12-27T14:43Z`, Yinhe H200 has `0` active jobs, and all `5kpro` GPUs `0..7` are restored to `100%` `gpu-workload`.

- **Snapshot Time**: 2026-12-27T14:43Z (metrics extracted directly from `/mnt/project/humanoid-vla/tcz/flashcua_runs/`, `/ytech_m2v8_hdd/tcz/flashcua_runs/`, and `/ytech_m2v8_hdd/tcz/agentic-rtc/runs/`)
- **Hardware Policy**: RTX 5000 Pro (`5kpro`, 8 GPUs) and Yinhe H200 (`NVIDIA L20X`, <= 16 concurrent GPUs via `yinhe_dlc_submit.py`). **Zero A800 GPUs used.**
- **Pure Harness Policy**: Unmodified `SenseNova-RoboRSI-27B` weights, zero model training, zero `v3_async`/`CAG`/`Decision2`/`K=5 BoK`/`MC`/`S1`/`JEV`.

## 1. Official External Baselines (Verified on Disk)

| Baseline | Bench | Eps | SR | Mean Wall (s) | Med Wall (s) | Path |
|---|---|---:|---:|---:|---:|---|
| `v354-lp2-5kpro-official-339ep-baseline` | liberopro2_339 | 339 | 68/339 (20.06%) | 293.3 | 251.2 | `/ytech_m2v8_hdd/tcz/agentic-rtc/runs/v354-lp2-5kpro-official-339ep-baseline` |
| `v354-lp2-5kpro-official-339ep-baseline (on96_subset)` | liberopro2_96 | 96 | 26/96 (27.08%) | 291.0 | 260.1 | `/ytech_m2v8_hdd/tcz/agentic-rtc/runs/v354-lp2-5kpro-official-339ep-baseline` |
| `v85-base-ablation-deepanchor-w4-locals1-lp2-a800-500085039-official96-bf007c3` | liberopro2_96 | 96 | 22/96 (22.92%) | 300.67 | 267.1 | `/ytech_m2v8_hdd/tcz/agentic-rtc/runs/v85-base-ablation-deepanchor-w4-locals1-lp2-a800-500085039-official96-bf007c3` |
| `v87c-champion27-d2join25-sarm-bg512-w4-locals1-lp2-a800-500085039-official96-fafac99c` | liberopro2_96 | 96 | 24/96 (25.0%) | 290.54 | 266.5 | `/ytech_m2v8_hdd/tcz/agentic-rtc/runs/v87c-champion27-d2join25-sarm-bg512-w4-locals1-lp2-a800-500085039-official96-fafac99c` |
| `v353-rd-official80-34-8f3197b-s2fors1` | robodojo_official80_34 | 34 | 7/34 (20.59%) | 740.93 | 791.45 | `/ytech_m2v8_hdd/tcz/agentic-rtc/runs/v353-rd-official80-34-8f3197b-s2fors1` |
| `v88ab-unchoke-d2-vrv-purebase-bg512-locals1-k5-rd-official80-34-6d5c3c48-5kpro` | robodojo_official80_34 | 34 | 6/34 (17.65%) | 940.45 | 964.3 | `/ytech_m2v8_hdd/tcz/agentic-rtc/runs/v88ab-unchoke-d2-vrv-purebase-bg512-locals1-k5-rd-official80-34-6d5c3c48-5kpro` |
| `v85-base-ablation-deepanchor-locals1-k5-rd-official80-34-bf007c3-5kpro` | robodojo_official80_34 | 34 | 9/34 (26.47%) | 951.93 | 1007.6 | `/ytech_m2v8_hdd/tcz/agentic-rtc/runs/v85-base-ablation-deepanchor-locals1-k5-rd-official80-34-bf007c3-5kpro` |

## 2. Completed Verified Runs (`summary.json` written)

| Run | Cluster | Configuration | Profile | Eps | SR | Mean (s) | Med (s) | Tok/s | Prefix / MM Hit | Summary |
|---|---|---|---|---:|---:|---:|---:|---:|---|:---:|
| `lp2_a0s_5kpro_96` | kml_5kpro | LP2 96ep `A0_serial` (31/96 hit 600s budget + max_tokens=2048) | `-` | 96 | 10/96 (10.42%) | 394.18 | 368.1 | - | - | True |
| `lp2_a2_5kpro_96` | kml_5kpro | LP2 96ep `A2` stream_pipeline | `-` | 96 | 10/96 (10.42%) | 201.93 | 195.25 | - | - | True |
| `lp2_a7_bf16plain_5kpro_96` | kml_5kpro | LP2 96ep `A7` (pre-M1 compact_prompt) | `-` | 96 | 9/96 (9.38%) | 177.35 | 159.5 | - | - | True |
| `rd_a7_5kpro_34d` | kml_5kpro | RD 34ep layout=10 max_turns=40 `A7` | `-` | 34 | 0/34 (0.0%) | 317.65 | 297.05 | - | - | True |
| `h200_lp2_a1_96` | yinhe_h200 | LP2 96ep `A1` RIL (w=3 pre-triton) | `bf16_plain` | 96 | 9/96 (9.38%) | 164.74 | 156.1 | 148.6 | 95.9% / 94.1% | True |
| `h200_lp2_a7_96` | yinhe_h200 | LP2 96ep `A7` (w=3 pre-triton) | `bf16_plain` | 96 | 7/96 (7.29%) | 79.88 | 73.9 | 106.7 | 94.1% / 94.8% | True |
| `h200_w3_lp2_a2_96` | yinhe_h200 | LP2 96ep `A2` coloc w=2 | `bf16_plain` | 96 | 9/96 (9.38%) | 82.74 | 74.55 | 42.7 | 93.5% / 95.0% | True |
| `h200_w3_lp2_a6_nocp_96` | yinhe_h200 | LP2 96ep `A6` nocp coloc w=2 | `bf16_plain` | 96 | 8/96 (8.33%) | 79.69 | 73.05 | 43.8 | 92.7% / 86.0% | True |
| `h200_w4b_lp2_a6_96` | yinhe_h200 | LP2 96ep `A6` w4b Traps A-D coloc w=2 | `bf16_plain` | 96 | 8/96 (8.33%) | 81.67 | 75.4 | 44.0 | 93.2% / 86.6% | True |
| `h200_w4d_lp2_a6_adapt_hist_96` | yinhe_h200 | LP2 96ep `A6` adaptive_turn1 + hist_reason coloc w=2 | `bf16_plain` | 96 | 13/96 (13.54%) | 82.02 | 75.9 | 43.9 | 92.6% / 85.2% | True |
| `h200_w4d_lp2_339_p0` | yinhe_h200 | LP2 339-p0 (85/85) `A6` adaptive_turn1 + hist_reason | `bf16_plain` | 85 | 10/85 (11.76%) | 82.67 | 72.9 | 43.0 | 92.4% / 85.2% | True |
| `h200_w4d_lp2_339_p1` | yinhe_h200 | LP2 339-p1 (84/85, missing libero_goal_t3_D02) | `bf16_plain` | 84 | 7/84 (8.33%) | 93.23 | 77.15 | 45.0 | 92.8% / 86.2% | True |
| `h200_w4c_rd_a6_34_p1` | yinhe_h200 | RD 17/17 layout=10 max_turns=40 `A6` | `bf16_plain` | 17 | 1/17 (5.88%) | 158.19 | 158.5 | 24.8 | 91.2% / 76.6% | True |
| `h200_w3_rd_a0s_34` | yinhe_h200 | RD 16/34 layout=10 `A0_serial` | `bf16_plain` | 16 | 1/16 (6.25%) | 333.48 | 330.15 | 43.1 | 96.4% / 95.3% | True |
| `h200_w4d_lp2_339_merged` | yinhe_h200 | **Full LP2 339/339 (`coverage=1.0`) `A6` `adapt+hist` coloc** | `bf16_plain` | 339 | 30/339 (8.85%) | 83.98 | 75.70 | - | - | True |
| `h200_lp2_a0s_96_merged` | yinhe_h200 | **Full LP2 96/96 (`coverage=1.0`) `A0_serial` coloc** | `bf16_plain` | 96 | 22/96 (22.92%) | 203.68 | 148.70 | - | - | True |
| `h200_w4_lp2_a6_hist_96` | yinhe_h200 | **Full LP2 96/96 (`coverage=1.0`) `A6` `low+hist` coloc** | `bf16_plain` | 96 | 17/96 (17.71%) | 213.16 | 159.25 | 38.4 / 32.0 | 93.4% / 85.3% | True |
| `h200_w5_lp2_a5_96` | yinhe_h200 | **Full LP2 96/96 (`coverage=1.0`) `A5` `stream+warmup` coloc** | `bf16_plain` | 96 | 9/96 (9.38%) | 88.77 | 74.40 | - | - | True |
| `h200_w5_lp2_a3_96` | yinhe_h200 | LP2 95/96 `A3` non-streaming `adapt+hist` (`stream=False`) | `bf16_plain` | 95 | 5/95 (5.26%) | 87.95 | 75.00 | - | - | True |
| `h200_w5_rd_off80_merged` | yinhe_h200 | **RD `official80-34` 33/34 (`coverage=0.971`) `A6` `low+hist`** | `bf16_plain` | 33 | 3/33 (9.09%) | 484.74 | 340.00 | - | - | True |
| `h200_w5_rd_off80_adapt_merged` | yinhe_h200 | RD `official80-34` 32/34 (`coverage=0.941`) `A6` `adapt+hist` | `bf16_plain` | 32 | 0/32 (0.00%) | 264.42 | 233.60 | - | - | True |
| `lp2_a6_nocp_5kpro_96` | kml_5kpro | 5kpro LP2 92/96 `A6` `nocp` | `bf16_plain` | 92 | 11/92 (11.96%) | 174.12 | 155.65 | - | - | True |
| `lp2_a6_adapt_hist_5kpro_96` | kml_5kpro | **5kpro LP2 96/96 (`coverage=1.0`) `A6` `adapt+hist`** | `bf16_plain` | 96 | 12/96 (12.50%) | 186.87 | 160.75 | - | - | True |
| `lp2_a6_fp8plain_low_5kpro_96` | kml_5kpro | 5kpro LP2 31/96 stopped checkpoint (`sm120` FP8) | `fp8_kvfp8_plain` | 31 | 6/31 (19.35%) | 382.05 | 347.30 | - | - | True |

## 3. R2 Camera-Motion & Checkpointed / Negative Ablations (H200 coloc)

| Run | Cluster | Configuration | Profile | Eps | SR | Mean (s) | Med (s) | Tok/s | Prefix / MM Hit | Summary |
|---|---|---|---|---:|---:|---:|---:|---:|---|:---:|
| `h200_w2_lp2_a0s_96` | yinhe_h200 | LP2 `A0_serial` baseline (30/96 checkpoint) | `bf16_plain` | 30 | 8/30 (26.67%) | 236.75 | 189.5 | 62.8 | 95.7% / 92.8% | True |
| `h200_w2_lp2_a6_96` | yinhe_h200 | R2 `full` (87/96, 6/30=20.0% on keys30) | `bf16_plain` | 87 | 14/87 (16.09%) | 77.08 | 68.3 | 41.3 | 92.3% / 93.3% | True |
| `h200_w2_lp2_a7_96` | yinhe_h200 | R2 `homography_delta` (86/96) | `bf16_plain` | 86 | 11/86 (12.79%) | 78.4 | 74.85 | 40.8 | 92.3% / 93.8% | True |
| `h200_w2_lp2_a7fr_96` | yinhe_h200 | R2 `foveated_roi` (84/96) | `bf16_plain` | 84 | 8/84 (9.52%) | 80.04 | 76.0 | 40.8 | 92.0% / 92.7% | True |
| `h200_w2_lp2_a7nd_96` | yinhe_h200 | R2 `naive_diff` (57/96) | `bf16_plain` | 57 | 5/57 (8.77%) | 74.98 | 72.0 | 39.4 | 91.9% / 94.4% | True |
| `h200_w4b_lp2_a3_96` | yinhe_h200 | R1 `A3` context_compressor (22/96) | `bf16_plain` | 22 | 1/22 (4.55%) | 90.57 | 89.05 | 44.8 | 93.0% / 94.5% | False |
| `h200_w5_lp2_a6_fp8plain_low_96` | yinhe_h200 | Stopped negative ablation: uncalibrated FP8 low+hist (36/96) | `fp8_kvfp8_plain` | 36 | 3/36 (8.33%) | 154.77 | 121.75 | 85.9 | 90.7% / 86.1% | False |
| `h200_w5_lp2_a6_fp8plain_adapt_96` | yinhe_h200 | Stopped negative ablation: uncalibrated FP8 adapt+hist (25/96) | `fp8_kvfp8_plain` | 25 | 2/25 (8.0%) | 78.67 | 80.9 | 50.4 | 89.5% / 87.5% | False |

## 4. Finalized Post-11:35Z Wave 5 Runs (Previously In-Progress — All Completed / Stopped by 14:43Z)

All 9 runs listed as in-progress in the `11:35Z` mid-flight snapshot have finished (`summary.json` written; full metrics & paired speedup tables in `docs/ablation_report.md`):
- **H200 Completions:** `h200_w4_lp2_a6_hist_96` (`96/96`, `17.71%`, `213.16s`), `h200_w4d_lp2_339_merged` (`339/339`, `8.85%`, `83.98s`), `h200_lp2_a0s_96_merged` (`96/96`, `22.92%`, `203.68s`), `h200_w5_lp2_a5_96` (`96/96`, `9.38%`, `88.77s`), `h200_w5_lp2_a3_96` (`95/96`, `5.26%`, `87.95s`), `h200_w5_rd_off80_merged` (`33/34`, `9.09%`, `484.74s` / `249.03s` succ), `h200_w5_rd_off80_adapt_merged` (`32/34`, `0.00%`, `264.42s`), `h200_w4c_rd_a6_34_p2` (`16/17`, `0.00%`, `199.29s`).
- **`5kpro` Completions & Cluster Restoration:** `lp2_a6_nocp_5kpro_96` (`92/96`, `11.96%`, `174.12s`), `lp2_a6_adapt_hist_5kpro_96` (`96/96`, `12.50%`, `186.87s`), `lp2_a6_fp8plain_low_5kpro_96` (`31/96` cleanly stopped, `19.35%`, `382.05s`). All 8 `5kpro` GPUs (`0..7`) restored to `100%` `gpu-workload`, and Yinhe H200 `own_active_gpus = 0`.

## 5. Matched-Cohort Parity Proofs (Zero Selection Bias)

- **Matched `keys30` (`h200_w2_lp2_a0s_96` exact 30 episodes)**:
  - `v354_official` (`A0_s2rua`): `5/30 (16.7%)`, `mean=317.4s`, `med=246.1s`
  - `h200_w2_a0s` (`A0_serial`): `8/30 (26.7%)`, `mean=236.8s`, `med=189.5s`
  - `h200_w4_a6_hist` (`bf16_plain, low+hist`): `5/30 (16.7%)`, `mean=213.9s`, `med=130.1s` (exact SR tie with `v354_official`)
  - **`h200_w2_a6_cp` (`A6 w2`)**: **`6/30 (20.0%)`**, **`mean=84.6s` (`3.75x` vs `v354`), `med=69.7s` (`3.53x`)** — exceeds `v354_official` SR by `+3.3 pp`
  - `h200_w4d_adapt_hist`: `3/30 (10.0%)`, `mean=82.2s`, `med=69.8s`
  - `5kpro_a0s`: `1/30 (3.3%)`, `mean=360.8s` vs `5kpro_a6_nocp`: `4/26 (15.4%)`, `mean=173.3s`
- **Matched `n=87` (`w2` vs `w3` vs `w4b` vs `w4d`)**:
  - **`h200_w2_lp2_a6_96` (`w2_a6_cp`)**: **`14/87 (16.1%)`**, **`mean=77.1s` (`3.78x` vs `291.0s`), `med=68.3s` (`3.81x` vs `260.1s`)**, `turns=20.8`, `prompt_tokens=303,602`
  - `h200_w4d_lp2_a6_adapt_hist_96`: `11/87 (12.6%)`, `mean=81.8s`, `med=76.8s`, `turns=23.8`
  - `h200_w3_lp2_a6_nocp_96`: `8/87 (9.2%)`, `mean=79.4s`, `med=71.5s`, `turns=22.6`, `prompt_tokens=346,950`
  - `h200_w4b_lp2_a6_96`: `8/87 (9.2%)`, `mean=83.3s`, `med=75.7s`, `turns=24.5`, `prompt_tokens=371,288`
  - Key delta: `w2_a6_cp` ran `compact_prompt=True` + per-turn `ContextCompressor` (303k prompt tokens) without `enable_mamba_shared_prefix_checkpoint`, whereas `w4b` switched to `batched_only=True` (371k prompt tokens) + `enable_mamba_shared_prefix_checkpoint`.

## 6. Key Engineering & Literature Root-Cause Discoveries (Waves 1-5)

1. **RO `/dev/shm` + `libflashcua_sem_var.so`**: Kernel-enforced RO `/dev/shm` under `unshare -U -r -m` (`0` bytes `/dev/shm` writes) paired with `sem_open`/`sem_close`/`sem_unlink`/`shm_open`/`shm_unlink` redirection (`FLASHCUA_SEM_DIR`) unblocked `vLLM` `uniproc_executor` and NVIDIA Isaac Sim (`libcarb.so`). `TP=2` (`multiproc_executor`) failed under RO `/dev/shm` (`Engine core initialization failed`) -> `coloc` `2 x TP=1` used instead.
2. **Ngram Speculative Decoding vs Qwen3.5 Mamba Syntax Corruption**: Both `fp8_kvfp8_ngram` AND `bf16_ngram` caused `11.5 aborts/ep` (dropped `,`/`"`/`=`), whereas `fp8_kvfp8_plain` (`85.9 tok/s` med decode) and `bf16_plain` (`43-62.5 tok/s`) had **0 syntax corruption aborts**.
3. **Uncalibrated FP8 Accuracy Drop**: `fp8_kvfp8_plain` doubled decode speed (`85.9 tok/s`) with 0 syntax errors, but vLLM warned of missing FP8 calibration scales (`k_scale`/`q_scale=1.0`), reducing LP2 SR (`3/36 = 8.3%` at `low+hist`, `2/25 = 8.0%` at `adapt+hist` vs `14/73 = 19.2%` `bf16_plain low+hist` and `13/96 = 13.5%` `bf16_plain adapt+hist`).
4. **`vLLM 0.35.0` GDN Prefill Kernel (`flashinfer` -> `triton`)**: Omitting `--mamba-cache-mode align` + FlashInfer GDN degraded H200 `A7` SR (`4.7%` -> `14.0%` matched); `--gdn-prefill-backend triton` + `--enable-mamba-shared-prefix-checkpoint` restored SR and hit `90-96%` Prefix cache + `85-95%` MM cache.
5. **Untrained Model Requires `tools=[python, finish]`**: `tools=[]` caused Turn-4 `no_tool_call` collapse (`48.1-48.8s`); keeping `tools=[python, finish]` with `«...»` parsing preserved execution (`raw_flashcua_no_tools=False`).
6. **`history_reasoning=True` Doubles SR**: Preserving assistant `<think>` trace across turns boosted SR (`13.3% -> 26.7-28.6%` matched-15; `w4_a6_hist` `19.2%` vs `w3_nocp` `8.3%`).
7. **RoboDojo `official80-34` Protocol Diff**: `v353`/`v85` solved `classify_objects` at turns 64-66 and `cover_blocks` at turns 40-65 on **`layout=0, max_turns=80`** (`robodojo_w17_34ep_official80_prio.json`); `robodojo_baseline_34.json` (`layout=10`) with `--max-turns 40` cut episodes off prematurely before turns 46-66.
8. **`5kpro A0_serial` SR Gap (`10.4%`)**: `31/96` (`32.3%`) episodes hit `budget_s=600s` timeouts under `~22 tok/s` serial decode + `max_tokens=2048` truncations (`1/96` reached 40 turns), whereas `lp2_a6_nocp_5kpro_96` is `12.5%` at `176.6s` (`med=144.9s`).

## 7. Wave 1-5 Chronological Timeline (UTC, 2026-12-27)

- `04:38Z-05:06Z` **Smokes v1-v5**: Fixed RO `/dev/shm` `unshare -U -r -m`, `NVIDIA L20X` -> `H200` normalization, Yinhe base-36 hostname & `rund:` mountinfo regexes, `libflashcua_sem_var.so` (`sem_open`/`shm_open`), `--mamba-cache-mode`/`--mm-tensor-ipc` probes, `ep.rec.frames` dict fix (`smoke_lp2_5kpro_v3` `mean_ttft=1.07s`).
- `05:16Z-06:53Z` **Wave 1 (`5kpro` 8 GPUs + H200 16 GPUs)**: Discovered `ngram` Mamba syntax corruption (`11.5 aborts/ep`), switched to `bf16_plain`; completed `5kpro` `lp2_a2_5kpro_96` (`96/96`, `10.4%`, `201.9s`), `lp2_a7_bf16plain_5kpro_96` (`96/96`, `9.4%`, `177.3s`), `lp2_a0s_5kpro_96` (`96/96`, `10.4%`, `394.2s`), `rd_a7_5kpro_34d` (`34/34`, `0/34`, `317.6s`), and H200 `w=3` `h200_lp2_a1_96` (`164.7s`) & `h200_lp2_a7_96` (`79.9s`).
- `07:09Z-08:00Z` **Wave 2 (H200 `coloc` `2xTP=1` + `--gdn-prefill-backend triton`)**: Eliminated decode contention; ran `w2_lp2_a0s_96` (`26.7%` on 30), `w2_lp2_a6_96` (`16.1%`, `77.1s`, `med=68.3s`), and R2 `homography_delta` (`86/96`, `12.8%`, `78.4s`), `foveated_roi` (`84/96`, `9.5%`, `80.0s`), `naive_diff` (`57/96`, `8.8%`, `75.0s`); M1 fixed `Mask`/tuple prompt signatures; `tools=[]` Turn-4 collapse discovered and reverted.
- `08:21Z-09:19Z` **Wave 3 & Wave 4/4b (Literature-Audit Upgrades + Traps A-D)**: Completed `w3_lp2_a2_96` (`96/96`, `82.7s`), `w3_lp2_a6_nocp_96` (`96/96`, `79.7s`), `w4b_lp2_a6_96` (`96/96`, `81.7s`), `w3_rd_a0s_34` (`16/34`, `333.5s`); launched `w4_lp2_a6_hist_96` (`low+hist`, `19.2%`, `93.7%` prefix hit).
- `09:44Z-11:09Z` **Wave 4c/4d (`budget_s+300s` Watchdog, `339-ep` Shards, `history_reasoning`)**: Completed `w4d_lp2_a6_adapt_hist_96` (`96/96`, `13.5%`, `82.0s`, `med=75.9s`), `w4d_lp2_339_p0` (`85/85`, `11.8%`, `82.7s`, `med=72.9s`), `w4d_lp2_339_p1` (`84/85`, `8.3%`, `93.2s`), `w4c_rd_a6_34_p1` (`17/17`, `5.9%`, `158.2s`); `p2` (`49/85`) & `p3` (`21/84`) active; `TP=2` (`w4d_lp2_a6_tp2_hist_96`) failed `multiproc_executor` under RO `/dev/shm`.
- `10:36Z-11:32Z` **Wave 5 (`fp8_kvfp8_plain` + RoboDojo `official80-34`)**: Verified `fp8_kvfp8_plain` runs `85.9 tok/s` (`0` syntax aborts) on H200 and `37.6 tok/s` on `5kpro`, observed uncalibrated FP8 SR drop (`8.0-8.3%`) vs `bf16_plain` (`19.2%`), stopped H200 FP8 jobs (`dlcispnnvgoyhug0`, `dlc2zo1e3x64jnpe`) at `36/96` & `25/96` to maintain `<=16` H200 cap alongside external workspace job, and launched `bf16_plain` `w5_rd_off80_p1` (`dlc11edwjveurvah`) & `p2` (`dlc1ftu70rfwk4ps`) (`layout=0`, `--max-turns 80`, `low+hist`).
- `11:35Z-14:43Z` **Final Wave 5 Completions, Backfill, Exports & Restoration**: Completed & merged `h200_w4d_lp2_339_merged` (`339/339`), `h200_lp2_a0s_96_merged` (`96/96`), `h200_w4_lp2_a6_hist_96` (`96/96`), `h200_w5_lp2_a5_96` (`96/96`), `h200_w5_lp2_a3_96` (`95/96`), `h200_w5_rd_off80_merged` (`33/34`, recovering `deposit_coin` + `put_bottles_into_dustbin` via `dlclwgm4rdwzjof2`), `lp2_a6_adapt_hist_5kpro_96` (`96/96`), and stopped `lp2_a6_fp8plain_low_5kpro_96` at `31/96`; exported 5 stripped trajectories (`trajectories/`), restored all `5kpro` GPUs `0..7` to `100%` `gpu-workload`, verified `own_active_gpus=0` on H200, and finalized `docs/ablation_report.md`.
