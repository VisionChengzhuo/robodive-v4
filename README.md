# RoboDive v4 (`FlashCUA-RUA` → `Fast-Reflection RUA`)

Low-latency embodied **Robot-Use Agent (RUA)** harness & post-training codebase on **`Qwen3.8-27B`** (frozen native vocabulary, zero new tokens, lossless native `qwen3_5_mtp` `k=3` speculative decoding) for **LIBERO-Pro2** and **RoboDojo**.

---

## Latest Verified Results & Conclusions (2026-12-29 CST, `319/319` pytest PASS)

### 1. Zero-Vocab Lossless `v4-hybrid` Protocol (Fixes the `58.3%` Filter Drop Bias)
- **Root Cause Diagnosed**: Pure narrow DSL decompilation in `v3` dropped **`58.3%`** (`19,771` records) of `Fast-RUA-SFT-Action` and up to **`82.4%`** of complex RoboDojo trajectories — selectively discarding `if/else` branching, spatial coordinate math, and `try/except` recovery.
- **Two-Tier Zero-Vocab Fix (`v4-hybrid`)**: Added 5 missing primitives (`camera!`, `to_pixel!`, `drive! about=...`, `push_arc!`, `rim_pick!`) + lossless **`«py!\n...\n»`** escape hatch ([`flashcua_rua/action_dsl.py`](flashcua_rua/action_dsl.py), [`scripts/build_flashcua_sft_data.py`](scripts/build_flashcua_sft_data.py)):
  - **Empirical Retention**: `Fast-RUA-SFT-Action` **`41.7% → 99.64%`** (`29,483 / 29,591`), `val` **`100.0%`** (`298 / 298`).
  - **Turn Mix**: **`~77.5%`** ultra-compact `«...»` macro-DSL (`~82 tok/turn`) + **`~22.5%`** lossless `«py!...»` for branching/math/recovery; `23.0%` causal `hold!=0`; `0` legacy residue.

### 1.1 Verified `v4-hybrid` Stage-1 Full-Param SFT (`Qwen3.8-27B` + `bf16_mtp`, `LIBERO-Pro2 n=339` & `n=96`)
- **`ep10` + `adaptive_keyframe` (`--thinking-mode off --max-tokens 2048`, `96/96` complete)**: **`SR = 29.2% (28/96)`** (`+2.1 pp` vs `full` `27.1%`, `+2.1 pp` vs official `27.08%` 96-ep reference, `+6.3 pp` vs H200 `A0_serial` `22.9%`), end-to-end wall **`P50 35.5 s / Mean 40.2 s / P90 60.5 s`** (**`5.07×`** vs H200 `A0_serial` `203.7 s`, **`7.24×`** vs official `291.0 s` reference), success wall **`P50 25.4 s / Mean 28.8 s / P90 40.9 s`**, **`0/96` `no_tool_call`**, wire `-3.6%` / visual tokens `-4.5%` (decode `23.6 s`, sim `11.1 s`, TTFT `3.2 s`, SAM3 `4.7 s`).
- **Official Full `LIBERO-Pro2 n=339` (`ep10` + `full`, `339/339` = `100%` coverage)**: **`SR = 28.32% (96/339)`** (`+7.08 pp` vs `v3 LoRA16` `21.24%`; `spatial 28.57%` / `object 52.33%` / `goal 27.06%` / `libero_10 4.76%`), end-to-end wall **`P50 34.80 s / Mean 37.95 s / P90 57.96 s`** (**`5.37×`** vs H200 `A0_serial` `203.7 s`, **`7.67×`** vs official `291.0 s` reference), success wall **`P50 23.40 s / Mean 25.37 s / P90 30.35 s`** (`Decode 22.09 s`, `Sim 10.70 s`, `SAM3 3.97 s`, `AttachEncode 0.35 s`, `TTFT 0.21 s`), **`0/339` `no_tool_call`**, live **`bf16_mtp` accept_len = `3.27`** (`75.6%` draft acc, `n=1,148`).
- **Official Full `LIBERO-Pro2 n=339` (`ep10` + `adaptive_keyframe`, `339/339` = `100%` coverage)**: **`SR = 28.61% (97/339)`** (`+0.29 pp` vs `full`; `object 55.81%` / `goal 28.24%` / `spatial 25.00%` / `libero_10 4.76%`), end-to-end wall **`P50 35.10 s / Mean 38.51 s / P90 59.64 s`** (`7.62×` vs `293.3 s` ref), success wall **`P50 24.00 s / Mean 25.40 s / P90 31.16 s`** (`Decode 22.77 s`, `Sim 10.88 s`, `SAM3 4.49 s`, `AttachEncode 0.40 s`, `TTFT 0.21 s`), **`Wire -4.6% / VisTok -6.0%`** — 3rd consecutive positive SR gain + lower transport cost across base `n=96` (`+4.2 pp`), `ep10 n=96` (`+2.1 pp`), and `ep10 n=339` (`+0.29 pp`).
- **In Progress**: Clean Stage-1 R2 (`2 epochs`, PIL-verified, zero-leak) SFT and official `RoboDojo@fbfbbcb` `max_turns=80` evaluations (after diagnosing `max_turns=40` truncation and fixing dual-arm `CodeAsGuard` + `thinking_mode="off"` escalation in `f9a35b5`/`bce43a6`) are currently running; see [`docs/QWEN38_FLASHCUA_RESULTS.md`](docs/QWEN38_FLASHCUA_RESULTS.md) §5.6.

### 2. Full Official `LIBERO-Pro2` `n=339` (`100%` Coverage) Paired Benchmark (`5kpro 6×TP1 bf16_mtp`)

| Metric (`liberopro2_official_339ep.json`, `339/339` Complete) | **CTRL** (`v3 LoRA16+MTP`, no guard/router) | **Phase A Pure** (`v3 + <4 ms CodeAsGuard + TriSpeedRouter`) | **Delta** |
|---|---:|---:|---|
| **Overall Success Rate** | `20.35% (69 / 339)` | **`21.24% (72 / 339)`** | **`+0.89 pp`** (`3/4` suites won) |
| **`libero_10` (Long-Horizon)** | `4.8% (4 / 84)` | **`10.7% (9 / 84)`** | **`+5.9 pp` (`2.25×` SR)** |
| **`libero_object` / `libero_goal` / `libero_spatial`** | `44.2%` / `21.2%` / **`10.7%`** | **`46.5%`** / **`22.4%`** / `4.8%` | `+2.3` / `+1.2` / `-5.9 pp` |
| **Mean / Median / Success Wall (s)** | **`60.67 s` / `46.00 s` / `34.32 s` (`6.98×`)** | `80.94 s` / `60.10 s` / `37.86 s` (`6.33×`) | `+20.27 s` mean |
| **Verified `bf16_mtp` Accept Length** | **`3.021`** (`n=2,034` engine samples) | `2.878` (`n=2,724` engine samples) | `-0.143` |

### 3. Large-Scale `LIBERO-Pro2` `n=96` 5-Arm Component Ablation (`5kpro 6×TP1 bf16_mtp`)

| Arm (`liberopro2_official_96ep_stratified.json`) | Coverage | **SR** | `obj / goal / spat / l10` | Mean / Med Wall | **Success Wall** | **MTP Accept Len** |
|---|---:|---:|---|---:|---:|---:|
| **1. CTRL** (`v3`, no guard/router/duplex) | `96/96` | `18.75% (18/96)` | `37.5 / 25.0 / 0.0 / 12.5` | `65.09 s` / `46.05 s` | `33.74 s` (`7.10×`) | — |
| **2. `CodeAsGuard`-Only** (`v3 + <4 ms Guard`) | `96/96` | **`23.96% (23/96)` (`+5.21 pp`)** | `58.3 / 29.2 / 0.0 / 8.3` | `89.52 s` / **`50.10 s`** | **`34.03 s` (`7.04×`)** | **`2.895`** (`n=849`) |
| **3. Phase A Pure** (`v3 + Guard + Router`) | `96/96` | **`25.00% (24/96)` (`+6.25 pp`)** | **`62.5`** `/ 25.0 / 8.3 / 4.2` | `87.29 s` / `74.35 s` | **`34.28 s` (`6.99×`)** | `2.820` (`n=818`) |
| **4. Phase A+B UPGRADED** (`+Duplex +Lookahead`) | `95/96` | `24.21% (23/95)` (`+5.46 pp`) | `56.5 / 20.8 / 12.5 / 8.3` | `94.40 s` / `63.70 s` | `39.06 s` (`6.13×`) | — |
| **5. Phase A+B + Stage-2 `<reflect>` Pilot** | `96/96` | `21.88% (21/96)` (`+3.13 pp`) | `45.8 /` **`29.2`** `/ 4.2 / 8.3` | **`78.40 s (-16.9%)`** / `61.50 s` | `39.98 s` (`5.99×`) | **`2.935`** (`n=711`) |

### 4. Key Engineering Conclusions (All Empirically Verified)
1. **Decouple Phase A vs Phase B (`> 40%` Static SR Gate)**: `Phase A Pure` beat `Phase A+B` in BOTH SR (`25.00%` vs `24.21%`) and speed (`34.28 s` vs `39.06 s` succ wall; `87.29 s` vs `94.40 s` mean), confirming premature async lookahead should stay gated until static SR crosses `~40%`.
2. **`<4 ms` Zero-LLM `CodeAsGuard` Delivers `83%` of the Harness Gain Alone**: `CodeAsGuard`-Only achieved `+5.21 pp` (`18.75% → 23.96%`) with `0.004 ms` median CPU overhead, `50.10 s` median wall, and `34.03 s` (`7.04×`) success wall.
3. **Avoid Escalating `thinking=off` SFT Weights into Untrained Long `<think>`**: On full `n=339`, `Phase A Pure` won 3/4 suites (`libero_10` `2.25×`: `4.8% → 10.7%`), while `CTRL` beat it on `libero_spatial` (`10.7%` vs `4.8%`) and `MTP accept_len` (`3.021` vs `2.878`) because `TriSpeedRouter` escalated `thinking=off` weights into OOD `<think>`.
4. **Native `bf16_mtp` Survives Multi-Stage SFT**: Grafted `qwen3_5_mtp` (`k=3`) held **`2.88–3.02`** mean acceptance length across `> 6,300` live vLLM samples (`< 4%` drift vs base, passing the `< 15%` gate; H200 `164.9 tok/s` = `2.54×` lossless decode).
5. **Stage-2 Reflection Must Be Near-On-Policy Guided DAgger (Not High-Ratio Offline Mining)**: Arm 5 proved live `<reflect>` emission with `0` parse crashes (`-16.9%` wall, `-33.8%` early aborts vs Arm 4), but surfaced **`32.1%` clean false-trigger rate** (target `< 15%`), directly guiding full Stage-2 to use **controlled sim perturbations + Guided Student DAgger + `-100` failure-prefix masking + `>= 40%` clean replay** on top of lossless `v4-hybrid` Stage-1 full-param SFT (currently queued #1 on Yinhe H200).

---

## Codebase Index & Documentation

### Core Runtime & Data/Training Modules
- **`flashcua_rua/action_dsl.py`**: Zero-vocab `v4-hybrid` DSL compiler (`«...»`, `!`, `>`, `|`, `«py!...»` escape hatch, 15 primitives, `<state>` & `<reflect>` tag stripping, `soft_guards`).
- **`flashcua_rua/guard_and_router.py`**: `ASTLookaheadPolicy` (auto-blocks lookahead across `py!` & perception barriers), `<4 ms` zero-LLM `CodeAsGuard`, and `TriSpeedBrainRouter`.
- **`flashcua_rua/stream_pipeline.py`**: Fail-fast SSE streaming parser & read-only perception early dispatch (comment/quote-aware `«py!...»` streaming).
- **`flashcua_rua/duplex_runtime.py`**: `DuplexChunkExecutor` macro-chunk async ring queue + Ora-Omni `«cont!»` / `«abort! > ...»` / `«sync!»` preemption primitives (Phase B/C).
- **`flashcua_rua/adapters/hexashell_hook.py`**: Non-invasive HexaShell `Episode` / `session.dispatch` hook (`TailPrefillOverlap`, `AsyncVisionWarmupManager`, live guard/router telemetry).
- **`flashcua_rua/context_compressor.py`**, **`motion_transport.py`**, **`vision_cache.py`**, **`serving_profile.py`**, **`config.py`**: Idle-time compaction, R2 visual transport, deterministic MM prefix caching, `bf16_mtp` serving profiles, and typed `HarnessConfig`.
- **`scripts/build_flashcua_sft_data.py`**: Deterministic two-tier AST decompiler (`--hybrid-py-escape` for `99.64%` retention + causal `hold` tracking + round-trip verification).
- **`scripts/build_stage2_short_reflection_data.py`**: Motion-level `<reflect>` Stage-2 dataset builder (Phoenix / AHA grounded, `<= 180` chars on anomaly turns, zero overhead on clean turns).
- **`scripts/graft_mtp_to_full_ckpt.py`** & **`scripts/merge_flashcua_lora_mtp.py`**: Lossless `15`-tensor `mtp.*` grafting (`--in-place` + copy fallback for OSSFS) and LoRA+MTP merge.
- **`scripts/verify_v3_in_sim.py`**, **`deploy_5kpro.sh`**, **`dlc_robodojo_hexashell.sh`**: Live MuJoCo replay verification & multi-GPU evaluation runners.

### Reports, Roadmap & Machine-Verified Results
- **v4.0 High-Level Algorithm & System Roadmap (Phase A/B/C + Stage 1–3)**: [`docs/FLASHCUA_RUA_EXPERIMENT_PLAN.md`](docs/FLASHCUA_RUA_EXPERIMENT_PLAN.md)
- **Full Qwen3.8-27B Bringup, SFT, `n=96` 5-Arm & `n=339` Paired Results**: [`docs/QWEN38_FLASHCUA_RESULTS.md`](docs/QWEN38_FLASHCUA_RESULTS.md)
- **Architecture, Absorbed Papers & Harness Synthesis**: [`docs/ARCHITECTURE_AND_ABSORBED_METHODS.md`](docs/ARCHITECTURE_AND_ABSORBED_METHODS.md)
- **Example Trajectories (`v3` Duplex & `v2` Full-Param)**: [`examples/trajectories/qwen38_v3_duplex/README.md`](examples/trajectories/qwen38_v3_duplex/README.md)
- **Machine-Verified `n=96` & `n=339` JSON Summaries**:
  - `n=339` Paired: [`5kpro_v3_lora16_lp2_339_ctrl_summary.json`](results/v4/5kpro_v3_lora16_lp2_339_ctrl_summary.json), [`5kpro_v3_lora16_lp2_339_phaseA_summary.json`](results/v4/5kpro_v3_lora16_lp2_339_phaseA_summary.json)
  - `n=96` 5-Arm: [`5kpro_v3_lora16_lp2_96_ctrl_summary.json`](results/v4/5kpro_v3_lora16_lp2_96_ctrl_summary.json), [`5kpro_v3_lora16_lp2_96_guard_only_summary.json`](results/v4/5kpro_v3_lora16_lp2_96_guard_only_summary.json), [`5kpro_v3_lora16_lp2_96_phaseA_summary.json`](results/v4/5kpro_v3_lora16_lp2_96_phaseA_summary.json), [`5kpro_v3_lora16_lp2_96_guard_router_summary.json`](results/v4/5kpro_v3_lora16_lp2_96_guard_router_summary.json), [`5kpro_v3_reflect_lora16_lp2_96_guard_router_summary.json`](results/v4/5kpro_v3_reflect_lora16_lp2_96_guard_router_summary.json)
  - Yinhe H200 `v3` Full-Param: [`h200_v3_full_lp2_24_e3_noduplex_summary.json`](results/v4/h200_v3_full_lp2_24_e3_noduplex_summary.json), [`h200_v3_full_lp2_24_e4_duplex_summary.json`](results/v4/h200_v3_full_lp2_24_e4_duplex_summary.json), [`h200_v3_full_rd_off80_34_duplex_summary.json`](results/v4/h200_v3_full_rd_off80_34_duplex_summary.json)

---

## Historical Pure-Harness Baseline (Wave 1–5 on `SenseNova-RoboRSI-27B`)

Prior to Qwen3.8-27B SFT, Wave 1–5 established pure-harness speedups without model training (**`2.48×`** same-HW on H200 `coloc`, **`2.11×–2.26×`** on `5kpro`, `3.49×` vs `v354`), proving that co-achieving `>= 4×` speedup AND zero SR loss requires compact-protocol SFT + native MTP:
- **Wave 1–5 Ablation & Timeline Reports**: [`docs/ablation_report.md`](docs/ablation_report.md), [`docs/v4_results_and_timeline.md`](docs/v4_results_and_timeline.md), [`docs/literature_synthesis.md`](docs/literature_synthesis.md)
- **Wave 1–5 Summaries & Stripped Trajectories**: [`results/v4/h200_runs_final.json`](results/v4/h200_runs_final.json), [`results/v4/5kpro_runs_final.json`](results/v4/5kpro_runs_final.json), [`examples/trajectories/README.md`](examples/trajectories/README.md)

## Hard Invariants
- **Zero `/dev/shm` writes**: All image encoding, downscaling, and caching stay strictly in process memory (`io.BytesIO`) or `/var/tmp` / persistent storage.
- **Compute & Data Isolation**: Evaluated strictly on **RTX 5000 Pro (`5kpro`)** and **Yinhe DLC H200** (`0` A800 GPUs); zero private datasets, secrets, or raw base64 blobs committed to Git.
