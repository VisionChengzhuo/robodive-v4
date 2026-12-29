# FlashCUA-RUA Architecture, Absorbed Literature & Yinhe Harness Synthesis

**Updated:** 2026-12-29 (CST)  
**Target Model:** `Qwen3.8-27B` (frozen text vocabulary, zero new tokens, lossless native `bf16_mtp` `k=3`)  
**Benchmarks:** `LIBERO-Pro2` (Franka Panda single-arm, MuJoCo — scaling to `96` stratified & `339` full official episodes) & `RoboDojo` (`ARX-X5` dual-arm, Isaac Sim — `34` tasks & multi-seed `68–80` episodes)  
**Hard Policy:** Zero A800 GPUs; zero `/dev/shm` dataset/model/cache writes; zero third-party/Yinhe-private data copied outside Yinhe.

---

## 1. End-to-End System Architecture

`flashcua_rua` combines **compact frozen-vocabulary action syntax**, **lossless native MTP speculative decoding**, **pre-setup motion-tail duplex prefill**, and **clean simulation-verified SFT** into a single non-invasive harness:

```mermaid
flowchart LR
    OBS["Env Frames + Proprioception\n(Canonicalized RGB, Mem-Only)"] --> R2["R2 Visual Transport\n(full / homography_delta / foveated_roi)\n+ Deterministic Vision Cache"]
    R2 --> KV["Single Append-Only KV Prefix\nvLLM bf16_mtp (qwen3_5_mtp, k=3)\nGDN Triton + Mamba Prefix Align"]
    KV -->|"SSE Stream\n<state>...</state> «...»"| PIPE["Incremental Fail-Fast Compiler\naction_dsl.py + stream_pipeline.py\n(soft_guards, pair norm, 0/1 grip)"]
    PIPE -->|"Immediate Action Dispatch"| DUP["3-Stage Duplex Engine\nduplex_runtime.py + hexashell_hook.py"]
    DUP -->|"Stage 1: Safe Motion Tail\n(pre-setup wrapped_dispatch)"| PRE["Background Tail Prefill\n(Next-Turn Vision + Prefix Warmup)"]
    PRE -.->|"TTFT -49.5%\n1.81s -> 0.91s"| KV
    DUP -->|"Stage 2/3: Macro-Chunk Queue\n& Guard Preemption"| ENV["Robot / Sim Kernel\n(HexaShell / LIBERO-Pro2 / RoboDojo)"]
    ENV -->|"New Frames + Hold State"| OBS
```

### Core Modules in This Codebase
| Module | Responsibility | Key Verified Properties |
|---|---|---|
| [`flashcua_rua/action_dsl.py`](../flashcua_rua/action_dsl.py) | Frozen-vocab `«...»` compiler (`!`, `>`, `\|`) + `camera!`/`to_pixel!`/`push_arc!`/`rim_pick!` + **lossless `«py!\n...\n»` hybrid escape hatch**, `<state>` causal header, `soft_guards`, unified `0`/`1` gripper | `143/143` unit tests pass; raises `Fast-RUA-SFT-Action` retention from `41.7%` -> **`99.64%`** (`77.45%` pure `«...»` / `22.55%` `«py!»`) |
| [`flashcua_rua/guard_and_router.py`](../flashcua_rua/guard_and_router.py) | `ASTLookaheadPolicy` (static safe-transit allowlist/blocklist), zero-VLM `<4 ms` CPU `CodeAsGuard (L0–L3)` + `EpochController`, single-prefix `TriSpeedBrainRouter` (`off`/`low`/`medium`) | Live-verified in Isaac Sim RoboDojo (`dlc7bi9zf3vom7la`): **`0.003 ms`** median CPU guard, **`0.006 ms`** TCP abort, `189` router escalations, `4,622` DSL expansions |
| [`flashcua_rua/stream_pipeline.py`](../flashcua_rua/stream_pipeline.py) | Incremental SSE parser & single-execution fail-fast dispatch | `+4.12 pp` SR and `-12.0%` `succ_wall_s` vs non-streaming |
| [`flashcua_rua/duplex_runtime.py`](../flashcua_rua/duplex_runtime.py) | 3-Stage True-Duplex Engine: Stage-1 `TailPrefillOverlap`, Stage-2 `AsyncActionRingQueue`, Stage-3 `OraDuplexPreemptor` (`cont!`/`abort!`/`sync!`) | Stage-1 live-verified on `LIBERO-Pro2`: `160/160` tail prefills completed, `-49.5%` TTFT, `-27.7%` `succ_wall_s` |
| [`flashcua_rua/adapters/hexashell_hook.py`](../flashcua_rua/adapters/hexashell_hook.py) | Pre-setup `_hook_session` wrapping `session.dispatch`, dual-arm `measure!` camera routing, `AsyncVisionWarmupManager` | Live `sim_dispatch_s` hooked (`9–10 s/ep`), zero subprocess `NameError` |
| [`flashcua_rua/motion_transport.py`](../flashcua_rua/motion_transport.py) | Camera-motion-aware visual transport (`full`, `homography_delta`, `foveated_roi`) | `homography_delta` cuts wire `-38.7%`, vis tokens `-16.9%`; `full` retains `+3.3 pp` SR |
| [`scripts/build_flashcua_sft_data.py`](../scripts/build_flashcua_sft_data.py) | Causal AST decompiler (`v3`: fixed `hold=0\|1` parser, stripped legacy API/Python residue, unified `grip!0\|1`) | `14,161` train / `77,413` turns (`23.03%` `hold=1`), `10/10` (`101/101` turns) live MuJoCo+SAM3 verified |
| [`scripts/graft_mtp_to_full_ckpt.py`](../scripts/graft_mtp_to_full_ckpt.py) & [`scripts/merge_flashcua_lora_mtp.py`](../scripts/merge_flashcua_lora_mtp.py) | Zero-copy/merged preservation of base `Qwen3.8-27B` `15` `mtp.*` tensors (`849 MB`) after Full-Param or LoRA SFT | Retains lossless `2.54×` H200 / `1.87×` 5kpro decode speedup post-SFT |

---

## 2. Absorbed Papers & Techniques (Kept vs. Rejected)

| Source / Paper | Technique Studied | Status in `flashcua_rua` | Empirical Evidence / Decision |
|---|---|---|---|
| **FlashCUA** | Frozen-vocab compact action syntax `«act!args > act2 \| act3»` (zero new tokens) | **Adopted (Core)** | Cuts action tokens `-50.7%` to `-62.2%` zero-shot (`99.3%` format compliance on `Qwen3.8-27B`) and `-90.8%` total output tokens (`68.2 tok/turn`) post-SFT |
| **FlashCUA** | Overlap next-frame capture, encode & prefill during robot motion tail | **Adopted (Stage-1 Duplex)** | Live-verified on `5kpro` `LIBERO-Pro2 (n=24)`: **Mean TTFT `1.808s -> 0.913s (-49.5%)`**, **Mean Wall `-13.5%`**, **Succ Wall `42.75s -> 30.90s (-27.7%)`** |
| **Ora-Omni** | Continuous-observation streaming duplex with `cont!`/`abort!`/`sync!` preemption & epoch barriers | **Adopted (Stage-3 Engine)** | Implemented in `duplex_runtime.py`; next step integrates `<4 ms` CPU guard trigger + TCP SSE abort |
| **FastVLA / StreamingVLA / VLA-Cache** | Macro-chunk async execution queue + deterministic visual prefix caching & RoI foveation | **Adopted (Stage-2 + Vision Cache + R2)** | `85–95%` multimodal KV prefix hit rate; `homography_delta` `-38.7%` wire bytes |
| **Fast-RUA (`arXiv:2612.06021`)** | 25% general VQA co-training during action SFT + native MTP serving | **Adopted (Yinhe Full-Param SFT)** | Prevents spatial/visual collapse (`v2` Full-Param `+12.5 pp` SR vs pre-SFT; `v3` `0.5 ep` `eval_loss=0.2313`) |
| **FlashRUA (`arXiv:2612.*`)** | Dynamic Action Tokenizer with AST Parameter Lifting + Action–Stop Decoupling into micro-action libraries | **Adopted (`v4-hybrid`)** | Directly inspired our lossless hybrid split: `77.45%` routine turns stay ultra-compact `«...»` while `22.55%` spatial-math/branching/recovery turns preserve full expressivity via `«py!...»` |
| **Phoenix (`CVPR 2025`) & AHA (`ICLR 2025`)** | Motion-level short self-reflection (bridging semantic failure detection to fine-grained `delta_xyz/yaw/grip` corrections) + trajectory-level slicing | **Adopted (Stage-2 Flywheel)** | Designed for Stage-2 short-reflection SFT (`<=25 tok` causal recovery on `ok=0`/Guard aborts, zero overhead on clean turns) once Stage-1 `v4-hybrid` clears `>=30%` RoboDojo SR |
| **Native `qwen3_5_mtp` (`k=3`)** | Lossless multi-token prediction speculative decoding | **Adopted (Core Serving)** | **`2.54×`** H200 (`64.8 -> 164.9 tok/s`, mean accept `3.00–3.04`) and **`1.87×–2.7×`** `5kpro` with zero quality loss |
| **Legacy `v3_async` / `CAG` / `Decision2` / `Best-of-K`** | Fixed-frequency async generation & separate discrimination models | **Explicitly Rejected** | Replaced by low-latency S2 (`~0.9–2.5s/turn`) + deterministic duplex overlap |
| **`ngram` speculation & uncalibrated `FP8` / `KV-FP8`** | Serving-side heuristic speculation & quantization | **Explicitly Rejected** | `ngram` caused `11.5 aborts/ep`; uncalibrated FP8 dropped SR from `16–20%` to `8.0%–8.3%` |

---

## 3. Architectural Takeaways from Yinhe `Galbot-RUA` Harness (Design Concepts Only)

> **Data & Code Isolation Policy:** All inspection and live testing of the Yinhe `Galbot-RUA` harness (`wt-unified-6bench` / `f72371d`) and RoboDojo trajectory datasets were executed **strictly read-only on Yinhe (`dsw-8gpu`)** with test outputs stored under Yinhe `/mnt/oss/public/tongchengzhuo/galbot_harness_test/`. **Zero files, code, or trajectories from Yinhe public OSS are copied into this repository.**

From our architectural audit and live Yinhe `dsw-8gpu` verification (`24/25` unit tests passing; paired `Qwen3.8-27B bf16_mtp` runs in `serial` vs `streaming + tri_speed + full_l0_l3`), five engineering mechanisms directly complement `flashcua_rua`:

1. **Static AST Lookahead Allowlist/Blocklist (Upgrade to Stage-1 Tail Prefill)**
   - **Idea**: Statically classify every action block before enabling speculative next-turn prefill — allow overlap on safe transit/tail motions (`home`, `retract`, `open`, `release`, transit `goto`) while strictly blocking speculation over contact/perception primitives (`grasp`/`grip!0`, `settle_contact`, `find!`, `measure!`, `world!`).
   - **Why it helps**: Preserves the `-49.5%` TTFT gain of `--duplex-tail-prefill` while preventing premature speculation on contact transitions (explaining the 1-episode diff between `E2a` and `E2b`).

2. **Zero-VLM `<4 ms/frame` CPU `Code-as-Guard` (L0–L3) + `EpochController` Millisecond TCP Abort (Upgrade to Stage-3 Preemption)**
   - **L0 Stage-Semantic Auto-Muter**: Suppresses visual diff alarms during intentional scene-changing primitives (`push`, `sweep`, `pour`, `move_base`), keeping false-positive rate `<2%`.
   - **L1 Proprioceptive Slip & Stall Guard**: 2-tick `hold` drop detector + `<2.5 mm` wedged/stall progress detector.
   - **L2 Shadow-Normalized Arm-Masked Workspace `scene_diff`**: Catches silent knock-overs even when motion returns `status="ok"`.
   - **L3 10 Hz Target-Patch NCC Tracker (`TM_CCOEFF_NORMED`)**: Arm-occlusion freeze; `6–55 mm` drift triggers silent JIT waypoint steer; `>55 mm` drift increments `epoch` and closes the in-flight SSE TCP socket immediately.
   - **Anti-Thrashing**: `>=2` consecutive speculative rollbacks enforce 1-turn serial verification cooldown.
   - **Live Yinhe `dsw-8gpu` Measurement**: `Code-as-Guard` ran at **`1.752 ms` median / `4.96 ms` p95 CPU** (`0.013 ms` proprioceptive-only), and `EpochController` aborted in-flight speculative streams in **`0.03–0.04 ms`** (`-54%` total tokens vs serial on `Qwen3.8-27B`).

3. **Single-Prefix Tri-Speed `BrainRouter` (`shared_append_only` KV Cache)**
   - **Idea**: Keep ONE append-only KV prefix and switch reasoning effort (`none` / `low` / `medium` / `high`) turn-by-turn based on consecutive error streak, physical urgency, and remaining wall budget — no dual-model context split, no prefix invalidation.
   - **Why it helps**: Directly addresses our `thinking=off` step-budget exhaustion (`14/24` episodes in `E2a`) by escalating to brief thinking ONLY on turn 1 or after a failure/guard abort, while keeping routine turns at `thinking=off` (`~0.9s` TTFT).

4. **Milestone Compaction (`commit_stage`) + Pre-`finish` `t=0 vs NOW` Diff Zoom**
   - **Idea**: Compact long-horizon turns (`>30` turns / `>28` images) into structured stage milestones preserving 3D spatial anchors, and auto-attach a side-by-side `t=0` vs `NOW` workspace crop before accepting `finish!`.

5. **High-Level Atomic Manipulation Primitives & RoboDojo Data Scaling Insight (Yinhe-Only)**
   - High-SR RoboDojo agents (`95.0%` SR on 34 tasks, `92.3%` Standard vs `93.0%` Random) rely on composable primitives (`pick_and_lift`, `place_and_retract`, `preview_move`, `settle_contact`, `guarded_push`, `fit_box_pca`, `triangulate`) — at the cost of `26–45` LLM turns and `1.45M–2.07M` tokens/episode (`5400–10800s` timeout).
   - **Next-Phase Opportunity (Strictly on Yinhe)**: Converting Yinhe-local high-SR RoboDojo trajectories (`6,238` successes across `46–54` tasks vs `524` in `v3`) into our compact `«...»` protocol + adding `pick_and_lift` / `place_and_retract` macros can close the RoboDojo SR gap while keeping `5×–8×` end-to-end speedup.

---

## 4. Latest Verified Benchmark Snapshot (2026-12-28 22:00 CST)

| Stage / Model | Cluster | Bench (`n`) | SR | Mean Wall | Succ Wall | Mean TTFT | Speedup vs Pre-SFT `A0_serial` (`239.5s` / `475.8s`) |
|---|---|---|---:|---:|---:|---:|---:|
| Pre-SFT `Qwen3.8-27B` `A0_serial` (`bf16_plain`) | Yinhe H200 | `LIBERO-Pro2` (`24`) | `16.7% (4/24)` | `475.8 s` | `124.9 s` (`239.5 s` A0 ref) | — | `1.00×` |
| Pre-SFT `Qwen3.8-27B` `A5 + bf16_mtp + low` | Yinhe H200 | `LIBERO-Pro2` (`24`) | `20.8% (5/24)` | `166.1 s` | `86.5 s` | `0.18 s` | `2.86×` |
| **`v2` Full-Param SFT + MTP** (`thinking=off`, pre-hook-fix) | Yinhe `4×H200` | `LIBERO-Pro2` (`24`) | **`29.2% (7/24)` (`+12.5 pp`)** | **`63.1 s`** | **`45.3 s` (min `34.4 s`)** | `0.21 s` | **`7.54×` mean (`5.29×` vs `239.5s`)** |
| `v3` LoRA16+MTP **E2a (`no_duplex`)** (`soft_guards=True`) | KML `5kpro` (6×TP1) | `LIBERO-Pro2` (`24`) | `16.7% (4/24)` | `76.02 s` | `42.75 s` | `1.808 s` | `5.60×` succ (`8.22×` vs 5kpro A0) |
| **`v3` LoRA16+MTP E2b (`--duplex-tail-prefill`)** | KML `5kpro` (6×TP1) | `LIBERO-Pro2` (`24`) | `12.5% (3/24)` | **`65.77 s` (`-13.5%`)** | **`30.90 s` (`-27.7%`)** | **`0.913 s` (`-49.5%`)** | **`7.75×` succ (`9.51×` vs 5kpro A0)** |
| **`v3` Full-Param `E3` (`no_duplex`, `8w`)** | Yinhe `4×H200` | `LIBERO-Pro2` (`24`) | `20.8% (5/24)` | **`47.24 s`** | **`35.40 s`** | `0.322 s` | **`10.07×` mean** (`6.77×` succ vs `239.5s`) |
| **`v3` Full-Param `E4` (`--duplex-tail-prefill`, `8w`)** | Yinhe `4×H200` | `LIBERO-Pro2` (`24`) | **`25.0% (6/24)` (`+8.3 pp` vs A0)** | **`49.45 s`** | **`32.22 s` (min `23.5 s`)** | **`0.312 s`** | **`9.62×` mean (`7.43×` succ; `10.19×` fastest)** |
| `v3` Full-Param + Upgraded Harness (`dlc7bi9zf3vom7la`) | Yinhe `4×H200` | `RoboDojo` (`25/34`) | `0.0% (0/25)` | `220.0 s` | — | `0.371 s` | Proved Guard (`0.003 ms`) + Router (`189` esc.) live, and exposed the `58.3%–82.4%` pure-DSL filter drop bias fixed in `v4-hybrid` |

### Empirical Diagnosis of the `v3` Drop Bias & `v4-hybrid` Fix (2026-12-29)
- **Root Cause Found**: Strict pure-DSL decompilation discarded **`58.3%` (`19,771 / 33,932`)** of `Fast-RUA-SFT-Action` and **`82.4%` (`5,613 / 6,813`)** of multi-layout Astra RoboDojo trajectories—disproportionately filtering out spatial arithmetic (`np.array`), `if/else` branching, loops, and `try/except` recovery turns.
- **Fix Verified (`v4-hybrid`)**: Added `camera!`, `to_pixel!`, `drive! about=`, `push_arc!`, `rim_pick!` + the frozen-vocab **`«py!\n...\n»`** lossless escape hatch (`143/143` pytest pass). Conversion retention jumped from **`41.7% -> 99.64%`** (`Fast-RUA-SFT-Action`) and **`17.6% -> 100.00%`** (`v5_17l` non-`l0`), preserving `77.45%` pure compact `«...»` turns + `22.55%` lossless `«py!...»` turns (`0` test leakage, `0` missing images). Full-param `1×8 H200` NVLink SFT (`dlc197h43vcyn5ee`) is now training, followed by large-scale evaluation (`RoboDojo` `34 -> 80` eps, `LIBERO-Pro2` `96 -> 339` eps) and Stage-2 short-reflection flywheel.
