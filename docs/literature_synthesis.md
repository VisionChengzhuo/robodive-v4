# Literature Synthesis: Pure-Harness Acceleration for Robot-Use Agents

This document synthesizes recent Computer-Use Agent (CUA) and Vision-Language-Action (VLA) / Robot-Use Agent (RUA) acceleration literature and maps which mechanisms transfer **purely at the harness and serving layer without model training** to **`SenseNova-RoboRSI-27B`** on **RoboDojo** and **LIBERO-Pro**.

> **Empirical Wave 1–5 Disposition (`docs/ablation_report.md`):**
> Pure-harness systems optimizations yielded **`2.48×` same-hardware speedup on Yinhe H200 `coloc`** (`203.68s -> 82.02s`, atop `1.93×` pure hardware `5kpro -> H200`) and **`2.11×–2.26×` on `5kpro`** (`2.11×` at `+2.08 pp` SR); `A6 adapt+hist` reached **`3.49×` mean (`4.79×` paired)** vs `v354` on `339/339` LIBERO-Pro2 with an SR trade-off (`8.85%` vs `20.06%`), while `A6 low+hist` matched `v354` on `keys30` (`5/30 = 16.7%`) and reached `17.71%` (`96ep`) at `1.37×` vs `v354`. Conversely, zero-shot `«...»` compact DSL (`A3`: `0.0%` emission with tools; `2.94%` SR with `tools=[]`), `ngram` speculative decoding (`11.5 aborts/ep`), `history_reasoning=False`, and uncalibrated FP8 (`8.0%–8.3%` H200 SR) **did not transfer cleanly without SFT/calibration**; clean runs used **`bf16_plain` + `--gdn-prefill-backend triton` + `history_reasoning=True` + standard `python(code)` XML/JSON SSE streaming**.

---

## 1. Bottleneck Diagnosis on Baseline `SenseNova-RoboRSI-27B`

Verified baseline traces (`hexashell/runtime/episode.py` + `cells.jsonl` + `transcript.json`) show that end-to-end episode wall-clock time (`result.json["seconds"]`) is overwhelmingly dominated by LLM inference and redundant multi-turn tokens rather than physics simulation:

- **LIBERO-Pro (`v354` serial baseline)**: `345.7s` sample wall time (`293.3s` mean across 339 episodes), where simulator startup (`5.9s`) and control steps (`32.2s`) account for **~11%**, while LLM/harness overhead accounts for **~89%** (`28` turns, `656,792` prompt tokens, `9,913` completion tokens of which **69.3% are reasoning tokens**).
- **RoboDojo (`v8.8.1` CAG/S2-RUA baseline)**: `947.2s` mean wall time across 34 episodes (`58.4` turns, `2.11M` mean prompt tokens), with `CAG` spawning `121` speculative branches for `0` hits (`65.3%` cancellation waste) and `1.29M` wasted background prompt tokens.

Achieving a **>=4× wall-clock speedup** without retraining requires attacking all four dominant latency terms simultaneously: (1) unnecessary reasoning & verbose action tokens, (2) speculative/async background waste (`CAG`, `K=5`, `Decision2`), (3) serial stall between token generation, Python/robot execution, and visual observation encoding, and (4) unbounded multi-turn image/prompt growth and uncompensated camera streams.

---

## 2. Literature Survey & Pure-Harness Transferability

### 2.1 FlashCUA (CMU L3 Lab — Aggarwal & Welleck, `Pranjal2041/FlashCUA`)
FlashCUA converts off-the-shelf VLMs into ~100 ms/turn real-time GUI agents without extra training via four systems mechanisms:
1. **Real-time Interaction Language (RIL)**: Replaces verbose JSON/XML tool schemas (~40–50 wrapper tokens per call) with ultra-compact `<10`-token text primitives (e.g., `«click!511,413»`), cutting action-decode latency by ~5× without FSQ or vocabulary expansion.
   - *Pure-harness transfer & empirical result (`action_dsl.py`)*: We implemented FlashCUA's `«...»` compiler (`!`, `>`, `|`) compiling deterministically into guarded HexaShell Python. However, **empirically on untrained `SenseNova-RoboRSI-27B`**, zero-shot `«...»` yielded **`0.0%` (`0/4,028` turns)** emission when `tools=[python, finish]` were bound and collapsed to **`2.94%` (`2/68`, `57.4%–64.7%` `no_tool_call`)** under `tools=[]` (`raw_flashcua_no_tools=True`). Thus, compact `«...»` protocol adoption **requires lightweight SFT** (as in FlashCUA/Fast-RUA), whereas the compiler safely serves as an optional post-SFT / tool-internal shortcut.
2. **Streaming Action Parsing & Execution Pipelining**: Incrementally parses primitives from the SSE token stream and dispatches execution while trailing tokens continue decoding.
   - *Pure-harness transfer & empirical result (`stream_pipeline.py`)*: Incremental JSON-string unescaping + `ast.parse` top-level block boundary detection lets complete standard `python(code)` XML/JSON SSE tool statements execute immediately inside the persistent kernel, with early SSE abort (`stream_aborted_early`) on errors/`EpisodeOver`. Coupled with `AsyncVisionWarmupManager` (FlashCUA prefix/vision warmup), `A3_context_comp -> A5_stream_warmup` cut `succ_wall_s` by `-12.0%` (`65.94s -> 58.04s`) and improved SR by **`+4.12 pp`** (`5.26% -> 9.38%`).
3. **Idle-Time Context Compression**: Compacts older observations while the environment executes actions so compression adds near-zero critical-path latency, while keeping prefixes cache-friendly.
   - *Pure-harness transfer & empirical result (`context_compressor.py`)*: Runs on a background thread during simulator `goto`/`look` idle windows with `batched_only=True` gating (`images_max -> images_low`) so turns below `images_max` stay byte-identical append-only. Across 40-turn LIBERO-Pro2 (`--max-model-len 65536`), `ContextCompressor` logged **`comp_applied=0`** (never exceeding `images_max` or native `262,144` context; only `--max-model-len 65536` triggered `2/96` `context_refused` in `A6 w4_hist` and `6/31` in `rd_off80`), avoiding unnecessary prefix busting (`93.4%` vLLM prefix cache hit rate).
4. **Differential Screen Streaming**: Transmits only changed tile regions over persistent connections, exploiting ~98% static pixel ratios in desktop GUIs.
   - *Robotics caveat (why R2 is required)*: Unlike static desktop monitors, robotic wrist cameras (`wrist`, `left_wrist`, `right_wrist`) and panning/tilting head cameras undergo continuous ego-motion. Naive pixel differencing either triggers near-100% false diffs or misaligns stale tiles, motivating R2 motion-compensated transport (`motion_transport.py`).

### 2.2 ORA-Omni (Amazon FAR ROMA) & Open-RUA
- **ORA-Omni / ROMA (Realtime Omni Action Model)**: A 9B unified autoregressive model trained to interleave visual-textual reasoning and 30 Hz dual-arm chunked control inside a 1M-token single stream, autonomously deciding when to think vs. act.
  - *Transfer boundary*: End-to-end 30 Hz low-level action chunking and autonomous token-level think/act switching require ROMA-style post-training and cannot be applied directly to `SenseNova-RoboRSI-27B` without training (our `adaptive_turn1` thinking budget is an **untrained harness heuristic** aligned with Fast-RUA's concise reasoning, not ORA-Omni's learned interleaving). However, its **single-stream control** principle directly motivates removing `robodive-v3`'s fragmented dual-system `S1`/`S2`/`Decision2`/`MC` async loops (`A1`).
- **Open-RUA (`openrua.ai` / `uni-robot-agent`)**: Demonstrates that a zero-abstraction code-execution harness allows general VLMs/coding agents to manipulate robots reliably via Python perception/control primitives without custom action heads.
  - *Pure-harness transfer*: Validates HexaShell's persistent Python kernel (`robot.find`, `robot.measure`, `robot.goto`, `robot.gripper`) and explains why untrained `SenseNova-RoboRSI-27B` strongly defaults to `python(code)` tool calls.

### 2.3 Fast-RUA (`arXiv:2612.06021`)
Fast-RUA post-trains `Qwen3.8-27B` with (a) dedicated 3D perception tools offloaded to Python, (b) concise reasoning SFT + online GRPO RL, and (c) companion **DFlash2** speculative decoding (`serve_dflash.py`), achieving `40.7s` mean wall time (`10` turns, `1,106` completion tokens) on LIBERO-Pro.

- **Directly transferable pure-harness techniques & empirical findings**:
  1. **3D Perception Offloading**: Already realized in HexaShell (`robot.find(cam, query)` via SAM3, `robot.measure`, `robot.to_world`).
  2. **Concise / Adaptive Thinking vs. Reasoning History (`adaptive_turn1`, `history_reasoning`)**: Because `<think>` accounts for `73.9%–75.5%` of completion tokens (`310–367` reasoning vs `110–119` action tokens/turn), `adaptive_turn1` (planning on Turn 1, skipping `<think>` on clean Turns 2+, escalating on retry) cuts H200 `coloc` mean wall time `203.68s -> 82.02s` (`2.48×`; `3.49×` vs `v354` on `339ep`), though trading off SR (`13.54%` vs `22.92%` on `96ep`; `8.85%` vs `20.06%` on `339ep`; `0/32` on 80-turn dual-arm RoboDojo where per-turn `low` thinking is needed). Crucially, **`history_reasoning=False` hurt SR (`A2`–`A5`)**, whereas keeping **`history_reasoning=True`** restored **`+5.21 pp` to `+9.38 pp` SR** at `<3%` latency overhead (`preserve_thinking=True` kept prefix caching intact when empty shells were present).
- **Why `qwen3_5_mtp`, `DFlash2`, `ngram`, and uncalibrated FP8 failed without SFT/calibration**:
  1. **`qwen3_5_mtp` is unavailable**: Although `SenseNova-RoboRSI-27B`'s `config.json` declares `"mtp_num_hidden_layers": 1`, inspection of `model.safetensors.index.json` confirms **zero `mtp` weights** in the checkpoint.
  2. **`DFlash2` architecture & tokenizer mismatch**: `Qwen3.8-27B-DFlash2` has `model_type="qwen3"`, `is_causal=false`, and `eos_token_id=248044`, whereas `SenseNova-RoboRSI-27B` is `Qwen3_5ForConditionalGeneration` (`model_type="qwen3_5"`, 64 hybrid Gated DeltaNet + full attention layers) with `eos_token_id=[248046, 248044]`.
  3. **Wave 1–5 negative findings on `ngram` & uncalibrated FP8**: `ngram` speculative decoding corrupted Qwen3.5 hybrid Mamba syntax (`11.5 aborts/ep` vs `0`), and uncalibrated `fp8_kvfp8_plain` degraded H200 SR (`8.0%–8.3%` vs `17.71%`) and slowed `5kpro` (`382.05s`). All clean H200/`5kpro` runs therefore used **`bf16_plain`** alongside `vLLM 0.35.0` Gated DeltaNet serving fixes (**`--gdn-prefill-backend triton --enable-mamba-shared-prefix-checkpoint`**), achieving **`92–96%`** KV prefix cache hit rates (`0.201s` `mean_ttft_s`).

### 2.4 VLA-Cache, FlashVLA, and StreamingVLA
- **VLA-Cache**: Exploits temporal continuity across consecutive manipulation frames to reuse static visual KV representations (~1.7× CUDA latency speedup without training) via attention-guided token selection inside the VLA.
  - *Transfer distinction (`vision_cache.py`, `context_compressor.py`)*: Without modifying model attention, we use deterministic frame canonicalization at the serving layer to drive `--mm-processor-cache-gb` visual encoder cache hits (`85–95%`), plus batched `batched_only=True` eviction (`context_compressor.py`, adapted from FlashCUA).
- **StreamingVLA**: Uses Action Flow Matching and Adaptive Early Observation (`AEO`) to overlap observation/generation with execution.
  - *Pure-harness transfer (`adapters/hexashell_hook.py`)*: Intercepting `session.dispatch` around `goto`/`both`/`arc`/`look` overlaps R2 `MotionTransport` pre-encoding and `AsyncVisionWarmupManager` (FlashCUA prefix warmup) with simulator execution (`--gdn-prefill-backend triton` and `--enable-mamba-shared-prefix-checkpoint` belong to `vLLM 0.35.0` Qwen3.5 Mamba/GDN serving rather than `StreamingVLA`).
- **FlashVLA**: Uses staggered rolling-buffer denoising with chunk-wise causal attention for flow-matching action heads (30 Hz control). Because `SenseNova-RoboRSI-27B` emits autoregressive Python tool calls rather than flow-matching chunks, FlashVLA does not apply without retraining.

---

## 3. R2 Camera-Motion & Viewpoint-Change Image Transmission Analysis

When a wrist camera moves with the end-effector or a base/head camera pans:
1. **Why naive differencing fails**: Pixel-wise MAD/MSE triggers full-frame retransmission on slight camera translation or rotation, and stale-patch reuse misaligns object pixel coordinates `(u, v)` passed to `robot.find` / `robot.to_world`.
2. **Motion-compensated R2 design (`motion_transport.py`)**:
   - **Gripper Self-Occlusion Masking**: Masks the bottom band of `wrist`/`left_wrist`/`right_wrist` views before feature matching so moving gripper fingers never corrupt background motion estimation.
   - **TCP Kinematics Gating + `ORB` + `RANSAC` Homography**: Uses `robot.state()` `(||Δp||, ||Δθ||)` to distinguish static vs. moving frames; for moving frames, estimates planar background homography and crops only genuine non-ego residual motion ROIs or falls back immediately to a clean keyframe when inlier ratio `< 0.35` or warp RMSE is high.
   - **Coordinate-Ruler Overlays (`foveated_roi`)**: Any downscaled (`0.5×–0.65×`) global context view or zoomed ROI crop renders original full-resolution coordinate rulers/labels so VLM spatial lookups remain 1:1 with full-resolution `(x, y)` coordinates, capped at `PICTURES_PER_TURN <= 8`.
   - **Token vs. Wire Accounting**: Separates compressed `wire_bytes` from Qwen3.5-VL visual token cost (`ceil(h/32) * ceil(w/32)` with `patch_size=16, spatial_merge_size=2`).

---

## 4. Summary Mapping Matrix (Literature vs. Wave 1–5 Empirical Outcomes)

| Technique | Literature Origin | Pure-Harness (No Training)? | Empirical Wave 1–5 Outcome in `flashcua_rua` |
|---|---|---|---|
| Remove async `S1`/`CAG`/`K=5`/`D2` | ORA-Omni single-stream | **Yes** | Clean `K=1` serial stream (`A1`, removes `65.3%` CAG cancel waste) |
| Concise / adaptive thinking + `hist=T` | Fast-RUA (`2612.06021`) | **Partial** (SR vs speed) | `adaptive_turn1`: `2.48×` H200 / `3.49×` vs `v354` (`8.85%` vs `20.06%`); `low+hist`: `17.71%` (`keys30` tie at `1.37×`). **`history_reasoning=True` required (`+5.21` to `+9.38 pp`)**. |
| Compact FlashCUA `«...»` raw actions | FlashCUA (CMU L3) | **Needs SFT** | `0.0%` (`0/4,028`) zero-shot `«...»` with tools; `2.94%` SR collapse with `tools=[]` |
| 3D perception offloading | Fast-RUA / Open-RUA | **Yes** | HexaShell `robot.find`/`measure`/`to_world` (`python(code)` tool) |
| `DFlash2` / `qwen3_5_mtp` / `ngram` / FP8 | Fast-RUA / Qwen3.5 | **Failed w/o SFT/cal.** | Missing MTP & DFlash2 mismatch; `ngram` caused `11.5 aborts/ep`; uncal. FP8 cut H200 SR (`8.0–8.3%`). **`bf16_plain` + GDN Triton (`92–96%` prefix hit) won.** |
| SSE streaming + early vision warmup | FlashCUA / StreamingVLA (AEO) | **Yes** | `StreamPipeline` (XML `python` SSE) + `AsyncVisionWarmupManager`: `+4.12 pp` SR, `-12.0%` `succ_wall_s` |
| Idle-time batched prefix compression | FlashCUA (prefix-safe) | **Yes** | `batched_only=True` `ContextCompressor` (`comp_applied=0` under 40t `65536` cap; native `262,144`) |
| MM serving cache + R2 delta transport | VLA-Cache (serving) + R2 | **Trade-off** | MM cache `85–95%` hits; R2 `homography_delta` saved `-38.7%` wire / `-16.9%` vis tok (`51.73s` succ), `full` kept `+3.3 pp` SR (`16.09%` vs `12.79%`) |
| Flow-matching rolling buffer / 30 Hz chunking | FlashVLA / ORA-Omni | **No** | Excluded (requires action-head / ROMA training) |
