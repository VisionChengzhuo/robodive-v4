# Literature Synthesis: Pure-Harness Acceleration for Robot-Use Agents

This document synthesizes recent Computer-Use Agent (CUA) and Vision-Language-Action (VLA) / Robot-Use Agent (RUA) acceleration literature and maps which mechanisms transfer **purely at the harness and serving layer without model training** to **`SenseNova-RoboRSI-27B`** on **RoboDojo** and **LIBERO-Pro**.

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
   - *Pure-harness transfer (`action_dsl.py`)*: We adopt FlashCUA's exact `«...»` action block syntax directly with `!` (single call), `>` (sequential chaining), and `|` (parallel execution) — e.g. `«find!"wrist","book" > measure! > goto!0.42,-0.11,0.18 > grip!0»` and `«goto!left,0.35,0.18,0.12 | goto!right,0.35,-0.18,0.12»` — compiled deterministically into HexaShell Python with injected `.ok`/`.holding`/`len(...)>0` fail-fast guards and no JSON/XML wrappers. Because `«`/`»`/`!`/`>`/`|` already exist in the tokenizer, **zero tokenizer or weight changes** are needed.
2. **Streaming Action Parsing & Execution Pipelining**: Incrementally parses primitives from the SSE token stream and dispatches execution while trailing tokens continue decoding.
   - *Pure-harness transfer (`stream_pipeline.py`)*: Incremental JSON-string unescaping + `ast.parse` top-level block boundary detection lets complete Python/RIL statements execute immediately inside the persistent kernel, with immediate SSE stream cancellation on the first runtime error.
3. **Idle-Time Context Compression**: Compacts older observations while the environment executes actions so compression adds near-zero critical-path latency, while keeping prefixes cache-friendly.
   - *Pure-harness transfer (`context_compressor.py`)*: Runs on a background thread during simulator `goto`/`look` idle windows, performing batched eviction (`images_max -> images_low`) instead of per-turn eviction so vLLM KV prefixes stay valid across multi-turn batches.
4. **Differential Screen Streaming**: Transmits only changed tile regions over persistent connections, exploiting ~98% static pixel ratios in desktop GUIs.
   - *Robotics caveat (why R2 is required)*: Unlike static desktop monitors, robotic wrist cameras (`wrist`, `left_wrist`, `right_wrist`) and panning/tilting head cameras undergo continuous ego-motion. Naive pixel differencing either triggers near-100% false diffs (thrashing bandwidth and visual tokens) or misses background shift while keeping stale tiles misaligned with updated pixel coordinates. This directly motivates our R2 motion-compensated transport (`motion_transport.py`).

### 2.2 ORA-Omni (Amazon FAR ROMA) & Open-RUA
- **ORA-Omni / ROMA (Realtime Omni Action Model)**: A 9B unified autoregressive model trained to interleave visual-textual reasoning and 30 Hz dual-arm chunked control inside a 1M-token single stream, autonomously deciding when to think vs. act.
  - *Transfer boundary*: End-to-end 30 Hz low-level action chunking and autonomous token-level mode switching require ROMA-style post-training and cannot be applied directly to `SenseNova-RoboRSI-27B` without training. However, its **single-stream interleaved control** principle directly reinforces removing `robodive-v3`'s fragmented dual-system `S1`/`S2`/`Decision2`/`MC` async loops in favor of a single unified agent stream (`A1`).
- **Open-RUA (`openrua.ai` / `uni-robot-agent`)**: Demonstrates that a zero-abstraction code-execution harness allows general VLMs/coding agents to manipulate robots reliably via Python perception/control primitives without custom action heads.
  - *Pure-harness transfer*: Validates HexaShell's persistent Python kernel (`robot.find`, `robot.measure`, `robot.goto`, `robot.gripper`) and motivates stripping narrative prompt overhead (`compact_prompt=True`) while keeping exact API signatures and coordinate frames.

### 2.3 Fast-RUA (`arXiv:2612.06021`)
Fast-RUA post-trains `Qwen3.8-27B` with (a) dedicated 3D perception tools offloaded to Python, (b) concise reasoning SFT + online GRPO RL, and (c) companion **DFlash2** speculative decoding (`serve_dflash.py`), achieving `40.7s` mean wall time (`10` turns, `1,106` completion tokens) on LIBERO-Pro.

- **Directly transferable pure-harness techniques**:
  1. **3D Perception Offloading**: Already realized in HexaShell (`robot.find(cam, query)` via SAM3, `robot.measure`, `robot.to_world`).
  2. **Concise / Adaptive Thinking & Reasoning Stripping**: Setting `thinking_mode="off"` or `"adaptive_turn1"` (planning lightly on turn 1, acting directly thereafter, and escalating to `"low"` only on error/retry) combined with `history_reasoning=False` cuts the ~69% reasoning-token overhead. Critically, **`preserve_thinking=True` must stay enabled** in `chat_template.jinja` (with empty `reasoning_content=""` on prior turns) so prior `<think>\n\n</think>\n\n` prefixes stay byte-identical and never bust vLLM's KV prefix cache.
- **Why `qwen3_5_mtp` and `DFlash2` require explicit probing & fallbacks on `SenseNova-RoboRSI-27B`**:
  1. **`qwen3_5_mtp` is unavailable**: Although `SenseNova-RoboRSI-27B`'s `config.json` declares `"mtp_num_hidden_layers": 1`, inspection of `model.safetensors.index.json` confirms there are **zero `mtp` weights** in the checkpoint. Enabling `method="qwen3_5_mtp"` fails at model load.
  2. **`DFlash2` architecture & tokenizer mismatch**: The existing `Qwen3.8-27B-DFlash2` drafter checkpoint has `model_type="qwen3"`, `is_causal=false`, and `eos_token_id=248044`, whereas `SenseNova-RoboRSI-27B` is `Qwen3_5ForConditionalGeneration` (`model_type="qwen3_5"`, 64 hybrid layers mixing `linear_attention` Gated DeltaNet and `full_attention` every 4 layers) with `eos_token_id=[248046, 248044]`. Consequently, pure-harness speculative decoding on `SenseNova-RoboRSI-27B` must use `ngram` prompt-lookup (effective on repetitive Python/RIL robot calls), FP8 + KV-FP8 quantization, CUDA graphs, and an automated `DFlash2` compatibility/acceptance-rate probe (`serving_profile.py`) that skips cleanly when rejected or when mean acceptance `< 1.2`.

### 2.4 VLA-Cache, FlashVLA, and StreamingVLA
- **VLA-Cache**: Exploits temporal continuity across consecutive manipulation frames to reuse static visual KV representations (~1.7× CUDA latency speedup without training), selectively recomputing task-relevant tokens.
  - *Pure-harness transfer (`vision_cache.py`, `context_compressor.py`)*: At the vLLM serving layer, deterministic frame canonicalization (stable dimensions and JPEG encoding) maximizes `--mm-processor-cache-gb` visual encoder cache hits, while batched prefix eviction (`images_max -> images_low`) and `0.5×` intermediate non-pinned downscaling minimize prefix invalidations and prefill tokens.
- **StreamingVLA**: Overlaps action generation with action execution and adaptive early scene observation to eliminate synchronous idle bubbles.
  - *Pure-harness transfer (`adapters/hexashell_hook.py`)*: Intercepting `session.dispatch` around `goto`/`both`/`arc`/`look` triggers observation capture and R2 `MotionTransport` pre-encoding immediately when the simulator step completes, overlapping encoding with the end of the step and before `Gateway.ask()`.
- **FlashVLA**: Uses staggered rolling-buffer denoising with chunk-wise causal attention for flow-matching action heads (30 Hz control). Because `SenseNova-RoboRSI-27B` emits autoregressive Python/RIL tool calls rather than iterative diffusion/flow-matching chunks, FlashVLA's denoising buffer does not apply without retraining.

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

## 4. Summary Mapping Matrix

| Technique | Literature Origin | Pure-Harness (No Training)? | Mechanism in `flashcua_rua` |
|---|---|---|---|
| Remove async `S1`/`CAG`/`K=5`/`D2` | ORA-Omni single-stream | **Yes** | Pure `K=1` serial harness (`A1`) |
| Concise / adaptive thinking + KV-safe history | Fast-RUA (`2612.06021`) | **Yes** | `thinking_mode` + `history_reasoning=False` with `preserve_thinking=True` (`A2`) |
| Compact FlashCUA `«...»` raw actions | FlashCUA (CMU L3) | **Yes** | `«...»` (`!`, `>`, `\|`) blocks (`find`/`measure`/`world`/`look`/`goto`/`grip`/`state`/`finish`) + fail-fast guards (`A3`) |
| 3D perception offloading | Fast-RUA / Open-RUA | **Yes** | HexaShell `robot.find`/`measure`/`to_world` (`A0+`) |
| `DFlash2` / `qwen3_5_mtp` | Fast-RUA / Qwen3.5 | **Probed / Fallback** | Missing MTP weights & arch/EOS mismatch -> `ngram` + FP8 + CUDA graphs (`A4`) |
| SSE incremental action execution | FlashCUA / StreamingVLA | **Yes** | `IncrementalToolArgsParser` + fail-fast `StreamPipeline` + `dispatch` pre-encode (`A5`) |
| Idle-time batched prefix compression | FlashCUA / VLA-Cache | **Yes** | `ContextCompressor` (`16 -> 8`, `0.5×` downscale, tool prune) (`A6`) |
| Motion-compensated visual streaming | FlashCUA diff + R2 | **Yes** | `MotionTransport` (`homography_delta`, `foveated_roi`) (`A7`) |
| Flow-matching rolling buffer / 30 Hz chunking | FlashVLA / ORA-Omni | **No** | Excluded (requires action-head / ROMA training) |
