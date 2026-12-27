# FlashCUA-RUA

Pure-harness FlashCUA-style acceleration prototype for Robot-Use Agents (**RUAs**) on **RoboDojo** and **LIBERO-Pro**, running unmodified `SenseNova-RoboRSI-27B` weights without any model training, FSQ/vocabulary expansion, fixed-frequency async generation (`v3_async`, `CAG`, `K`-way Best-of-K), or async decision/discrimination models (`Decision2`, `MC`, `S1`, `JEV`).

## Architecture Overview

`flashcua_rua` wraps existing HexaShell / RoboDojo runners non-invasively while targeting >=4× end-to-end episode wall-clock speedup with zero success-rate degradation:

- **`flashcua_rua/config.py`**: Typed `HarnessConfig` and ablation preset builder (`A0_serial`, `A1`–`A7`), enforcing strict rejection of forbidden `v3_async` / `decision2` / `cag` flags.
- **`flashcua_rua/action_dsl.py`**: Compact FlashCUA `«...»` action DSL compiler (`!` single call, `>` sequential chaining, `|` parallel execution) compiling `find`, `measure`, `world`, `look`, `goto`, `grip`, `state`, and `finish`/`done` directly into guarded HexaShell Python (with `.ok`/`.holding`/`len(...)>0` fail-fast guards), plus compact raw-action prompt builder (`build_compact_system_prompt`).
- **`flashcua_rua/context_compressor.py`**: Idle-time context compressor (`ContextCompressor`) performing batched KV-prefix-friendly image eviction (`images_max -> images_low`), `0.5×` intermediate frame downscaling (preserving pinned `start_*` / task-card frames and latest observations), stale tool-output/traceback pruning, and `preserve_thinking=True` empty `<think>` shell preservation.
- **`flashcua_rua/stream_pipeline.py`**: Incremental JSON/AST parser (`IncrementalToolArgsParser`) and single-execution, fail-fast SSE streaming pipeline (`StreamPipeline`).
- **`flashcua_rua/motion_transport.py`**: R2 camera-motion-compensated visual transport (`full`, `naive_diff`, `homography_delta`, `foveated_roi`) with gripper self-occlusion masking, TCP kinematics gating, keyframe fallbacks, and coordinate-ruler overlays.
- **`flashcua_rua/vision_cache.py` & `flashcua_rua/serving_profile.py`**: Deterministic frame canonicalization for vLLM multimodal prefix caching plus a hardware-aware vLLM fallback ladder and `DFlash2` compatibility probe.
- **`flashcua_rua/adapters/hexashell_hook.py`**: Non-invasive HexaShell `Episode` / `session.dispatch` hook for single-execution streaming, idle pre-encoding, and adaptive retry thinking escalation.

## Ablation Ladder (`A0`–`A7`)

| ID | Variant | Core Mechanism |
|---|---|---|
| `A0_serial` | `baseline_serial` | Unmodified serial baseline (`K=1`, `medium`, `history_reasoning=True`, `90/60` images) |
| `A1` | `clean_serial` | Pure `K=1` harness with `v3_async`/`CAG`/`Decision2`/`MC`/`JEV` removed |
| `A2` | `A1 + compact_think` | `adaptive_turn1` thinking, `history_reasoning=False` (`preserve_thinking=True`), compact prompt |
| `A3` | `A2 + action_dsl` | FlashCUA `«...»` raw action blocks (`!`, `>`, `\|`) + fail-fast guards |
| `A4` | `A3 + serving_fast` | vLLM FP8 + KV FP8 + `ngram` + Mamba cache align + CUDA graphs + prefix/mm cache |
| `A5` | `A4 + stream_pipe` | SSE incremental AST execution + fail-fast abort + `dispatch` pre-encode hooks |
| `A6` | `A5 + idle_ctx_comp` | Idle-time batched eviction (`16 -> 8`), `0.5×` intermediate downscale, tool pruning |
| `A7` | `A6 + r2_motion_tx` | Camera-motion-compensated visual transport (`homography_delta` / `foveated_roi`) |

## Hard Invariants

- **Zero model training**: Existing `SenseNova-RoboRSI-27B` checkpoints are used directly.
- **Zero `/dev/shm` writes**: All image encoding, downscaling, and caching stay strictly in process memory (`io.BytesIO`) or `/var/tmp` / persistent storage.
- **Compute policy**: Evaluated strictly on **RTX 5000 Pro** (`5kpro`) and **Yinhe DLC H200** (no A800 GPUs).
- **KV-prefix stability**: `preserve_thinking=True` is kept enabled when `history_reasoning=False` so prior-turn `<think>\n\n</think>\n\n` prefixes remain byte-identical across turns.

## Verified Results, Timeline & Example Trajectories (`v4`)

- **Results & Wave 1–5 Timeline**: [`docs/v4_results_and_timeline.md`](docs/v4_results_and_timeline.md)
- **Raw Machine-Verified Summaries**: [`results/v4/h200_runs.json`](results/v4/h200_runs.json), [`results/v4/5kpro_runs.json`](results/v4/5kpro_runs.json), [`results/v4/official_baselines.json`](results/v4/official_baselines.json)
- **Real Example Trajectories (base64-stripped)**: [`examples/trajectories/README.md`](examples/trajectories/README.md) — 5 real episode walkthroughs & stripped JSON traces (`01` LIBERO-Pro2 `32.0s` fast success, `02` persistent-`<think>` recovery, `03` RoboDojo `official80-34` 49-turn success, `04` paired same-HW `A0_serial` vs `A6` `4.11×` comparison, `05` `ngram` corruption vs `bf16_plain` diagnostic).

## Literature

See [`docs/literature_synthesis.md`](docs/literature_synthesis.md) for the grounded analysis of FlashCUA, ORA-Omni / Open-RUA, Fast-RUA (`arXiv:2612.06021`), and VLA-Cache / FlashVLA / StreamingVLA.
