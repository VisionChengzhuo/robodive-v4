# FlashCUA-RUA

Pure-harness FlashCUA-style acceleration prototype for Robot-Use Agents (**RUAs**) on **RoboDojo** and **LIBERO-Pro**, running unmodified `SenseNova-RoboRSI-27B` weights without any model training, FSQ/vocabulary expansion, fixed-frequency async generation (`v3_async`, `CAG`, `K`-way Best-of-K), or async decision/discrimination models (`Decision2`, `MC`, `S1`, `JEV`).

## Architecture Overview

`flashcua_rua` wraps existing HexaShell / RoboDojo runners non-invasively to accelerate `SenseNova-RoboRSI-27B` without model training. Empirically across Wave 1–5 (`docs/ablation_report.md`), pure-harness optimizations achieved **`2.48×` same-hardware speedup on Yinhe H200 `coloc`** (`203.68s -> 82.02s`, alongside `1.93×` pure HW upgrade `5kpro -> H200`) and **`2.11×–2.26×` on `5kpro`** (`2.11×` at `+2.08 pp` SR); `A6 adapt+hist` reached `3.49×` vs `v354` (`4.79×` paired both-succeeded) with an `adaptive_turn1` SR trade-off (`8.85%` vs `20.06%`), while `A6 low+hist` preserved SR parity (`17.71%`; exact `5/30 = 16.7%` on `keys30` at `1.37×` vs `v354`). **Co-achieving `>=4×` speedup AND zero SR loss simultaneously requires lightweight SFT/FP8 calibration.**

- **`flashcua_rua/config.py`**: Typed `HarnessConfig` and ablation preset builder (`A0_serial`, `A1`–`A7`), enforcing strict rejection of forbidden `v3_async` / `decision2` / `cag` flags.
- **`flashcua_rua/action_dsl.py`**: Compact FlashCUA `«...»` action DSL compiler (`!`, `>`, `|`) compiling into guarded HexaShell Python, plus `build_compact_system_prompt`. *(Empirical Wave 1–5 note: untrained `SenseNova-RoboRSI-27B` emitted `0.0%` `«...»` with `tools=[python, finish]` and collapsed to `2.94%` SR with `tools=[]`, so compact `«...»` requires SFT.)*
- **`flashcua_rua/context_compressor.py`**: Idle-time context compressor (`ContextCompressor`) supporting `batched_only=True` gating (`images_max -> images_low`), `0.5×` intermediate frame downscaling, stale tool-output pruning, and `<think>` shell preservation. *(Under `--max-model-len 65536` on 40-turn LIBERO-Pro2, `batched_only=True` kept `comp_applied=0`, preserving `93.4%` KV prefix hit rates; `SenseNova-RoboRSI-27B` supports `262,144` native context.)*
- **`flashcua_rua/stream_pipeline.py`**: Incremental JSON/AST parser (`IncrementalToolArgsParser`) and single-execution, fail-fast SSE streaming pipeline (`StreamPipeline`) handling standard `python(code)` XML/JSON SSE tool calls (`+4.12 pp` SR and `-12.0%` `succ_wall_s` vs non-streaming).
- **`flashcua_rua/motion_transport.py`**: R2 camera-motion-compensated visual transport (`full`, `naive_diff`, `homography_delta`, `foveated_roi`); `homography_delta` cuts wire bytes `-38.7%` and vision tokens `-16.9%` (`51.73s` `succ_wall_s`), while `full` preserves `+3.3 pp` higher SR (`16.09%` vs `12.79%`).
- **`flashcua_rua/vision_cache.py` & `flashcua_rua/serving_profile.py`**: Deterministic frame canonicalization for vLLM multimodal prefix caching (`85–95%` MM cache hit rate) plus vLLM fallback ladder (`bf16_plain` verified cleanest on H200/`5kpro` with `--gdn-prefill-backend triton` + `--enable-mamba-shared-prefix-checkpoint`) and `DFlash2` compatibility probe.
- **`flashcua_rua/adapters/hexashell_hook.py`**: Non-invasive HexaShell `Episode` / `session.dispatch` hook for single-execution streaming, async vision/KV warmup (`AsyncVisionWarmupManager`), and adaptive retry thinking escalation.

## Ablation Ladder (`A0`–`A7`) & Empirical Disposition

| ID | Preset Variant (`config.py`) | Empirical Wave 1–5 Disposition (`docs/ablation_report.md`) |
|---|---|---|
| `A0_serial` | `baseline_serial` (`K=1`, `medium`, `history_reasoning=True`, `90/60`) | Verified baseline (`5kpro 394.18s / 10.42%`, `H200 coloc 203.68s / 22.92%`) |
| `A1` | `clean_serial` (`v3_async`/`CAG`/`Decision2`/`MC`/`JEV` removed) | Verified clean single-stream baseline |
| `A2` | `A1 + compact_think` (`adaptive_turn1`, `history_reasoning=False` in preset) | `2.46×` H200 speed (`82.74s`); `history_reasoning=True` later proved **`+5.21 pp` to `+9.38 pp` SR** (`A2`–`A5` vs `A6`) |
| `A3` | `A2 + action_dsl` (FlashCUA `«...»` raw action blocks) | **Requires SFT**: `0.0%` (`0/4,028`) `«...»` with tools; `2.94%` collapse with `tools=[]`. *(Note: `ablation_report.md` §4.1 `A3_context_comp` tested `idle_compress=True, stream=False`.)* |
| `A4` | `A3 + serving_fast` (FP8 + KV-FP8 + `ngram` preset) | **`ngram` & uncalibrated FP8 failed**: `ngram` caused `11.5 aborts/ep`; uncalibrated `fp8_kvfp8_plain` dropped SR to `8.0%–8.3%`. Clean runs used **`bf16_plain` + GDN Triton**. |
| `A5` | `A4 + stream_pipe` (SSE incremental AST execution + pre-encode) | **Verified win** (`stream=T` over `python(code)` XML SSE + `AsyncVisionWarmupManager`): `+4.12 pp` SR, `-12.0%` `succ_wall_s` |
| `A6` | `A5 + idle_ctx_comp` (`batched_only=True`, `16 -> 8` cap) | **Best verified H200 configs (`bf16_plain`, `hist=T`)**: `adapt+hist` `2.48×` H200 / `3.49×` vs `v354` (`339ep`); `low+hist` `17.71%` SR (`comp_applied=0` under 40-turn cap) |
| `A7` | `A6 + r2_motion_tx` (`homography_delta` / `foveated_roi`) | `homography_delta` saved `-38.7%` wire & `-16.9%` vis tok (`51.73s` succ); `full` preserved `+3.3 pp` SR |

## Hard Invariants

- **Zero model training**: Existing `SenseNova-RoboRSI-27B` checkpoints are used directly.
- **Zero `/dev/shm` writes**: All image encoding, downscaling, and caching stay strictly in process memory (`io.BytesIO`) or `/var/tmp` / persistent storage.
- **Compute policy**: Evaluated strictly on **RTX 5000 Pro** (`5kpro`) and **Yinhe DLC H200** (no A800 GPUs).
- **KV-prefix stability**: `preserve_thinking=True` is kept enabled when `history_reasoning=False` so prior-turn `<think>\n\n</think>\n\n` prefixes remain byte-identical across turns.

## Latest Qwen3.8-27B Fast-Reflection RUA (`v4-hybrid` Lossless Protocol + Phase A/B/C Roadmap)

Upgraded from `v3` narrow DSL to the **zero-vocab two-tier `v4-hybrid` protocol** (`77.45%` ultra-compact `«...»` + 5 added primitives + `22.55%` lossless `«py!\n...\n»` escape hatch), eliminating the `58.3%` AST filter drop bias (`41.7% → 99.64%` retention on `Fast-RUA-SFT-Action`, `100.0%` on `val`). Paired with **`ASTLookahead + <4 ms CodeAsGuard + TriSpeedBrainRouter + Duplex`**, large-scale `LIBERO-Pro2 n=96` SR rose **`18.75% → 24.21%` (`+5.46 pp`)** at **`39.06 s` success wall (`6.13×`)**, while decoupling system evolution (**Phase A deterministic low-latency base → Phase B precondition-gated async queue → Phase C physical preemption**) from three-stage post-training (**Stage 1 lossless SFT → Stage 2 near-on-policy Guided DAgger `<reflect>` SFT → Stage 3 Effective-Reflection GRPO**).

- **High-Level Algorithm & System Roadmap (`v4.0`, Phase A/B/C + Stage 1–3)**: [`docs/FLASHCUA_RUA_EXPERIMENT_PLAN.md`](docs/FLASHCUA_RUA_EXPERIMENT_PLAN.md)
- **Qwen3.8-27B Bringup, `v2`/`v3` SFT, Duplex & `n=96` Paired Results**: [`docs/QWEN38_FLASHCUA_RESULTS.md`](docs/QWEN38_FLASHCUA_RESULTS.md)
- **Architecture, Absorbed Papers & Harness Takeaways**: [`docs/ARCHITECTURE_AND_ABSORBED_METHODS.md`](docs/ARCHITECTURE_AND_ABSORBED_METHODS.md)
- **Stage-2 Motion-Level Short-Reflection Builder**: [`scripts/build_stage2_short_reflection_data.py`](scripts/build_stage2_short_reflection_data.py)
- **Latest `v3` Duplex & `v2` Full-Param Success Trajectories**: [`examples/trajectories/qwen38_v3_duplex/README.md`](examples/trajectories/qwen38_v3_duplex/README.md)

## Verified Results, Timeline & Example Trajectories (`v4`)

- **Final Ablation & Speedup Report**: [`docs/ablation_report.md`](docs/ablation_report.md)
- **Results Snapshot & Wave 1–5 Timeline**: [`docs/v4_results_and_timeline.md`](docs/v4_results_and_timeline.md)
- **Machine-Verified Summaries**: [`results/v4/h200_runs_final.json`](results/v4/h200_runs_final.json), [`results/v4/5kpro_runs_final.json`](results/v4/5kpro_runs_final.json), [`results/v4/r1_ablation_summary.md`](results/v4/r1_ablation_summary.md), [`results/v4/r2_ablation_summary.md`](results/v4/r2_ablation_summary.md), [`results/v4/official_baselines.json`](results/v4/official_baselines.json)
- **Real Example Trajectories (base64-stripped)**: [`examples/trajectories/README.md`](examples/trajectories/README.md) — 5 real episode walkthroughs & stripped JSON traces (`01` LIBERO-Pro2 `32.0s` fast success, `02` persistent-`<think>` recovery, `03` RoboDojo `official80-34` 49-turn success, `04` paired same-HW `A0_serial` vs `A6` `4.11×` comparison, `05` `ngram` corruption vs `bf16_plain` diagnostic).

## Literature

See [`docs/literature_synthesis.md`](docs/literature_synthesis.md) for the grounded analysis of FlashCUA, ORA-Omni / Open-RUA, Fast-RUA (`arXiv:2612.06021`), and VLA-Cache / FlashVLA / StreamingVLA.
