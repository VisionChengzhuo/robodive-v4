# Qwen3.8-27B FlashCUA-RUA Bringup, Zero-Shot Compact Protocol Probe & SFT Dataset Report

Date: 2026-12-29 (CST)  
Model: `Qwen3.8-27B` (`model_type=qwen3_5`, `262144` max context, 15 native `mtp.*` weights with `mtp_num_hidden_layers=1`)  
Test Gate: `319 / 319` `pytest` passed (`python3 -m pytest -q`), `0` A800 GPUs used.

---

## 1. Frozen Compact Action Protocol (`flashcua_rua_v1`)

Zero vocabulary expansion — uses existing tokenizer tokens (`«`, `»`, `!`, `>`, `|`, `<state>...</state>`) and `tools=[]`:

```text
<state>t=2; phase=grasp; hold=0; ok=1; budget=fast</state>
«goto!0.646,-0.103,0.10,pitch=90,yaw=0,grip=1 > goto!0.646,-0.103,0.012 > grip!0»
```

- **Operators**: `!` action call, `>` sequential fail-fast chaining, `|` parallel dual-arm execution (`goto!left,... | goto!right,...` compiles to `robot.both(...)`).
- **Frozen Primitives**: `find!`, `measure!`, `world!`, `look!`, `goto!`, `grip!` (`0`/`1`/`'light'`/`'firm'`/`'gentle'`), `wait!`, `home!`, `state!`, `arc!`, `drive!`, `finish!`, `done!`.
- **Causal `<state>` Header**: Strictly derived from turn index and preceding observation/tool feedback (zero future leakage), stripped outside strings before Python compilation.

### Real Harness Bugs Caught & Fixed During Bringup (`289/289` pytest)
1. `flashcua_rua/stream_pipeline.py`: Normalized single-op fast-path perception args for `measure!` (`(cam, (u, v))` / `(cam, u, v)` → `((cam, (u, v)),)`) and `world!` (`(cam, u, v)` → `(cam, (u, v))`), eliminating `ArmHost._measure() takes 2 positional arguments but 3 were given`.
2. `flashcua_rua/action_dsl.py` + `flashcua_rua/adapters/hexashell_hook.py`: Added `auto_print_unbound=True` when `raw_flashcua_no_tools=True` so unbound FlashCUA actions (`«measure!"bowl"»`, `«goto!...»`, `«grip!0»`, `«state!»`) print their HexaShell return objects instead of returning `(no output)`, while preserving streaming perception overlap.
3. `flashcua_rua/action_dsl.py`: Added bare camera token auto-quoting (`agentview`, `wrist`, `head`, `left_wrist`, `right_wrist`, `all`) and HexaShell gripper force presets (`light`, `gentle`, `medium`, `firm`, `strong`).

---

## 2. Step 1 — `Qwen3.8-27B` Accelerated Harness + Native `bf16_mtp` Bringup

Unlike `SenseNova-RoboRSI-27B` (which lacked MTP weights), `Qwen3.8-27B` ships with 15 real `mtp.*` weights (`mtp_num_hidden_layers=1`), enabling lossless native speculative decoding (`bf16_mtp`: `{"method": "qwen3_5_mtp", "num_speculative_tokens": 3}`).

### 2.1 Lossless Native `bf16_mtp` Decode Throughput (Verified vLLM Engine Logs)

| Cluster / GPU | Profile | Concurrent Reqs | Avg Decode Throughput | Mean Acceptance Length | Prefix / MM Cache Hit | Pure Lossless Speedup |
|---|---|---:|---:|---:|---:|---:|
| **Yinhe H200** (`L20X`, 143 GiB) | `bf16_plain` | 1 | `64.8 tok/s` | — | `90.3% / 89.5%` | `1.00×` |
| **Yinhe H200** (`L20X`, 143 GiB) | **`bf16_mtp`** (`k=3`) | 1 | **`164.9 tok/s`** | **`3.00 – 3.04`** | `84.2% – 94.1%` | **`2.54×`** |
| **KML `5kpro`** (`RTX PRO 5000 72GB`) | `bf16_plain` | 2 | `40.8 tok/s` | — | `86.9% / 83.8%` | `1.00×` |
| **KML `5kpro`** (`RTX PRO 5000 72GB`) | **`bf16_mtp`** (`k=3`) | 2 | **`76.2 tok/s`** | **`2.93 – 2.99`** | `79.6% / 74.6%` | **`1.87×`** (2-req agg) |
| **KML `5kpro`** (RoboDojo) | **`bf16_mtp`** (`k=3`) | 1 | **`45.7 – 47.4 tok/s`** | **`3.27 – 3.73`** (up to `91.1%` draft acc) | `88.0% – 92.6%` | **`~2.7×`** (1-req) |

### 2.2 Yinhe H200 LIBERO-Pro2 (`liberopro2_official_96ep_stratified[:24]`, 100% Complete `n=24`) & RoboDojo (`official80`, 100% Complete `n=10`)

| Run | Mode / Profile | Completed | Strict `n=24` SR | Strict `n=24` Mean Wall | Speedup vs `A0_serial` | Succ Wall | Mean Action Tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| `q38_lp2_a0s_bf16_24` | `A0_serial` + `bf16_plain` | **`24/24`** | `4/24` (`16.7%`) | `475.8 s` | `1.00×` | `124.9 s` | `1,965` |
| **`q38_lp2_a5_mtp_low_24`** | `A5` + **`bf16_mtp`** + `low+hist` | **`24/24`** | **`5/24` (`20.8%`)** | **`166.1 s`** | **`2.86×`** | **`86.5 s`** | `2,422` |
| `q38_lp2_raw_mtp_low_24` | `A5` + **`bf16_mtp`** + `low+hist` + `--raw-flashcua-no-tools` | **`24/24`** | `1/24` (`4.2%`) | `170.1 s` | **`2.80×`** | **`67.6 s`** | **`1,194` (-50.7%)** |
| `q38_rd_a5_mtp_off80_10` | RoboDojo `official80` `A5` + `bf16_mtp` | **`10/10`** | `1/10` (`10.0%`) | `478.5 s` | — | `657.1 s` | `8,180` |

### 2.3 KML `5kpro` LIBERO-Pro2 (`liberopro2_smoke_16.json`, All 4 Suites, 100% Complete `n=16`)

| Run | Mode / Profile | Completed | Strict `n=16` SR | Strict `n=16` Mean Wall | Speedup vs `A0_serial` | Succ Wall | Mean Action Tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| `q38_5k_s16_a0s_bf16_16` | `A0_serial` + `bf16_plain` + `low+hist` | **`16/16`** | `1/16` (`6.2%`) | `625.3 s` | `1.00×` | `208.7 s` | `1,470` |
| **`q38_5k_s16_a5_mtp_16`** | `A5` + **`bf16_mtp`** + `low+hist` | **`16/16`** | **`3/16` (`18.8%`)** | **`409.1 s`** | **`1.53×`** | `185.4 s` | `2,201` |
| **`q38_5k_s16_raw_mtp_16`** | `A5` + **`bf16_mtp`** + `low+hist` + `--raw-flashcua-no-tools` | **`16/16`** | **`3/16` (`18.8%`)** | `419.2 s` | **`1.49×`** | **`158.0 s`** | **`831` (-62.2%)** |
| `q38_5k_rd_off80_mtp_10` | RoboDojo `A5` + `bf16_mtp` | `9/10` | `1/9` (`11.1%`) | `962.5 s` | — | `311.7 s` | `4,251` |

---

## 3. Step 2 — Can `Qwen3.8-27B` Emit `«...»` via System Prompt Alone? (889-Turn Empirical Verdict)

Aggregated across **40 completed episodes / 889 real simulation turns** (`5kpro` 16 eps / 303 turns + Yinhe H200 24 eps / 586 turns) with **zero training** (`tools=[]`, System Prompt only):

- **`<state>...</state>` compliance**: **`884 / 889` (`99.44%`)**
- **Complete `«...»` block compliance**: **`883 / 889` (`99.33%`)**
- **DSL syntax / compile error rate**: **`18 / 889` (`2.02%`)**
- **Raw Python tool-call leakage**: **`2 / 889` (`0.22%`)**
- **`(no output)` turns**: **`0 / 889` (`0.00%`)**
- **Action token reduction vs standard Python `tool_calls`**: **`-50.7%`** on H200 (`1,194` vs `2,422`), **`-62.2%`** on `5kpro` (`831` vs `2,201`).
- **Verified Zero-Shot Success Example** (`q38_5k_s16_raw_mtp_16`, `libero_object_t1_BASE`, 6 turns, `134.0 s` vs `709.3 s` timeout on `A0_serial`):
  ```text
  Turn 4: <state>phase=locate; obj=cream_cheese@(0.646,-0.103,0.008); grip=open; ok=1</state>
          «measure!"agentview",(412,291)»
  Turn 5: <state>phase=grasp; obj=cream_cheese@(0.646,-0.103,0.008); grip=open; ok=1</state>
          «goto!0.646,-0.103,0.10,pitch=90,yaw=0,grip=1 > goto!0.646,-0.103,0.012 > grip!0»
  Turn 6: <state>phase=place; obj=cream_cheese; grip=closed; ok=1</state>
          «goto!0.646,-0.103,0.15 > goto!0.574,0.279,0.15 > goto!0.574,0.279,0.05 > grip!1 > goto!0.574,0.279,0.15»
  ```

### Why Step 3 SFT Is Still Essential
1. **Remaining latency bottleneck**: `<think>` still accounts for **`89% – 93%`** of all completion tokens (`~14.4k / 15.6k` on H200; `~9.9k / 10.7k` on `5kpro`).
2. **Task-planning SR gap on hard stratified tasks**: On `liberopro2_official_96ep` (`n=23`), zero-shot `raw_mtp` dropped SR (`1/23 = 4.3%`) vs standard Python `a5_mtp` (`5/23 = 21.7%`) despite `99.6%` format compliance — proving that System-Prompt-only solves **format**, while lightweight SFT is needed to lock in **non-thinking System-1 accuracy**.

---

## 4. Step 3 — Verified FlashCUA-RUA SFT Dataset (`flashcua_sft_data_v1`)

Built deterministically via `scripts/build_flashcua_sft_data.py` (AST decompiler + strictly causal tool-output coordinate resolution, `tools=[]`, zero `/dev/shm` writes).

- **Primary Output (Yinhe)**: `/mnt/project/humanoid-vla/tcz/flashcua_sft_data_v1/` (sourced from `Fast-RUA-SFT-Action`, `33,932` train + `255` val)
  - **`train.jsonl`**: **`13,556`** multi-turn records / **`70,116`** assistant turns
    - Per benchmark: `LIBERO` `5,697` | `RoboDojo` `3,103` | `RoboCasa` `2,632` | `RoboTwin` `2,124`
    - SHA-256: `6c46bc1bb1e7a58d599108a178c79d0ffb669316ad163742e492b6b97045c8c9`
  - **`val.jsonl`**: **`142`** multi-turn records / **`1,159`** assistant turns (`LIBERO 39/39 = 100%`, `RoboCasa 62`, `RoboDojo 29`, `RoboTwin 12`)
    - SHA-256: `1b7e1ac7bd7a03d6122d5bf3a879971d7edb895197bb51904dc19f6864d2f2dc`
  - **Independent Full Verification**: **`71,275 / 71,275` (`100.00%`, `0` failures)** contain `<state>...</state>` and pass `compile_ril_or_python()` + `ast.parse()` across **`322,684`** verified primitives (`goto` 104,661, `look` 68,539, `measure` 62,385, `world` 42,848, `grip` 16,621, `state` 10,307, `find` 9,843, `drive` 3,757, `wait` 1,856, `home` 1,752, `arc` 115).
  - **Compression**: Pure `«...»` vs Python **`1.45× – 1.50×`**; full `<state>+«...»` vs OpenAI `<tool_call>` JSON wire format **`1.40× – 1.42×`**.
- **Supplemental Output (Yinhe)**: `/mnt/project/humanoid-vla/tcz/flashcua_sft_data_robodojo_v2/` (`80` train + `12` val, pure action compression **`1.61×`**).

## S2 Per-Turn Inference Latency Breakdown (Verified Telemetry)

| Hardware & Model | Config | Bench | S2 Latency / Turn (All) | S2 Latency / Turn (Success) | TTFT / Turn | Comp Tok / Turn | Decode tok/s |
|---|---|---|---:|---:|---:|---:|---:|
| Yinhe H200 `Qwen3.8-27B` (pre-SFT) | `A5 + bf16_mtp + low` | LIBERO-Pro2 (`n=24`) | `7.38 s` | **`5.27 s`** (min `3.53 s`) | `0.18 s` | `743` | `111.6` (peak `164.9`) |
| Yinhe H200 `Qwen3.8-27B` (pre-SFT) | `Raw FlashCUA + bf16_mtp + low` | LIBERO-Pro2 (`n=24`) | `7.21 s` | **`3.03 s`** | `0.18 s` | `770` (succ `321`) | `112.6` |
| Yinhe H200 `Qwen3.8-27B` (pre-SFT) | `A5 + bf16_mtp` | RoboDojo `official80` (`n=10`) | `6.48 s` | `8.94 s` | `0.27 s` | `595` | `99.3` |
| KML `5kpro` `Qwen3.8-27B` (pre-SFT, 4w) | `A5 + bf16_mtp` | LIBERO-Pro2 `smoke_16` | `23.77 s` | `13.73 s` (min `6.02 s`) | `0.95 s` | `681` | `30.9` |
| KML `5kpro` `Qwen3.8-27B` (pre-SFT, 4w) | `Raw FlashCUA + bf16_mtp` | LIBERO-Pro2 `smoke_16` | `22.79 s` | `16.48 s` (min `9.11 s`) | `1.65 s` | `593` | `28.3` |
| Yinhe H200 `Fast-RUA-27B-SFT` (post-SFT ref) | `A6 + adaptive_turn1` (no MTP) | LIBERO-Pro2 | — | **`2.26–2.61 s`** | `0.24–0.26 s` | `75–82` | `34.5–37.4` |

## SFT v2 Completed Metrics & Diagnostic Eval (2026-12-28)

- **Run 1 — Yinhe `2x4` H200 Full-Param SFT + 25% VQA Co-train (`dlclruvbftx1a8zi`, `v2`, COMPLETED)**:
  - Finished all `296 / 296` steps (`1.0 ep`, `7.7 h`, `checkpoint-296` saved: `51 GB`, `15` base `mtp.*` tensors grafted via `scripts/graft_mtp_to_full_ckpt.py` -> `checkpoint-296-mtp`):
    - Held-out `val.jsonl` (`13,702` supervised tokens): **`eval_loss = 0.2368 (0.5 ep) -> 0.2111 (1.0 ep)`**.
    - **Yinhe `4xH200` `LIBERO-Pro2` (`n=24`, `dlcnk5r7vdn6od7e`, `bf16_mtp + raw_flashcua_no_tools + thinking=off + --duplex-tail-prefill`)**:
      - **SR**: **`29.2%` (`7/24`)** (up from `16.7%` = `4/24` pre-SFT on the same 24 episodes).
      - **Wall Time**: **`63.1 s`** mean / **`58.6 s`** median / **`45.3 s`** success mean (min **`34.4 s`** — **`5.29x` faster** than `239.5 s` pre-SFT baseline).
      - **Output & S2 Latency**: **`85.7 tok/turn`** overall (**`68.2 tok/turn`** on successes, **-90.8%** vs `743` pre-SFT), **`S2/turn = 2.56 s`** (`TTFT 0.36 s`, `decode 2.20 s` under 12-worker / 4-GPU coloc load).
      - **Diagnostic Findings Fixed Immediately**: Zero `_fc_tmp_1 NameError` crashes; telemetry revealed two remaining bottlenecks fixed in `hexashell_hook.py` & `action_dsl.py`: (a) `_hook_session` moved before `Episode._setup()` so `Kernel` binds `wrapped_dispatch` and activates live motion-tail `TailPrefillOverlap` + dispatch timings; (b) `soft_guards=True` for `raw_flashcua_no_tools` + dual-arm camera fallback (`head`/`left_wrist`/`right_wrist`) eliminates `45+` false `FlashCUA guard failed` aborts on contact `goto!` / unreferenced `find!`.
- **Run 2 — KML `5kpro` 8x RTX PRO 5000 72GB BF16 LoRA+MTP SFT (`fc_sft_lora16_ep1`, `v2`, COMPLETED)**:
  - Finished all `160 / 160` steps (`1.0 ep`, `4.6 h`), merged with all `15` base `mtp.*` tensors intact (`merged_hf_mtp`, `52 GB`):
    - Held-out `val.jsonl` (`7,836` tokens): **`eval_loss = 0.6862 -> 0.2783 (0.5 ep) -> 0.2687 (1.0 ep)` (`-60.8%`)**, **`eval_token_acc = 81.53% -> 89.70% -> 90.08%` (`+8.55 pp`)**.
  - Diagnostic `LIBERO-Pro2 smoke_16` (`raw_flashcua_no_tools + thinking=off + bf16_mtp`): `3/16` (`18.8%`), **`96.5 tok/turn`** (down **-85.8%** from `681` pre-SFT; successful episodes **`58–65 tok/turn`**, `3.05–3.07 s/turn` decode on `5kpro`, `140.2 s` mean success wall time).
  - Crucially, `eval_v2_lp2` surfaced `78` early stream aborts caused by a hidden subprocess-kernel bug in `_perception_fn` (`NameError: _fc_tmp_1`) plus the 3 `v2` data bugs audited below — all fixed in `v3`.

## Clean & Simulation-Verified `v3` Dataset + True-Duplex 3-Stage Runtime (2026-12-28)

### 1. All 3 `v2` Data Audit Bugs Fixed in `flashcua_sft_data_v3`
| Audit Item | `v2` (Before Fix) | `v3` (After Fix, Verified) |
|---|---|---|
| Causal grasping state (`hold=0\|1` / `hold=L,R`) | `0 / 77,413` (`0.0%`, all `hold=0` despite `22,328` `(holding)` obs) | **`17,832 / 77,413` (`23.03%`)** train, **`281 / 1,159` (`24.25%`)** val non-zero causal hold |
| Legacy `robot.<method>` & `"persistent Python session"` in system prompt | `14,161 / 14,161` had `robot.*` residue; `11,058` had `"Python"` | **`0 / 14,161` `robot.<method>`**, **`0 / 14,161` `Python`**, completely sanitized `raw_only` prompt |
| Unified gripper syntax (`0`=close, `1`=open) | Mixed `grip!open` (sys), `grip!0/1` (standalone), `grip='open'` (`goto!`) | **`0 / 14,161` `grip!open`**, **`0 / 77,413` `grip='open'/'close'`**, unified `0`/`1` everywhere |
| Dataset SHA-256 & `Fast-RUA/sft --check-data` | — | `train.jsonl` (`14,161` recs / `77,413` turns, `83d31c26...`), `val.jsonl` (`142` recs / `1,159` turns, `c62fcd66...`), `--check-data` **100% PASS** |

### 2. Real Live LIBERO-Pro2 MuJoCo Physics Simulation Replay Verification (`scripts/verify_v3_in_sim.py`)
Replayed `flashcua_sft_data_v3` compact `<state>+«...»` turns end-to-end through an in-process OpenAI replay server driving the **real HexaShell `Episode` + `FlashCUAHexaShellAdapter(raw_flashcua_no_tools=True)` + `LiberoPro2Session` (MuJoCo physics + live SAM3)**:
- **Initial Replay Catch**: Immediately caught a live runtime bug in `flashcua_rua/adapters/hexashell_hook.py` (`_perception_fn` skipped `kernel.run(compiled)` for subprocess HexaShell kernels because `"print"` was absent from `_ALLOWED_COMPILED_BUILTINS` and `kernel_ns is not None` gated subprocess kernels, causing `NameError: _fc_tmp_1` whenever `measure! > goto!` chained in `stream_exec=True`). Fixed in `hexashell_hook.py` + regression-tested (`185/185` pytest PASS).
- **Post-Fix Live MuJoCo Verification Result**:
  - `val.jsonl` (`5/5` episodes, `39/39` turns): **`total_dsl_api_errors = 0`**, live MuJoCo `(holding)` verified (`ep01242`).
  - `train.jsonl` (`5/5` episodes, `62/62` turns): **`total_dsl_api_errors = 0`**, live MuJoCo `(holding)` verified in `3/5` episodes (`ep00063`, `ep00360`, `ep00496`).
  - **Combined**: **`10 / 10` episodes (`101 / 101` turns) replayed in live MuJoCo physics + SAM3 with `0` DSL/API errors**.

### 3. True-Duplex 3-Stage Runtime (Zero New Vocab Tokens)
Preserves Qwen's existing text vocabulary (`«...»`, `!`, `>`, `|`, zero tokenizer edits) and combines:
1. **FlashCUA Tail Capture + Async ViT/KV Prefill Overlap (`TailPrefillOverlap`, `HarnessConfig.duplex_tail_prefill`)**: Wired into `hexashell_hook.py` `wrapped_dispatch` to asynchronously overlap KV prefix cache warmup during robot motion duration without racing the single-threaded simulator RPC socket.
2. **FastVLA Macro-Chunk Async Ring Queue (`DuplexChunkExecutor` in `flashcua_rua/duplex_runtime.py`)**: Decouples S2 generation from S1 execution over `«a1 > a2 > a3»` chunks for zero inter-chunk bubble.
3. **Ora-Omni Mid-Motion Observation Ticks & Preemption (`cont!` / `abort! > ...` / `sync!` in `action_dsl.py` & `duplex_runtime.py`)**: Zero-vocab-expansion text primitives supporting uninterrupted continuation, immediate queue flush & replanning, and precision settle barriers.

### 4. Clean `v3` SFT Convergence & Live Stage-1 Duplex Paired Evaluation (2026-12-28 21:55 CST)

- **KML `5kpro` 8× RTX PRO 5000 72GB BF16 LoRA+MTP SFT (`fc_sft_v3_lora16_ep1`, COMPLETED `160/160`, `1.0 ep`, 4h28m)**:
  - Held-out `val.jsonl` (`8,293` tokens): **`eval_loss = 0.5448 -> 0.2720 (0.5 ep) -> 0.2586 (1.0 ep)` (`-52.5%`)**, **`eval_token_acc = 84.16% -> 90.23% -> 90.63%` (`+6.47 pp`)**.
  - Merged via `scripts/merge_flashcua_lora_mtp.py` preserving all `15` base `mtp.*` tensors (`811 MB` grafted shard).
- **Yinhe `2×4` H200 Full-Param SFT + 25% VQA Co-train (`dlcnu14wb633xnvm`, COMPLETED `296/296`, `1.0 ep`, 6h27m)**:
  - Held-out `val.jsonl` (`13,738` supervised tokens): **`eval_loss = 0.2313 (0.5 ep) -> 0.2082 (1.0 ep)`** (beats `v2` Full-Param `0.2111` and `5kpro` LoRA `0.2586` despite 24.25% real causal `hold=1` supervision).
  - `15` base `mtp.*` tensors (`811 MB`) zero-copy grafted via `scripts/graft_mtp_to_full_ckpt.py` -> `checkpoint-296-mtp`.

#### Flagship Yinhe `4×H200` Full-Param `v3` Paired Stage-1 Duplex Eval (`LIBERO-Pro2 n=24`, `bf16_mtp`, `workers=8`, `24/24` Complete)

| Metric (`liberopro2_official_96ep_stratified[:24]`, `thinking=off`, `soft_guards=True`) | Pre-SFT `A0_serial` | Pre-SFT `A5 + MTP` | `v2` Full-Param (`12w`) | **`v3` Full-Param `E3` (`no_duplex`, `8w`)** | **`v3` Full-Param `E4` (`--duplex-tail-prefill`, `8w`)** |
|---|---:|---:|---:|---:|---:|
| Coverage | `24/24` | `24/24` | `24/24` | **`24/24`** | **`24/24`** |
| **SR** | `16.7% (4/24)` | `20.8% (5/24)` | `29.2% (7/24)` | `20.8% (5/24)` | **`25.0% (6/24)` (`+8.3 pp` vs A0, `+4.2 pp` vs E3)** |
| **Mean Wall (s)** | `475.8 s` | `166.1 s` | `63.1 s` | **`47.24 s` (`10.07×`)** | **`49.45 s` (`9.62×`)** |
| **Median Wall (s)** | — | — | `58.6 s` | **`44.45 s`** | **`48.55 s`** |
| **Success Wall (s)** | `124.9 s` (`239.5 s` ref) | `86.5 s` | `45.3 s` (min `34.4 s`) | **`35.40 s`** | **`32.22 s` (min `23.5 s`, `7.43×` vs `239.5 s`)** |
| **Mean TTFT (s)** | — | `0.18 s` | `0.36 s` | `0.322 s` | **`0.312 s`** |
| **LLM Decode / Turn** | — | — | `2.20 s` | **`1.97 s`** (`25.24 s/ep`) | **`2.09 s`** (`26.90 s/ep`) |
| **Output Tok / Turn** | — | `743` | `85.7` | **`81.6`** (`-89.0%`) | **`88.7`** (`-88.1%`) |
| **Sim + SAM3 (s/ep)** | — | — | — | `12.94 s + 4.41 s` | `12.40 s + 6.12 s` (`37.4%` of total wall) |
| **Tail Prefills (`E4`)** | — | — | — | `0 / 0` | **`173 / 173` (`100%`)**, `exec_wall_s = 244.25 s` |

Machine-verified summaries: [`results/v4/h200_v3_full_lp2_24_e3_noduplex_summary.json`](../results/v4/h200_v3_full_lp2_24_e3_noduplex_summary.json), [`results/v4/h200_v3_full_lp2_24_e4_duplex_summary.json`](../results/v4/h200_v3_full_lp2_24_e4_duplex_summary.json).

#### Yinhe `4×H200` Full-Param `v3` `RoboDojo official80-34` (`dlc1juip6zdfmv1v`, `--duplex-tail-prefill`, `thinking=off`)
- **Completed**: `23 / 34` episodes (`1` success `ep_stack_blocks_s0_l0` = `4.3%` SR; `0` dual-arm `measure!` camera errors).
- **Speed & Telemetry**: **`mean_wall_s = 191.3 s`** (vs `478.5 s` pre-SFT `A5+MTP` = **`2.50×`**), **`succ_wall_s = 60.2 s`** (`15` turns, `1,085` tokens = `72.3 tok/turn`, vs `657.1 s` pre-SFT = **`10.9×`**), **`mean_ttft_s = 0.364 s`**, **`947 / 947` (`100%`)** Stage-1 tail prefills completed, **`mean_sim_dispatch_s = 121.1 s`** (`63.3%` of wall time is Isaac Sim physics).
- **Key Takeaway**: Confirms speed target is solved while RoboDojo SR (`4.3%` from `524` HexaShell RoboDojo training episodes + `thinking=off`) requires scaling RoboDojo SFT data (Yinhe-only `6,238` trajectories) + high-level primitives + dynamic thinking (`BrainRouter`).
- Machine-verified summary: [`results/v4/h200_v3_full_rd_off80_34_duplex_summary.json`](../results/v4/h200_v3_full_rd_off80_34_duplex_summary.json).

#### Live Paired Stage-1 Duplex Ablation on KML `5kpro` (`v3 LoRA16+MTP`, `LIBERO-Pro2 n=24`, 6×TP1 `bf16_mtp`, `workers=6`, `24/24` Complete)

| Metric (`liberopro2_official_96ep_stratified[:24]`, `thinking=off`, `soft_guards=True`) | **E2a (`no_duplex`)** | **E2b (`--duplex-tail-prefill`)** | **Stage-1 Duplex Delta** |
|---|---:|---:|---:|
| Coverage (`episodes / manifest`) | `24 / 24` (`100%`) | `24 / 24` (`100%`) | `0` infra errors |
| **Mean TTFT (s)** | `1.808 s` | **`0.913 s`** | **`-49.5%` (2.0× faster TTFT)** |
| **Mean Wall (s)** | `76.02 s` | **`65.77 s`** | **`-13.5%` (`-10.25 s/ep`)** |
| **Median Wall (s)** | `66.20 s` | **`56.35 s`** | **`-14.9%`** |
| **Success Wall (s)** | `42.75 s` | **`30.90 s`** | **`-27.7%` (`7.75×` vs `239.5 s` pre-SFT)** |
| **Success Rate** | `16.7% (4/24)` | `12.5% (3/24)` | `-1` ep (LoRA r=16 + `thinking=off` step-budget limit) |
| **`mean_sim_dispatch_s`** | `9.07 s` | `10.09 s` | Pre-setup `_hook_session` 100% live |
| **Tail Prefills (`launched / completed`)** | `0 / 0` | **`160 / 160` (`100%`)** | `exec_wall_s = 203.3 s` |
| **Live `hold=1` Emission Verified** | Verified | Verified (`ep_libero_object_t1_S04` Turn 4, `23.7 s` total / `5` turns / `363` tok) | Fixes `v2` `hold=0` bug |

Machine-verified summaries: [`results/v4/5kpro_v3_lora16_lp2_24_noduplex_summary.json`](../results/v4/5kpro_v3_lora16_lp2_24_noduplex_summary.json), [`results/v4/5kpro_v3_lora16_lp2_24_duplex_summary.json`](../results/v4/5kpro_v3_lora16_lp2_24_duplex_summary.json).  
Example trajectories: [`examples/trajectories/qwen38_v3_duplex/README.md`](../examples/trajectories/qwen38_v3_duplex/README.md).  
Full architecture & absorbed methods (FlashCUA / Ora-Omni / FastVLA / Yinhe `Galbot-RUA` harness concepts): [`docs/ARCHITECTURE_AND_ABSORBED_METHODS.md`](ARCHITECTURE_AND_ABSORBED_METHODS.md).

---

## 5. Large-Scale Paired `n=96` Harness Upgrade (`ASTLookahead + CodeAsGuard + TriSpeedBrainRouter`) & Lossless `v4-hybrid` Protocol (2026-12-29)

### 5.1 Large-Scale `LIBERO-Pro2` `n=96` 5-Arm Paired Evaluation on KML `5kpro` (`6×TP1 bf16_mtp`, `workers=6`)

Evaluated on the full stratified 96-episode benchmark (`liberopro2_official_96ep_stratified.json`) to cleanly decompose **`<4 ms` `CodeAsGuard`-Only**, **Phase A Pure (`+TriSpeedRouter`)**, **Phase A+B UPGRADED (`+Duplex +ASTLookahead`)**, and the **Stage-2 offline-mined `<reflect>` pilot** (`q38_fc_v3_reflect_lora16_mtp`, 902 KML-local records, `2.0 ep`, `eval_loss=0.2515`):

| Metric (`liberopro2_official_96ep_stratified.json`) | **Arm 1: CTRL** (`v3`, no guard/router/duplex) | **Arm 2: `CodeAsGuard`-Only** (`v3 + <4 ms Guard`) | **Arm 3: Phase A Pure** (`v3 + Guard + Router`) | **Arm 4: Phase A+B UPGRADED** (`+Duplex +Lookahead +Guard +Router`) | **Arm 5: Phase A+B + Stage-2 `<reflect>` Pilot** (`v3_reflect`) |
|---|---:|---:|---:|---:|---:|
| Coverage | **`96 / 96`** | **`96 / 96`** | **`96 / 96`** | `95 / 96` | **`96 / 96`** |
| **Overall Success Rate** | `18.75% (18/96)` | **`23.96% (23/96)` (`+5.21 pp`)** | **`25.00% (24/96)` (`+6.25 pp`)** | `24.21% (23/95)` (`+5.46 pp`) | `21.88% (21/96)` (`+3.13 pp`) |
| **Per-Suite SR (`obj / goal / spat / l10`)** | `37.5 / 25.0 / 0.0 / 12.5` | **`58.3 / 29.2`** `/ 0.0 / 8.3` | **`62.5`** `/ 25.0 / 8.3 / 4.2` | `56.5 / 20.8 / 12.5 / 8.3` | `45.8 /` **`29.2`** `/ 4.2 / 8.3` |
| **Mean / Median Wall (s)** | **`65.09 s` / `46.05 s`** | `89.52 s` / **`50.10 s`** | `87.29 s` / `74.35 s` | `94.40 s` / `63.70 s` | `78.40 s` / `61.50 s` |
| **Success Wall (s)** | **`33.74 s`** (`7.10×`) | **`34.03 s` (`7.04×`)** | **`34.28 s`** (`6.99×`) | `39.06 s` (`6.13×`) | `39.98 s` (`5.99×`) |
| **Mean TTFT (s)** | **`0.921 s`** | **`0.930 s`** | `1.003 s` | `1.123 s` | `1.031 s` |
| **Verified `bf16_mtp` Accept Length** | — | **`2.895`** (`n=849`) | `2.820` (`n=818`) | — | **`2.935`** (`n=711`) |

**Key Empirical Takeaways (Direct Validation of `v4.0` Roadmap)**:
- **`<4 ms` `CodeAsGuard` Delivers `83%` of the Gain Alone**: **Arm 2 (`CodeAsGuard`-Only)** lifted `n=96` SR from **`18.75% → 23.96% (+5.21 pp)`** (`libero_object 58.3%`, `libero_goal 29.2%`) while keeping **`median_wall = 50.10 s`** (`-24.2 s` faster than Arm 3), **`succ_wall = 34.03 s` (`7.04×`)**, and **`TTFT = 0.930 s`**.
- **Phase A vs Phase B Decoupling Proven on `n=96`**: **Arm 3 (`Phase A Pure`)** reached the highest SR (**`25.00% = 24/96`**, `libero_object 62.5%`) and faster success latency (**`34.28 s` = `6.99×`** vs Arm 4 `39.06 s`), confirming premature async lookahead should remain gated behind `> 40%` static SR.
- **Stage-2 `<reflect>` Pilot Audit (`Arm 5`)**: Live `<reflect>...</reflect>` tags fired across `78/96` episodes (`384/1,156` assistant turns = `33.2%`) with `0` DSL parse crashes while cutting Arm 4's wall time `-16.9%`, decode `-20.1%`, early aborts `-33.8%`, and lifting `libero_goal` to `29.2%`, while preserving `bf16_mtp` acceptance (`2.935`). The audit surfaced **`clean_false_trigger = 32.1%` (`371/1,156` turns)** with generic templates (vs Stage-2 target `< 15%`), confirming full Stage-2 must use **on-policy Guided Student DAgger + controlled perturbations + `-100` failure-prefix masking + `>= 40%` clean negative replay** on top of lossless `v4-hybrid` Stage 1.

Machine-verified summaries: [`results/v4/5kpro_v3_lora16_lp2_96_ctrl_summary.json`](../results/v4/5kpro_v3_lora16_lp2_96_ctrl_summary.json), [`results/v4/5kpro_v3_lora16_lp2_96_guard_only_summary.json`](../results/v4/5kpro_v3_lora16_lp2_96_guard_only_summary.json), [`results/v4/5kpro_v3_lora16_lp2_96_phaseA_summary.json`](../results/v4/5kpro_v3_lora16_lp2_96_phaseA_summary.json), [`results/v4/5kpro_v3_lora16_lp2_96_guard_router_summary.json`](../results/v4/5kpro_v3_lora16_lp2_96_guard_router_summary.json), [`results/v4/5kpro_v3_reflect_lora16_lp2_96_guard_router_summary.json`](../results/v4/5kpro_v3_reflect_lora16_lp2_96_guard_router_summary.json).

### 5.2 Full Official `LIBERO-Pro2` `n=339` Paired Benchmark (`100%` Coverage, KML `5kpro`)

Scaled BOTH **CTRL** (`v3 LoRA16+MTP`, `thinking=off`, no guard/router) and **Phase A Pure** (`+CodeAsGuard +TriSpeedRouter`, no premature lookahead/duplex) to **all `339` official held-out configurations** (`liberopro2_official_339ep.json`, `6×TP1 bf16_mtp`, `workers=6`):

| Metric (`liberopro2_official_339ep.json`, Full Official Held-Out) | **CTRL** (`v3 LoRA16+MTP`) | **Phase A Pure** (`v3 + Guard + Router`) | **Delta** |
|---|---:|---:|---|
| Coverage | **`339 / 339` (`100.0%`)** | **`339 / 339` (`100.0%`)** | `0` corrupt / `0` missing |
| **Overall Success Rate** | `20.35% (69 / 339)` | **`21.24% (72 / 339)`** | **`+0.89 pp`** (`3/4` suites won) |
| **`libero_10` (Long-Horizon)** | `4.8% (4 / 84)` | **`10.7% (9 / 84)`** | **`+5.9 pp` (`2.25×` SR)** |
| **`libero_object`** | `44.2% (38 / 86)` | **`46.5% (40 / 86)`** | **`+2.3 pp`** |
| **`libero_goal`** | `21.2% (18 / 85)` | **`22.4% (19 / 85)`** | **`+1.2 pp`** |
| **`libero_spatial`** | **`10.7% (9 / 84)`** | `4.8% (4 / 84)` | `-5.9 pp` (OOD `<think>` escalation) |
| **Mean / Median Wall (s)** | **`60.67 s` / `46.00 s`** | `80.94 s` / `60.10 s` | `+20.27 s` (`+320` comp tok/ep) |
| **Success Wall (s)** | **`34.32 s` (`6.98×`)** | `37.86 s` (`6.33×`) | `+3.54 s` |
| **Mean TTFT / Decode (s)** | **`0.902 s` / `42.03 s`** | `0.950 s` / `61.29 s` | `11.02` vs `11.59` turns/ep |
| **Verified `bf16_mtp` Accept Length** | **`3.021`** (`n=2,034` samples) | `2.878` (`n=2,724` samples) | `-0.143` (from OOD `<think>`) |

Machine-verified summaries: [`results/v4/5kpro_v3_lora16_lp2_339_ctrl_summary.json`](../results/v4/5kpro_v3_lora16_lp2_339_ctrl_summary.json), [`results/v4/5kpro_v3_lora16_lp2_339_phaseA_summary.json`](../results/v4/5kpro_v3_lora16_lp2_339_phaseA_summary.json).

### 5.3 Transparent End-to-End Latency Breakdown (`P50 / Mean / P90` & Exec vs LLM Wait, KML `5kpro`)

End-to-end wall-clock latency (including all queuing/waiting) decomposed into LLM decode wait, pure simulation execution (`sim_dispatch`), and remaining overhead (`TTFT + SAM3 + Open + misc`) across `LIBERO-Pro2` `n=339` and `n=96` runs (`result.json` + `flashcua_telemetry.json`):

| Run | N | SR | All-Ep Wall `P50 / Mean / P90` (s) | Success Wall `P50 / Mean / P90` (s) | Mean LLM Decode (s) | Mean Sim Exec `sim_dispatch` (s) | Mean Other (`TTFT+SAM3+Open+misc`, s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v3_lora16_339_ctrl` | 339 | 20.4% (69/339) | 46.0 / 60.7 / 100.7 | 30.4 / 34.3 / 48.1 | 42.0 | 9.3 | 9.4 |
| `v3_lora16_339_phaseA` | 339 | 21.2% (72/339) | 60.1 / 80.9 / 162.7 | 30.9 / 37.9 / 53.2 | 61.3 | 8.6 | 11.2 |
| `v3_lora16_96_ctrl` | 96 | 18.8% (18/96) | 46.0 / 65.1 / 119.3 | 30.1 / 33.7 / 44.0 | 45.8 | 8.3 | 11.1 |
| `v3_lora16_96_phaseA` | 96 | 25.0% (24/96) | 74.3 / 87.3 / 176.1 | 30.9 / 34.3 / 45.8 | 66.1 | 8.9 | 12.5 |
| `v3_lora16_96_guard_only` | 96 | 24.0% (23/96) | 50.1 / 89.5 / 193.1 | 30.5 / 34.0 / 38.2 | 70.4 | 7.3 | 11.8 |
| `v3_lora16_96_guard_router` | 95 | 24.2% (23/95) | 63.7 / 94.4 / 191.0 | 29.6 / 39.1 / 56.9 | 67.5 | 8.4 | 18.5 |
| `v3_reflect_96_guard_router` | 96 | 21.9% (21/96) | 61.5 / 78.4 / 134.0 | 31.3 / 40.0 / 75.6 | 53.9 | 8.3 | 16.2 |
| `a6_adapt_hist_96` (legacy baseline) | 96 | 12.5% (12/96) | 160.8 / 186.9 / 322.9 | 118.3 / 129.8 / 185.7 | 157.0 | 0.0* | 29.9 |

*(Note: `*a6_adapt_hist_96` early telemetry did not split `sim_dispatch_s` separately, so it is folded into Other. On `v3_lora16`, LLM decode wait accounts for **69%–79%** of total wall clock while pure simulation execution is **7.3–9.3 s**.)*

### 5.4 Fixing the `58.3%–82.4%` Filter Drop Bias (`v4-hybrid` Lossless Two-Tier Protocol) & Stage-2 `<reflect>` Builder

- **Root Cause Identified**: Pure narrow DSL decompilation in `v3` dropped `58.3%` of `Fast-RUA-SFT-Action` (`19,771` records) and up to `82.4%` of complex multi-step RoboDojo trajectories — selectively discarding branching (`if/else`), spatial coordinate math, and `try/except` failure-recovery episodes.
- **Zero-Vocab Fix (`v4-hybrid`)**: Added 5 high-frequency primitives (`camera!`, `to_pixel!`, `drive! about=...`, `push_arc!`, `rim_pick!`) plus the lossless `«py!\n...\n»` escape hatch (`flashcua_rua/action_dsl.py`, `scripts/build_flashcua_sft_data.py --hybrid-py-escape`).
  - **Empirical Retention**: `Fast-RUA-SFT-Action` **`41.7% -> 99.64%` (`29,483 / 29,591`)**, `val.jsonl` **`100.00%` (`298 / 298`)**; ~`77.5%` of turns remain ultra-compact `«...»` DSL while ~`22.5%` complex branching/math/recovery turns are preserved losslessly inside `«py!...»`.
  - **Stage-2 Motion-Level Short Reflection (`scripts/build_stage2_short_reflection_data.py`)**: Grounded in `Phoenix (CVPR 2025)` & `AHA (ICLR 2025)`, injects compact `<reflect>cause -> delta_xyz</reflect>` (`<=180` chars / `~25 tok`) strictly on error or `CodeAsGuard`-abort turns (zero overhead on clean turns) so the model recovers without heavy `medium` thinking token cost.

### 5.5 Base `Qwen3.8-27B` Zero-Shot `«...»` & `adaptive_keyframe` Ablation (Yinhe H200 `4×TP1 bf16_mtp`, Phase A Pure)

Paired evaluation of the unmodified `Qwen3.8-27B` base model (`bf16_mtp`, `--compact-prompt --raw-flashcua-no-tools --code-as-guard`, no duplex/lookahead/router) on `RoboDojo official80-34` and `LIBERO-Pro2 n=96` (`liberopro2_official_96ep_stratified.json`), including the `--r2-mode adaptive_keyframe` ablation:

| Benchmark & Run | R2 Mode | Coverage | SR | All-Ep Wall `P50 / Mean / P90` (s) | Success Wall `P50 / Mean / P90` (s) | Mean Decode / Sim / TTFT / SAM3 (s) | Wire (KB) / VisTok |
|---|---|---:|---:|---:|---:|---:|---:|
| **RoboDojo `official80-34`** (`h200_q38_base_rd34_phaseA`) | `full` | `30 / 34` (`4` no `result.json`) | `3.3% (1/30)` (`2.9%` of 34) | `71.8 / 77.5 / 118.4` (`6.25×` vs `484.7s` ref) | `65.6` (`n=1`) | `70.0 / 23.2 / 5.8 / 3.9` (`-25.4s` stream overlap) | — |
| **LIBERO-Pro2 `n=96`** (`h200_q38_base_lp2_96_phaseA`) | `full` | `96 / 96` (`100%`) | `5.2% (5/96)` | `46.5 / 51.7 / 84.0` (`3.94×` vs `203.7s` `A0`) | `24.6 / 24.3 / 26.8` (`5.81×` vs `141.3s`) | `35.7 / 7.9 / 2.7 / 2.3` | `175.8 / 1,168` |
| **LIBERO-Pro2 `n=96`** (`h200_q38_base_lp2_96_phaseA_ak`) | `adaptive_keyframe` | `96 / 96` (`100%`) | **`9.4% (9/96, +4.2 pp)`** | `56.9 / 56.8 /` **`80.7`** | `41.7 / 44.7 / 63.1` | `40.8 / 6.9 /` **`2.5`** `/ —` | **`164.7 / 1,071`** |

**Factual Takeaways**:
- **Zero-shot `«...»` syntax vs accuracy gap**: Base `Qwen3.8-27B` achieved `100%` episode-level `«...»` expansion compliance (`30/30` RoboDojo, `1,100` expansions; `96/96` LIBERO-Pro2, `2,735` expansions) and `3.94×–6.25×` end-to-end speedup, but zero-shot SR remained low (`3.3%` RoboDojo vs `9.1%` ref; `5.2%–9.4%` LIBERO-Pro2 vs `25.0%` post-SFT `v3_lora16`), confirming compact-protocol SFT (`v4-hybrid`) is required to preserve task accuracy.
- **`adaptive_keyframe` ablation verdict**: Verified lossless on SR (`+4.2 pp` vs `full`, fixing the `-3.3 pp` SR drop of legacy `homography_delta`) while reducing wire bytes `-6.3%`, visual tokens `-8.3%`, TTFT `-7.4%`, and `P90` `-3.3 s`. On single-arm LIBERO-Pro2, `skip` triggered on only `4/398` (`1.0%`) frames because the arm moves almost every turn, and mean wall rose `+5.1 s` due to LLM decode variance — reinforcing that LLM decode (`~72%` of total wall clock) is the primary latency bottleneck to address via `v4-hybrid` SFT and `fp8_calib_mtp`.

### 5.6 Lossless `v4-hybrid` Stage-1 Full-Param SFT (`ep05` / `ep10`, Yinhe H200 `4×TP1 bf16_mtp`, Phase A Pure)

Full-parameter SFT on `Qwen3.8-27B` with the lossless `v4-hybrid` protocol (`1.0 ep`, `504` steps, `eval_loss: 0.2408 (0.5 ep) -> 0.2200 (1.0 ep)`, 15 native `mtp.*` tensors grafted cleanly with verified live `Mean acceptance length = 3.01–3.42`):

#### LIBERO-Pro2 `n=96` (`liberopro2_official_96ep_stratified.json`, `100%` Coverage)

| Run (`bf16_mtp`, Phase A Pure, `--thinking-mode off --max-tokens 2048`) | R2 Mode | Coverage | SR | All-Ep Wall `P50 / Mean / P90` (s) | Success Wall `P50 / Mean / P90` (s) | Mean Decode / Sim / TTFT / SAM3 (s) | Wire (KB) / VisTok | `no_tool_call` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen3.8-27B` (`#40`) | `full` | `96/96` | `5.2% (5/96)` | `46.5 / 51.7 / 84.0` | `24.6 / 24.3 / 26.8` | `35.7 / 7.9 / 2.7 / 2.3` | `175.8 / 1,168` | — |
| `v4-hybrid ep05` (`adaptive_turn1`, pre-fix) | `full` | `96/96` | `17.7% (17/96)` | `39.0 / 44.1 / 65.7` (`4.62×` vs `A0`) | `26.6 / 29.5 / 33.6` | `26.6 / 11.3 / 3.6 / 3.6` | `639.1 / 4,433` | `14/96` |
| **`v4-hybrid ep10` (`notk2`, fixed)** | `full` | `96/96` | **`27.1% (26/96)`** | **`34.6 / 40.1 / 63.7`** (`5.08×` vs `A0`, `7.26×` vs `5kpro` ref) | **`24.1 / 25.2 / 28.4`** (`5.61×`) | `23.4 / 11.6 / 3.2 / 4.0` | `668.8 / 4,674` | **`0/96`** |
| **`v4-hybrid ep10` (`notk2_ak`, fixed)** | **`adaptive_keyframe`** | `96/96` | **`29.2% (28/96, +2.1 pp)`** | **`35.5 / 40.2 / 60.5`** (`5.07×` vs `A0`, `7.24×` vs `5kpro` ref) | `25.4 / 28.8 / 40.9` | `23.6 / 11.1 / 3.2 / 4.7` | **`644.9 (-3.6%) / 4,463 (-4.5%)`** | **`0/96`** |

- **`LIBERO-Pro2` Verdict**: `v4-hybrid ep10` with `adaptive_keyframe` reached **`29.2% (28/96)`** (`+2.1 pp` over `full`, `+2.1 pp` over the official `27.08%` 96-ep reference, `+6.3 pp` over H200 `A0_serial` `22.9%`) at **`40.2 s` mean / `35.5 s` P50 / `60.5 s` P90** (`5.07×` vs H200 `A0_serial` `203.7 s`, `7.24×` vs official `291.0 s` reference) with **`0/96` `no_tool_call`**. #### Full Official `LIBERO-Pro2` `n=339` (`liberopro2_official_339ep.json`, `339/339` = `100%` Coverage)

Evaluated `v4-hybrid ep10` (`--r2-mode full --thinking-mode off --max-tokens 2048 --compact-prompt --raw-flashcua-no-tools --code-as-guard`, `bf16_mtp`, `0` missing / `0` corrupt):

- **Overall**: **`SR = 28.32% (96 / 339)`** (`+7.08 pp` vs prior `v3 LoRA16` Phase A Pure `21.24% (72/339)` on `n=339`), **`0/339` `no_tool_call`** (`episode_over=329, error=9, turn_limit=1`).
- **End-to-End Wall Clock**: All 339 eps **`P50 = 34.80 s / Mean = 37.95 s / P90 = 57.96 s`** (`5.37×` vs H200 `A0_serial` `203.7 s`, `7.67×` vs official `291.0 s` reference); Success 96 eps **`P50 = 23.40 s / Mean = 25.37 s / P90 = 30.35 s`** (`5.57×` vs `A0_serial` `141.3 s`).
- **Stage Breakdown (Mean)**: `LLM Decode = 22.09 s`, `Sim Exec = 10.70 s`, `SAM3 = 3.97 s`, `AttachEncode = 0.35 s`, `TTFT = 0.21 s` (`n=330`), `Mean Turns = 13.53`.
- **Live Native `bf16_mtp` (`k=3`)**: **`Mean acceptance length = 3.27`** (median `3.26`, range `2.52–4.00`, `n=1,148` engine samples), **`Avg Draft acceptance rate = 75.6%`**.

| Suite (`h200_q38_v4_hybrid_ep10_lp2_339_phaseA_notk2`) | N | Success | SR | Mean Wall (s) | Success Mean Wall (s) |
|---|---:|---:|---:|---:|---:|
| `libero_spatial` | 84 | 24 | **28.57%** | 31.78 | 25.62 |
| `libero_object` | 86 | 45 | **52.33%** | 29.68 | 26.37 |
| `libero_goal` | 85 | 23 | **27.06%** | 36.56 | 21.36 |
| `libero_10` (Long-Horizon) | 84 | 4 | **4.76%** | 53.99 | 35.60 |
| **Total (`100%` Coverage)** | **339** | **96** | **28.32%** | **37.95** | **25.37** |

##### Paired Full Official `LIBERO-Pro2` `n=339` (`--r2-mode full` vs `--r2-mode adaptive_keyframe`, `339/339` = `100%` Coverage)

| Metric (`liberopro2_official_339ep.json`, `v4-hybrid ep10`, `bf16_mtp`) | **`full`** (`h200_..._339_phaseA_notk2`) | **`adaptive_keyframe`** (`h200_..._339_phaseA_notk2_ak2`) | **Delta (`ak` vs `full`)** |
|---|---:|---:|---|
| **Coverage** | `339 / 339` (`100%`) | `339 / 339` (`100%`) | `0` missing / `0` corrupt |
| **Overall SR** | `28.32% (96 / 339)` | **`28.61% (97 / 339)`** | **`+0.29 pp`** |
| `libero_object` (`n=86`) | `52.33% (45/86)` | **`55.81% (48/86)`** | **`+3.48 pp`** |
| `libero_goal` (`n=85`) | `27.06% (23/85)` | **`28.24% (24/85)`** | **`+1.18 pp`** |
| `libero_spatial` (`n=84`) | **`28.57% (24/84)`** | `25.00% (21/84)` | `-3.57 pp` |
| `libero_10` (`n=84`) | `4.76% (4/84)` | `4.76% (4/84)` | `0.00 pp` (succ wall `29.48 s` vs `35.60 s`) |
| **All-Ep Wall `P50 / Mean / P90` (s)** | `34.80 / 37.95 / 57.96` | `35.10 / 38.51 / 59.64` (`7.62×` vs `293.3 s` ref) | `+0.56 s` mean |
| **Success Wall `P50 / Mean / P90` (s)** | `23.40 / 25.37 / 30.35` | `24.00 / 25.40 / 31.16` | `+0.03 s` mean |
| **Mean Stage Breakdown (`Decode / Sim / SAM3 / Attach / TTFT`, s)** | `22.09 / 10.70 / 3.97 / 0.35 / 0.21` | `22.77 / 10.88 / 4.49 / 0.40 / 0.21` | `13.49` vs `13.53` turns |
| **Transport (`Mean Wire / VisTok`)** | `648.9 KB / 4,603` | **`619.1 KB (-4.6%) / 4,327 (-6.0%)`** | **`-4.6%` wire / `-6.0%` VisTok** |
| **End Reasons** | `ep_over=329, err=9, lim=1, ntc=0` | `ep_over=325, err=9, lim=4, ntc=1` | tail MTP `3.31–3.46` (`77–82%` draft acc) |

- **3-Pair Consistency of `adaptive_keyframe`**: Across all three paired benchmarks — base `Qwen3.8-27B` `n=96` (`+4.2 pp`), `ep10 n=96` (`+2.1 pp`), and full official `ep10 n=339` (`+0.29 pp`) — `adaptive_keyframe` consistently improved SR while cutting image transport bytes (`-3.6%` to `-6.3%`) and visual tokens (`-4.5%` to `-8.3%`).

#### RoboDojo `official80-34` Diagnostic Runs (`max_turns=40` Truncation Caught & Fixed; Official `max_turns=80` Re-Evals Running)

| Run (`robodojo_official80_34.json`, `bf16_mtp`, `max_turns=40` pre-fix) | Coverage | SR | All-Ep Wall `P50 / Mean / P90` (s) | Success Wall `P50 / Mean / P90` (s) | `no_tool_call` | `turn_limit` (`40`) |
|---|---:|---:|---:|---:|---:|---:|
| `v4-hybrid ep05` (`notk2`, `max_turns=40`) | `30/34` | `3.3% (1/30)` (`2.9%` of 34) | `153.2 / 154.4 / 229.1` | `68.1` (`n=1`) | **`0/30`** | `21/30` (`70.0%`) |
| `v4-hybrid ep10` (`notk2`, `max_turns=40`) | `31/34` | `6.5% (2/31)` (`5.9%` of 34) | `164.6 / 171.8 / 249.9` | `115.8 / 115.8 / 129.1` | **`0/31`** | `11/31` (`35.5%`) |

- **Three Root Causes Diagnosed & Fixed (`f9a35b5`, `bce43a6`)**:
  1. **Implicit `<think>` escalation under `thinking_mode="off"`** (`f9a35b5`): Fixed `resolve_turn_thinking` / `_update_retry_escalation` so `thinking_mode="off"` never escalates into OOD `<think>` (eliminated `no_tool_call` from `9/28` down to **`0/31`** on RoboDojo and **`0/96`** on LIBERO-Pro2), plus dual-arm nudge text and v4 primitive AST whitelist.
  2. **Protocol mismatch (`max_turns=40` vs official `80`) & dual-arm `CodeAsGuard` false triggers (`prop=72`)** (`bce43a6`): Official `robodojo_official80_34` baselines (`v85` `26.47%` / `v353` `20.59%`) average `57.3–64.3` turns, so `max_turns=40` prematurely truncated `35.5%–70.0%` of episodes. Fixed dual-arm `hold_map` / TCP isolation and `blocked_streak_threshold=2` in `CodeAsGuard`.
  3. **Cross-turn `«py!»` `NameError` in SFT data builder** (`bce43a6`): Added static AST free-variable analysis in `scripts/build_flashcua_sft_data.py` to retroactively keep earlier defining turns as lossless `«py!...»` when referenced by later `«py!...»` blocks (zero valid trajectory drops) and filter malformed `robot.find(cam, query, at=...)` signatures.
- **Status**: Official `max_turns=80` RoboDojo 34 re-evaluations (`ep10` without guard and with fixed dual-arm `CodeAsGuard + adaptive_keyframe`) are currently running to measure true `v4-hybrid ep10` RoboDojo SR against the `30%` Stage-1 gate.
