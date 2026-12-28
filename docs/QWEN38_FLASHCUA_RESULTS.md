# Qwen3.8-27B FlashCUA-RUA Bringup, Zero-Shot Compact Protocol Probe & SFT Dataset Report

Date: 2026-12-28 (CST)  
Model: `Qwen3.8-27B` (`model_type=qwen3_5`, `262144` max context, 15 native `mtp.*` weights with `mtp_num_hidden_layers=1`)  
Test Gate: `289 / 289` `pytest` passed (`tests/test_qwen38_mtp_and_protocol.py` + full suite), `0` A800 GPUs used.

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

## SFT v2 & Live Training Status (2026-12-28 13:25 CST)

- **Dataset (`flashcua_sft_data_v2`)**: `14,161` train turns (`2,594` unique episodes: LIBERO `5,698`, RoboCasa `3,236`, RoboDojo `3,103`, RoboTwin 2.0 `2,124`) + `142` held-out val turns (`19` episodes). Independently verified **100.00%** (`78,572 / 78,572` turns) `<state>` + `compile_ril_or_python()` + `ast.parse()` pass with `0` failures (`train.jsonl` SHA-256 `3c7d54cb...`, `val.jsonl` SHA-256 `1b7e1ac7...`).
- **Run 1 — Yinhe `2x4` H200 Full-Param SFT + 25% VQA Co-train (`dlclruvbftx1a8zi`, `scripts/dlc_sft_flashcua_qwen27b.sh`)**:
  - Inherits `Fast-RUA/sft` DeepSpeed ZeRO-2 (`75%` FlashCUA-RUA compact action + `25%` `track_c_vqa_cotrain`, `MAX_LENGTH=65536`, `gbs=64`, `LR=1e-5`, `296` steps).
  - **`0.5 ep` (`checkpoint-148`) saved**: held-out `val.jsonl` (`13,702` supervised tokens) **`eval_loss = 0.2368`**.
  - Live at `13:25 CST`: **`epoch 0.668` (~step 197 / 296)**, `loss_action = 0.178–0.244` (down from `0.684`), ETA `1.0 ep` ~15:30 CST.
- **Run 2 — KML `5kpro` 8x RTX PRO 5000 72GB BF16 LoRA SFT (`fc_sft_lora16_ep1`, `scripts/train_flashcua_lora_5kpro.py` + `scripts/merge_flashcua_lora_mtp.py`)**:
  - BF16 LoRA (`r=16, alpha=32`, all LLM linear layers incl. GatedDeltaNet, vision frozen, tail-only `logits_to_keep` CE loss, `10,590` turns `<= 14336`, `gbs=64`, `160` steps); merges cleanly with base `mtp.*` weights intact for native `bf16_mtp` serving.
  - **`0.5 ep` (`checkpoint-80`) saved**: held-out `val.jsonl` (`7,836` tokens) **`eval_loss`: `0.6862 -> 0.2783` (`-59.4%`)**, **`eval_token_acc`: `81.53% -> 89.70%` (`+8.17 pp`)**.
  - Live at `13:25 CST`: **step `122 / 160` (`epoch 0.763`)**, train loss down to `0.169`, ETA `1.0 ep` ~14:25 CST.
