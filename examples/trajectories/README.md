# FlashCUA v4 Real Trajectory Export Index

All JSON files preserve full `result.json`, `flashcua_telemetry.json`, `events.jsonl`, and `transcript.json` verbatim except recursive stripping of base64 image payloads (`data:image/...` replaced with `{"_omitted_image_b64_len": N}`). Zero secrets/tokens included; every JSON is `< 310 KB`.

| Trajectory | Walkthrough | Stripped JSON | Highlights |
|---|---|---|---|
| **01. LIBERO-Pro2 Fast Success (`A6` `adaptive_turn1 + hist`)** | `01_lp2_a6_adapt_hist_success.md` | `01_lp2_a6_adapt_hist_success.json` | `libero_goal_t6_D12`, `32.0s` (`9.17x` vs `293.3s`), `9` turns, `attach_encode=0.027s`, `8/8` warmup dedup |
| **02. LIBERO-Pro2 Recovery Success (`A6` `low + hist`)** | `02_lp2_a6_low_hist_success.md` | `02_lp2_a6_low_hist_success.json` | `libero_goal_t6_BASE`, `67.5s` (`4.35x`), `13` turns, persistent `<think>` recalls 3D table/bowl geometry |
| **03. RoboDojo `official80-34` Success (`layout=0`)** | `03_robodojo_official80_success.md` | `03_robodojo_official80_success.json` | `classify_objects`, `340.0s` (`2.18x–2.80x` vs `v353`/`v85`/`v88ab`), `49` turns (proves `max_turns=80` need) |
| **04. Same-HW Paired `A0_serial` vs `A6` (`libero_10_t5_S04`)** | `04_paired_a0s_vs_a6_comparison.md` | `04_a0s_libero_10_t5_S04.json`, `04_a6_libero_10_t5_S04.json` | Exact same episode on H200 `coloc`: **`281.3s (38t)` -> `68.4s (17t)` = `4.11x`**, `97%` reasoning decode cut |
| **05. Diagnostic: `ngram` Corruption vs Clean `bf16_plain`** | `05_diagnostic_ngram_corruption_vs_plain.md` | `05_ngram_corrupt.json`, `05_clean_plain.json` | `10/19` delimiter-drop aborts (`(383298250280)`) vs `0` syntax aborts & `52.1s` `adapt_hist` recovery |

## File Inventory
- `01_lp2_a6_adapt_hist_success.json` (`76,352 bytes`)
- `01_lp2_a6_adapt_hist_success.md` (`4,399 bytes`)
- `02_lp2_a6_low_hist_success.json` (`107,547 bytes`)
- `02_lp2_a6_low_hist_success.md` (`5,481 bytes`)
- `03_robodojo_official80_success.json` (`297,874 bytes`)
- `03_robodojo_official80_success.md` (`5,280 bytes`)
- `04_a0s_libero_10_t5_S04.json` (`250,738 bytes`)
- `04_a6_libero_10_t5_S04.json` (`113,153 bytes`)
- `04_paired_a0s_vs_a6_comparison.md` (`4,681 bytes`)
- `05_clean_plain.json` (`114,665 bytes`)
- `05_diagnostic_ngram_corruption_vs_plain.md` (`3,288 bytes`)
- `05_ngram_corrupt.json` (`94,766 bytes`)

## Qwen3.8-27B Verified Success Trajectories (`qwen38_success/` & `qwen38_v3_duplex/`)
- [`qwen38_v3_duplex/README.md`](qwen38_v3_duplex/README.md): **Latest `v3` LoRA16+MTP `--duplex-tail-prefill` (`23.7 s` / 5 turns / live `hold=1` / `3/3` tail prefills) & `v2` Full-Param H200 (`15.5 s` active / `57.8 tok/turn`)** real LIBERO-Pro2 success trajectories.
- [`qwen38_success/README.md`](qwen38_success/README.md): **19 verified real `Qwen3.8-27B` success trajectories** (11 Yinhe H200 + 8 KML `5kpro`, including 4 zero-shot compact-protocol `<state>` + `«...»` successes and 2 RoboDojo `official80` successes) plus 4 multi-task `flashcua_sft_data_v2` compact-protocol reference samples.
