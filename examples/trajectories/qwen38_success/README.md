# Qwen3.8-27B Verified Real Success Trajectories (Yinhe H200 + KML 5kpro)

Total exported real verified success episodes: **19** (11 Yinhe H200 + 8 KML 5kpro) + **4** multi-task `flashcua_sft_data_v2` compact-protocol reference samples (`sft_v2_multitask_samples.json`, covering LIBERO, RoboCasa, RoboDojo, RoboTwin 2.0).

All JSON bundles preserve `result.json`, `flashcua_telemetry.json`, `transcript.json`, and `events.jsonl` verbatim with base64 images recursively stripped (`{"_omitted_image_b64_len": N}`). Zero secrets/tokens included.

| File | Cluster | Run | Episode | Turns | S2 / turn | TTFT / turn | Comp tok / turn | Decode tok/s | Size |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `5kpro_q38_5k_rd_off80_mtp_10__ep_stack_blocks_s0_l10.json` | `kml_5kpro` | `q38_5k_rd_off80_mtp_10` | `ep_stack_blocks_s0_l10` | 31 | 10.00s | 0.78s | 360 | 39.0 | 153 KB |
| `5kpro_q38_5k_s16_a0s_bf16_16__ep_libero_object_t1_D05_s152.json` | `kml_5kpro` | `q38_5k_s16_a0s_bf16_16` | `ep_libero_object_t1_D05_s152` | 13 | serial | - | - | - | 93 KB |
| `5kpro_q38_5k_s16_a5_mtp_16__ep_libero_object_t1_BASE_s152.json` | `kml_5kpro` | `q38_5k_s16_a5_mtp_16` | `ep_libero_object_t1_BASE_s152` | 9 | 16.56s | 1.10s | 492 | 31.8 | 100 KB |
| `5kpro_q38_5k_s16_a5_mtp_16__ep_libero_object_t1_D05_s152.json` | `kml_5kpro` | `q38_5k_s16_a5_mtp_16` | `ep_libero_object_t1_D05_s152` | 15 | 18.59s | 0.88s | 222 | 12.5 | 136 KB |
| `5kpro_q38_5k_s16_a5_mtp_16__ep_libero_object_t1_S10_s152.json` | `kml_5kpro` | `q38_5k_s16_a5_mtp_16` | `ep_libero_object_t1_S10_s152` | 15 | 6.02s | 0.89s | 196 | 38.1 | 91 KB |
| `5kpro_q38_5k_s16_raw_mtp_16__ep_libero_10_t5_D20_s152.json` | `kml_5kpro` | `q38_5k_s16_raw_mtp_16` | `ep_libero_10_t5_D20_s152` | 14 | 19.24s | 0.70s | 382 | 20.6 | 138 KB |
| `5kpro_q38_5k_s16_raw_mtp_16__ep_libero_object_t1_BASE_s152.json` | `kml_5kpro` | `q38_5k_s16_raw_mtp_16` | `ep_libero_object_t1_BASE_s152` | 6 | 21.08s | 9.96s | 421 | 37.8 | 76 KB |
| `5kpro_q38_5k_s16_raw_mtp_16__ep_libero_object_t1_S10_s152.json` | `kml_5kpro` | `q38_5k_s16_raw_mtp_16` | `ep_libero_object_t1_S10_s152` | 6 | 9.11s | 1.00s | 268 | 33.1 | 72 KB |
| `h200_q38_lp2_a0s_bf16_24__ep_libero_object_t1_BASE_s152.json` | `yinhe_h200` | `q38_lp2_a0s_bf16_24` | `ep_libero_object_t1_BASE_s152` | 8 | serial | - | - | - | 87 KB |
| `h200_q38_lp2_a0s_bf16_24__ep_libero_object_t1_S01_s152.json` | `yinhe_h200` | `q38_lp2_a0s_bf16_24` | `ep_libero_object_t1_S01_s152` | 11 | serial | - | - | - | 141 KB |
| `h200_q38_lp2_a0s_bf16_24__ep_libero_object_t1_S08_s152.json` | `yinhe_h200` | `q38_lp2_a0s_bf16_24` | `ep_libero_object_t1_S08_s152` | 7 | serial | - | - | - | 75 KB |
| `h200_q38_lp2_a0s_bf16_24__ep_libero_spatial_t0_S09_s152.json` | `yinhe_h200` | `q38_lp2_a0s_bf16_24` | `ep_libero_spatial_t0_S09_s152` | 6 | serial | - | - | - | 132 KB |
| `h200_q38_lp2_a5_mtp_low_24__ep_libero_object_t1_S01_s152.json` | `yinhe_h200` | `q38_lp2_a5_mtp_low_24` | `ep_libero_object_t1_S01_s152` | 15 | 3.53s | 0.16s | 450 | 133.3 | 116 KB |
| `h200_q38_lp2_a5_mtp_low_24__ep_libero_object_t1_S04_s152.json` | `yinhe_h200` | `q38_lp2_a5_mtp_low_24` | `ep_libero_object_t1_S04_s152` | 14 | 4.81s | 0.16s | 350 | 75.3 | 132 KB |
| `h200_q38_lp2_a5_mtp_low_24__ep_libero_object_t1_S08_s152.json` | `yinhe_h200` | `q38_lp2_a5_mtp_low_24` | `ep_libero_object_t1_S08_s152` | 12 | 4.04s | 0.16s | 485 | 125.1 | 108 KB |
| `h200_q38_lp2_a5_mtp_low_24__ep_libero_object_t1_S15_s152.json` | `yinhe_h200` | `q38_lp2_a5_mtp_low_24` | `ep_libero_object_t1_S15_s152` | 16 | 3.74s | 0.14s | 509 | 141.6 | 124 KB |
| `h200_q38_lp2_a5_mtp_low_24__ep_libero_spatial_t0_S01_s152.json` | `yinhe_h200` | `q38_lp2_a5_mtp_low_24` | `ep_libero_spatial_t0_S01_s152` | 12 | 10.22s | 0.17s | 386 | 38.4 | 176 KB |
| `h200_q38_lp2_raw_mtp_low_24__ep_libero_object_t1_S01_s152.json` | `yinhe_h200` | `q38_lp2_raw_mtp_low_24` | `ep_libero_object_t1_S01_s152` | 18 | 3.03s | 0.15s | 321 | 111.4 | 118 KB |
| `h200_q38_rd_a5_mtp_off80_10__ep_classify_objects_s0_l0.json` | `yinhe_h200` | `q38_rd_a5_mtp_off80_10` | `ep_classify_objects_s0_l0` | 73 | 8.94s | 0.32s | 823 | 95.4 | 624 KB |

## Multi-Task Compact-Protocol SFT v2 Reference Samples
- `sft_v2_multitask_samples.json`: 1 verified held-out validation decision turn each from `libero`, `robocasa`, `robodojo`, and `robotwin` in frozen `flashcua_rua_v1` format (`<state>...</state>` + `«...»`, `tools=[]`, non-thinking).
