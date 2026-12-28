# Qwen3.8-27B FlashCUA-RUA `v3` Duplex & `v2` Full-Param Success Trajectories

Real, simulation-verified LIBERO-Pro2 trajectories executing our frozen-vocabulary `<state>...</state>` + `«...»` compact action protocol with native `bf16_mtp` (`qwen3_5_mtp`, `k=3`) and Stage-1 `--duplex-tail-prefill`. Base64 image payloads are stripped; zero secrets/tokens included.

| File | Model / Setup | Task | Result | Wall / Active | Turns | Output Tok | Mean TTFT | Highlights |
|---|---|---|---|---:|---:|---:|---:|---|
| [`01_v3_lora16_duplex_libero_object_t1_S04.json`](01_v3_lora16_duplex_libero_object_t1_S04.json) | **`v3` LoRA16+MTP (`5kpro`, `--duplex-tail-prefill`)** | `libero_object_t1_S04` (pick cream cheese into basket) | **SUCCESS** | **`23.7 s`** (`17.5 s` active) | **5** | **`363`** (`72.6/turn`) | **`0.797 s`** | **Live `hold=1` emission on Turn 4** (proving `v3` causal state fix!), **`3/3` tail prefills completed**, `0` errors |
| [`02_v3_lora16_duplex_libero_10_t5_S04.json`](02_v3_lora16_duplex_libero_10_t5_S04.json) | **`v3` LoRA16+MTP (`5kpro`, `--duplex-tail-prefill`)** | `libero_10_t5_S04` (multi-step LIBERO-10) | **SUCCESS** | `~35 s` | **8** | Compact `«...»` | **`0.861 s`** | **`4/4` tail prefills completed**, `exec_wall=2.93s`, succeeded where `E2a (no_duplex)` failed |
| [`03_v2_full_h200_libero_spatial_t0_S16.json`](03_v2_full_h200_libero_spatial_t0_S16.json) | **`v2` Full-Param+MTP (Yinhe `4×H200`)** | `libero_spatial_t0_S16` (pick black bowl onto plate) | **SUCCESS** | `56.5 s` (**`15.5 s` active**, `41s` camera cal) | **5** | **`289`** (`57.8/turn`) | **`0.216 s`** | Ultra-compact `57.8 tok/turn`; contrast Turn 3 (`hold=0` bug from `v2` data) vs `v3` Turn 4 (`hold=1` fixed!) |

---

## Walkthrough 1 — `v3` LoRA16+MTP + `--duplex-tail-prefill` (`23.7 s`, 5 Turns, Live `hold=1`)

**Task:** `pick the cream cheese and place it in the basket` (`libero_object_t1_S04`, `seed=152`, KML `5kpro`, `bf16_mtp + raw_flashcua_no_tools + thinking=off + --duplex-tail-prefill`)

```text
Turn 0 (TTFT 0.499s):
<state>t=0; phase=init; hold=0; ok=1; budget=normal</state>
«measure!'cream cheese' > measure!'basket' > look!'agentview',grid=True»

Turn 1 (TTFT 0.847s — recovers cream cheese via pixel grid after SAM3 text miss, re-measures basket from wrist):
<state>t=1; phase=inspect; hold=0; ok=1; budget=fast</state>
«measure!'agentview',133,262 > measure!'basket' > state! > goto!0.607,0.226,0.244,pitch=90,yaw=25,roll=0 > measure!'basket' > look!'all',tile=True»

Turn 2 (TTFT 0.775s — approaches pre-grasp pose with visual mark verification; tail prefill #1 overlaps motion):
<state>t=2; phase=move; hold=0; ok=1; budget=fast</state>
«goto!0.486,-0.236,0.125,pitch=90,yaw=0,grip=1 > measure!'agentview',133,262 > look!'all',tile=True,marks=[('world', (0.486, -0.236, 0.01), 'grasp'), ('world', (0.586, 0.272, 0.09), 'basket place')]»

Turn 3 (TTFT 0.846s — descends, closes gripper grip!0, lifts 17 cm; Env reports: "closed on something ~4.2 cm wide (holding)"):
<state>t=3; phase=grasp; hold=0; ok=1; budget=fast</state>
«goto!0.486,-0.235,0.011,pitch=90,yaw=0 > grip!0 > goto!by=(0, 0, 0.17) > look!'all',tile=True > state!»

Turn 4 (TTFT 1.021s — causal hold=1 emitted! Moves above basket & descends -> immediate environment SUCCESS at step 209/280):
<state>t=4; phase=move; hold=1; ok=1; budget=fast</state>
«goto!0.591,0.283,0.25,pitch=90,yaw=0 > look!'all',tile=True > goto!0.591,0.283,0.105 > look!'wrist',grid=True > state!»
-> EpisodeOver: the environment reports SUCCESS: the task is complete (23.7s total, 363 completion tokens, 3/3 tail prefills completed)
```

---

## Walkthrough 2 — `v2` Full-Param+MTP on H200 (`15.5 s` Active, 5 Turns, `57.8 tok/turn`)

**Task:** `pick the akita black bowl between the plate and the ramekin and place it on the plate` (`libero_spatial_t0_S16`, `seed=152`, Yinhe `4×H200`, `bf16_mtp + thinking=off`)

```text
Turn 0 (TTFT 0.184s):
<state>t=0; phase=inspect; hold=0; ok=1; budget=fast</state>
«find!'agentview','bowl' > measure!'plate' > measure!'bowl' > look!'agentview'»

Turn 1 (TTFT 0.224s):
<state>t=1; phase=move; hold=0; ok=1; budget=fast</state>
«measure!'bowl' > goto!0.598,0.203,0.17,pitch=90,yaw=0,grip=1 > measure!'bowl' > look!'wrist',grid=True»

Turn 2 (TTFT 0.234s — grasps rim, lifts to z=0.15):
<state>t=2; phase=grasp; hold=0; ok=1; budget=fast</state>
«goto!0.595,0.243,0.022,pitch=90,yaw=0,grip=0.65 > grip!0 > goto!0.595,0.243,0.15 > look!'agentview'»

Turn 3 (TTFT 0.173s — notice v2 hold=0 bug even while holding, fixed in v3 above!):
<state>t=3; phase=move; hold=0; ok=1; budget=fast</state>
«measure!'plate' > goto!0.716,0.241,0.15 > measure!'plate' > look!'wrist',grid=True»

Turn 4 (TTFT 0.266s — lowers to plate & releases grip!1 -> immediate environment SUCCESS at step 170/220):
<state>t=4; phase=grasp; hold=0; ok=1; budget=fast</state>
«goto!0.712,0.243,0.042 > grip!1 > goto!0.712,0.243,0.16 > look!'agentview' > state!»
-> EpisodeOver: SUCCESS (289 total completion tokens = 57.8 tok/turn, mean TTFT 0.216s, 15.5s active time)
```
