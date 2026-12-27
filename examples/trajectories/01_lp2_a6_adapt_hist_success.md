# Trajectory 01: LIBERO-Pro2 Success (`A6` + `adaptive_turn1` + `history_reasoning`)

- **Source JSON:** `01_lp2_a6_adapt_hist_success.json`
- **Source Run:** `h200_w4d_lp2_a6_adapt_hist_96` (`ep_libero_goal_t6_D12_s152`)
- **Task:** `libero_goal_t6_D12` (`put the cream cheese on the bowl`)
- **Outcome:** `success=True`, **Wall Clock:** `32.0s` across `9` turns (`9.17x` faster than `v354` `293.3s` baseline mean)
- **Config:** `ablation_id=A6`, `r2_mode=full`, `bf16_plain`, `thinking=adaptive_turn1`, `history_reasoning=True`, `compact_prompt=False`
- **Telemetry:**
  - `mean_ttft_s=0.2584s` (Turn 1 `0.124s` reasoning -> Turns 2..9 `0.21-0.33s` fast action decode)
  - `stage_timings_s`: `attach_encode_s=0.0273s`, `llm_ttft_s=2.3252s`, `llm_decode_s=18.0379s`
  - `vision_warmup`: submitted `8`, completed `8`, dedup hits `8`, errors `0`
  - `prompt_tokens_total=89076`, `completion_tokens_total=674`, `wire_bytes=197610`, `visual_tokens_est=1056`
  - `stream_aborted_early=1` (`['EpisodeOver: the environment reports SUCCESS: the task is complete']` — Turn 9 closed early upon `EpisodeOver SUCCESS`)
  - `adaptive_escalations=1` (Turn 1 only; zero error escalations on Turns 2..9)

## Turn-by-Turn Latency Profile
| Turn | Wall (s) | TTFT (s) | Finish | Prompt / Comp / Reason Tok | Calls |
|---:|---:|---:|---|---|---|
| 1 | 2.72 | 0.124 | `stop` | `10018 / 138 / 58` | `['python']` |
| 2 | 2.95 | 0.309 | `stop` | `10302 / 78 / 0` | `['python']` |
| 3 | 1.63 | 0.211 | `stop` | `10670 / 80 / 0` | `['python']` |
| 4 | 0.82 | 0.221 | `stop` | `10837 / 31 / 0` | `['python']` |
| 5 | 2.52 | 0.231 | `stop` | `10984 / 74 / 0` | `['python']` |
| 6 | 4.03 | 0.251 | `stop` | `11385 / 131 / 0` | `['python']` |
| 7 | 3.29 | 0.347 | `stop` | `12233 / 98 / 0` | `['python']` |
| 8 | 0.88 | 0.333 | `stop` | `12647 / 44 / 0` | `['python']` |
| 9 | 1.53 | 0.299 | `aborted_early` | `0 / 0 / 0` | `['python']` |

## Key Execution Walkthrough
#### Turn 1

**Tool Call (`python`):**
```python
m = robot.find('agentview', 'cream cheese')
print(m)
if m: robot.measure(m[0])
b = robot.find('agentview', 'bowl')
print(b)
if b: robot.measure(b[0])

```

**Tool Output:**
```text
[] (nothing found: name how it looks - colour, shape - or point at it with at=(x, y))

Mask#1 agentview 'bowl' score 0.92  centroid (262, 287)  box (228, 262)-(296, 315)  2835 px
Mask#2 agentview 'bowl' score 0.39  centroid (246, 359)  box (201, 325)-(292, 393)  4979 px
— step 0 of 300 · reply 1 of 40
```

#### Turn 2

**Tool Call (`python`):**
```python
m = robot.find('agentview', at=(434, 322))
print(m)
if m: robot.measure(m[0])
b = robot.find('agentview', 'bowl')
robot.measure(b[0])

```

**Tool Output:**
```text
Mask#4 agentview 'at (434, 322)' score 0.99  centroid (308, 376)  box (0, 176)-(511, 511)  109359 px
Mask#5 agentview 'at (434, 322)' score 0.01  centroid (426, 306)  box (343, 211)-(488, 331)  222 px

Thing#1 'bowl'  center (0.571, 0.009, 0.012)  top 0.036  size 0.110×0.110×0.048 round  grip_yaw any  on table  2 views
```

#### Turn 3

**Tool Call (`python`):**
```python
m = robot.find('wrist', 'blue box')
print(m)
if m:
    robot.measure(m[0])
else:
    mm = robot.find('wrist', at=(120, 120)); print(mm)

```

**Tool Output:**
```text
Mask#9 wrist 'blue box' score 0.34  centroid (106, 124)  box (82, 83)-(129, 166)  3665 px
— step 0 of 300 · reply 3 of 40
```

#### Turn 8

**Tool Call (`python`):**
```python
print(robot.state())
print(robot.things)
robot.look('all', tile=True)

```

**Tool Output:**
```text
step 142 of 300 (158 left)
arm: grasp point (0.571, 0.011, 0.120) pitch 90 yaw 0 roll 0  gripper closing (4.2 cm)  (18 cm / 3° from home)

Thing#1 'bowl'  ⚠ partly hidden: may reach up to 25 mm further on its -x (near) side (behind the arm in wrist); center and size may be off - move the arm out of the way  center (0.5
```

#### Turn 9

**Tool Call (`python`):**
```python
print(robot.state())
g = robot.gripper('open')
print(g)
r = robot.goto(by=(0, 0, 0.08), grip='open')
print(r)
robot.look('all', tile=True)

```

**Tool Output:**
```text
step 142 of 300 (158 left)
arm: grasp point (0.571, 0.011, 0.120) pitch 90 yaw 0 roll 0  gripper closing (4.2 cm)  (18 cm / 3° from home)
EpisodeOver: the environment reports SUCCESS: the task is complete
— step 150 of 300 · reply 9 of 40
The episode is over: the environment reports SUCCESS: the task is complete.
[part
```
