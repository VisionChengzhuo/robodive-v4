# Trajectory 02: LIBERO-Pro2 Multi-Turn Recovery Success (`A6` + `low` + `history_reasoning`)

- **Source JSON:** `02_lp2_a6_low_hist_success.json`
- **Source Run:** `h200_w4_lp2_a6_hist_96` (`ep_libero_goal_t6_BASE_s152`)
- **Task:** `libero_goal_t6_BASE` (`put the cream cheese on the bowl`)
- **Outcome:** `success=True`, **Wall Clock:** `67.5s` across `13` turns (`4.35x` faster than `v354` `293.3s` baseline mean)
- **Config:** `ablation_id=A6`, `r2_mode=full`, `bf16_plain`, `thinking=low`, `history_reasoning=True`, `compact_prompt=False`
- **Telemetry:**
  - `mean_ttft_s=0.1646s`
  - `stage_timings_s`: `attach_encode_s=0.348s`, `llm_ttft_s=2.1399s`, `llm_decode_s=54.5904s`
  - `vision_warmup`: submitted `6`, completed `6`, dedup hits `18`
  - `prompt_tokens_total=170039`, `completion_tokens_total=2585`
  - `stream_aborted_early=1` (`['EpisodeOver: the environment reports SUCCESS: the task is complete']`)
- **Why this trajectory matters:** Preserving `<think>` reasoning across turns (`history_reasoning=True`) lets the policy reuse prior 3D bounds (`table z -0.012`, `bowl center .571,.009`) during Turn 3 and Turns 12-13 recovery instead of re-probing, raising `96ep` SR to `17.7%` vs `13.5%` under `adaptive_turn1`.

## Turn-by-Turn Latency Profile
| Turn | Wall (s) | TTFT (s) | Finish | Prompt / Comp / Reason Tok | Calls |
|---:|---:|---:|---|---|---|
| 1 | 1.62 | 0.145 | `stop` | `10018 / 92 / 23` | `['python']` |
| 2 | 4.64 | 0.202 | `stop` | `10837 / 178 / 99` | `['python']` |
| 3 | 2.19 | 0.174 | `stop` | `12187 / 128 / 24` | `['python']` |
| 4 | 4.16 | 0.152 | `stop` | `12730 / 265 / 153` | `['python']` |
| 5 | 1.65 | 0.113 | `stop` | `13142 / 97 / 15` | `['python']` |
| 6 | 5.01 | 0.141 | `stop` | `13460 / 318 / 188` | `['python']` |
| 7 | 2.85 | 0.169 | `stop` | `14300 / 176 / 66` | `['python']` |
| 8 | 2.81 | 0.161 | `stop` | `15292 / 167 / 34` | `['python']` |
| 9 | 3.45 | 0.175 | `stop` | `16016 / 205 / 75` | `['python']` |
| 10 | 10.38 | 0.121 | `stop` | `16393 / 444 / 210` | `['python']` |
| 11 | 3.53 | 0.256 | `stop` | `17520 / 192 / 151` | `['python']` |
| 12 | 6.61 | 0.124 | `stop` | `18144 / 323 / 148` | `['python']` |
| 13 | 7.83 | 0.208 | `aborted_early` | `0 / 0 / 0` | `['python']` |

## Key Execution Walkthrough
#### Turn 1

**Tool Call (`python`):**
```python
robot.look('all', tile=True)
m = robot.find('agentview', 'cream cheese')
print(m)
b = robot.find('agentview', 'bowl')
print(b)

```

**Tool Output:**
```text
[picture attached: agentview, wrist, side by side]

[] (nothing found: name how it looks - colour, shape - or point at it with at=(x, y))

Mask#1 agentview 'bowl' score 0.92  centroid (262, 287)  box (228, 262)-(296, 315)  2835 px
Mask#2 agentview 'bowl' score 0.39  centroid (246, 359)  box (201, 325)-(292, 393)  4979 
```

#### Turn 2

**Tool Call (`python`):**
```python
box = robot.find('agentview', at=(427, 316))
print(box)
for t in [robot.measure(box[0]), robot.measure(b[0])]:
    print(t)
    print(vars(t))

```

**Tool Output:**
```text
Mask#3 agentview 'at (427, 316)' score 0.99  centroid (308, 375)  box (0, 13)-(511, 511)  110256 px
Mask#4 agentview 'at (427, 316)' score 0.01  centroid (383, 258)  box (319, 183)-(489, 331)  881 px

Thing#1 'at (427, 316)'  ⚠ 1 view (agentview): height guessed - for a position within a few mm, look down on it with a 
```

#### Turn 3

**Tool Call (`python`):**
```python
box_m = robot.find('agentview', box=(408, 293, 451, 337))
print(box_m)
box_w = robot.find('wrist', at=(119, 112))
print(box_w)
print(robot.measure([box_m[0], box_w[0]]))

```

**Tool Output:**
```text
Mask#6 agentview 'box (408, 293)-(451, 337)' score 0.64  centroid (429, 315)  box (410, 292)-(448, 336)  1318 px

Mask#7 wrist 'at (119, 112)' score 0.96  centroid (105, 124)  box (82, 83)-(129, 166)  3732 px
Mask#8 wrist 'at (119, 112)' score 0.14  centroid (199, 162)  box (6, 0)-(463, 420)  15542 px

Thing#3 'box (40
```

#### Turn 12

**Tool Call (`python`):**
```python
r = robot.goto((0.630,0.144,0.075),pitch=90,yaw=0,grip='open')
print(r)
r = robot.goto((0.630,0.144,0.004),pitch=90,yaw=0,grip='open',speed=0.05)
print(r)
if r.ok:
    g = robot.gripper('close')
    print(g)
    if g.holding:
        print(robot.goto(by=(0,0,0.10),pitch=90,yaw=0))
        robot.look('wrist')

```

**Tool Output:**
```text
Move: at (0.630, 0.144, 0.078) pitch 90 yaw 0 roll 0  ±3 mm 0°  8 steps  [186 steps left]

Move: at (0.630, 0.144, 0.005) pitch 90 yaw 0 roll 0  ±2 mm 0°  35 steps  [151 steps left]

Grip: closed on something ~4.2 cm wide (holding)  8 steps  [143 steps left]
Move: at (0.630, 0.144, 0.102) pitch 90 yaw 0 roll 0  ±3 mm 0
```

#### Turn 13

**Tool Call (`python`):**
```python
bowl = robot.measure('bowl')
print(bowl)
if not robot.state().holding:
    print('box not held; stop')
else:
    r = robot.goto((bowl.center_xyz[0],bowl.center_xyz[1],0.09),pitch=90,yaw=0,grip='close')
    print(r)
    if r.ok:
        r = robot.goto((bowl.center_xyz[0],bowl.center_xyz[1],0.060),pitch=90,yaw=0,grip='close',speed=0.04)
        print(r)
        if r.ok:
            print(robot.gripper('open'))
        
```

**Tool Output:**
```text
Thing#2 'bowl'  ⚠ the cameras agree only roughly (65% of an outline explained): check with robot.look('all', masks=[thing], tile=True); partly hidden: may reach up to 50 mm further on its -x (near) side (behind the arm in wrist); center and size may be off - move the arm out of the way  center (0.589, 0.017, 0.025)  to
```
