# Trajectory 03: RoboDojo `official80-34` Dual-Arm Success (`classify_objects`, `layout=0`)

- **Source JSON:** `03_robodojo_official80_success.json`
- **Source Run:** `h200_w5_rd_off80_p1` (`ep_classify_objects_s0_l0`)
- **Task:** `classify_objects` (`classify_objects`, `seed=0`, `layout=0`, `max_turns=80`)
- **Outcome:** `success=True`, **Wall Clock:** `340.0s` across `49` turns (`2.18x-2.80x` faster than official `official80-34` suite means: `v353` `740.9s`, `v88ab` `940.5s`, `v85` `951.9s`)
- **Telemetry:**
  - `mean_ttft_s=0.3155s`
  - `stage_timings_s`: `attach_encode_s=0.3013s`, `llm_ttft_s=15.4591s`, `llm_decode_s=320.5593s`
  - `vision_warmup`: submitted `90`, completed `89`, dedup hits `42`
  - `prompt_tokens_total=1219726`, `completion_tokens_total=8661`, `wire_bytes=1247482`
  - `stream_aborted_early=5` (`["Traceback (cell lines):\n  line 1:  print('left place',robot.goto('left',(-0.335,0.065,0.94),pitch=90,grip='close'))\nNotExecuted: Move left: NOT executed — target (-0.335, 0.065, 0.940) pitch 90 yaw 37", "Traceback (cell lines):\n  line 3:  print(robot.goto(arm,(x,y,.794),pitch=90,grip='open'))\nBlocked: Move left: BLOCKED — at (-0.297, -0.112, 0.830) pitch 82 yaw 33 roll 0, 44 mm / 8° from (-0.298, -0.1", "Traceback (cell lines):\n  line 1:  print(robot.goto('left',(-.235,.05,.91),pitch=60,grip='close'))\nNotExecuted: Move left: NOT executed — target (-0.235, 0.050, 0.910) pitch 60 yaw 122 roll 0\n  note: ", "Traceback (cell lines):\n  line 1:  print(robot.measure((cam:='left_wrist','toy')))\nValueError: a pixel is (x, y): column, row from the top-left corner", 'EpisodeOver: the environment reports SUCCESS: the task is complete (during robot.home(), 16 steps into it)']`)
- **Why this trajectory matters:** Demonstrates why `official80-34` requires `--max-turns 80` and `layout=0`: multi-object bimanual sorting took 49 turns (clipped prematurely under `--max-turns 40`).

## Turn-by-Turn Latency Profile (Sampled Head/Tail of 49 Turns)
| Turn | Wall (s) | TTFT (s) | Finish | Prompt / Comp / Reason Tok | Calls |
|---:|---:|---:|---|---|---|
| 1 | 3.81 | 1.196 | `stop` | `11035 / 133 / 11` | `['python']` |
| 2 | 3.33 | 0.331 | `stop` | `11591 / 170 / 95` | `['python']` |
| 3 | 3.07 | 0.150 | `stop` | `12353 / 144 / 38` | `['python']` |
| 4 | 7.58 | 0.145 | `stop` | `13421 / 246 / 80` | `['python']` |
| 5 | 13.22 | 0.193 | `stop` | `14855 / 411 / 288` | `['python']` |
| 6 | 3.05 | 0.276 | `stop` | `15585 / 143 / 64` | `['python']` |
| ... | *37 turns omitted (see JSON)* | | | | |
| 44 | 2.36 | 0.235 | `stop` | `38276 / 120 / 70` | `['python']` |
| 45 | 2.80 | 0.192 | `stop` | `38846 / 155 / 77` | `['python']` |
| 46 | 4.88 | 0.235 | `stop` | `39284 / 97 / 27` | `['python']` |
| 47 | 10.04 | 0.290 | `stop` | `39505 / 359 / 281` | `['python']` |
| 48 | 8.93 | 0.302 | `stop` | `40054 / 209 / 113` | `['python']` |
| 49 | 6.94 | 2.673 | `aborted_early` | `0 / 0 / 0` | `['python']` |

## Key Execution Walkthrough (Head & Final Turns)
#### Turn 1

**Tool Call (`python`):**
```python
print(robot.task)
for cam in ['left_wrist','right_wrist']:
    for obj in ['toy','watch','brush']:
        print(cam, obj, [(m.centroid, m.score) for m in robot.find(cam, obj)])
print([(m.centroid, m.score) for m in robot.find('head','basket')])

```

**Tool Output:**
```text
Task: Sort the objects by category into the three baskets.
Budget: 1100 steps; used 0, 1100 left
Start pose left: grasp point (-0.300, -0.207, 0.922) pitch 0 yaw 0 roll 0
Start pose right: grasp point (0.300, -0.207, 0.922) pitch 0 yaw 0 roll 0

left_wrist toy [((367.8, 392.7), 0.945), ((125.4, 418.4), 0.938), ((344.7,
```

#### Turn 2

**Tool Call (`python`):**
```python
for obj in ['basket','watch','hairbrush','toothbrush','toy']:
    print(obj,[(m.centroid,m.score) for m in robot.find('head',obj)])
robot.look('head',grid=True)

```

**Tool Output:**
```text
basket []
watch [((357.9, 252.3), 0.637), ((396.8, 275.6), 0.609)]
hairbrush []
toothbrush []
toy [((187.5, 241.9), 0.938), ((520.0, 259.2), 0.93), ((116.3, 245.2), 0.93), ((566.7, 376.5), 0.441), ((73.3, 376.7), 0.42), ((423.6, 234.4), 0.383), ((361.6, 301.0), 0.355), ((357.8, 252.4), 0.328)]

[picture attached: head 
```

#### Turn 48

**Tool Call (`python`):**
```python
print(robot.goto('right',(.29,.028,.802),pitch=60,yaw=74,grip='close'))
print(robot.gripper('right','open'))
print(robot.goto('right',by=(0,0,.12),grip='open'))
robot.look('head')

```

**Tool Output:**
```text
Move right: at (0.290, 0.029, 0.805) pitch 60 yaw 73 roll -1  ±4 mm 1°  13 steps (line)  [366 steps left]
  note: what it holds has shifted in the fingers (grip 1.7 cm wide, now 0.7 cm) - where how it sits matters (an insertion, a stack, a hook), look first

Grip right: open 0.45 (gap ~2.9 cm)  5 steps  [361 steps left
```

#### Turn 49

**Tool Call (`python`):**
```python
print(robot.gripper('right','open'))
print(robot.home('both'))

```

**Tool Output:**
```text
Grip right: open 1.00 (gap ~8.9 cm)  2 steps  [351 steps left]
EpisodeOver: the environment reports SUCCESS: the task is complete (during robot.home(), 16 steps into it)
— step 764 of 1100 · reply 49 of 80
The episode is over: the environment reports SUCCESS: the task is complete.
[partial execution — stream aborted ea
```
