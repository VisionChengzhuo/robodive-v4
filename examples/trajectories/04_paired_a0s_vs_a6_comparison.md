# Trajectory 04: Same-Hardware Paired Comparison (`A0_serial` vs `A6` on `libero_10_t5_S04`)

- **Episode:** `libero_10_t5_S04` (`put the book in the back compartment of the caddy`, identical seed `152` on Yinhe H200 `coloc`)
- **Source JSONs:** `04_a0s_libero_10_t5_S04.json` vs `04_a6_libero_10_t5_S04.json`

## Side-by-Side Metrics (Identical H200 Hardware & Model Weights)

| Metric | `A0_serial` (`h200_w2_lp2_a0s_96`) | `A6` (`h200_w4d_lp2_a6_adapt_hist_96`) | Delta / Ratio |
|---|---:|---:|---:|
| Success | `True` | `True` | Parity (`100%`) |
| **End-to-End Wall Clock** | **`281.3s`** | **`68.4s`** | **`4.11x` faster** (`-212.9s`) |
| Turns | `38` | `17` | `2.24x` fewer turns |
| Prompt Tokens Sum | `998,734` | `241,668` | `-75.8%` |
| Completion Tokens Sum | `16,061` | `2,206` | **`7.28x` fewer** (`-13,855` tok) |
| Reasoning Tokens Sum | `11,642` | `175` (Turn 1 only) | `adaptive_turn1` cut `98.5%` reasoning decode |
| `mean_ttft_s` | non-streaming (`2.0-5.4s`/turn) | `0.2971s` | streaming + async ViT pre-encode |
| `attach_encode_s` / `llm_decode_s` | N/A (serial) | `0.341s` / `51.4756s` | `AsyncVisionWarmup` `20/20` ok, `12` dedup |
| Wire Bytes / Visual Tokens | `815768` B / `5004` | `634133` B / `3879` | `-22.3%` |

## `A0_serial` (Turns 1, 2, 38)
#### Turn 1

**Tool Call (`python`):**
```python
robot.task
robot.look('all', tile=True)
print('book', robot.measure('book'))
print('caddy', robot.measure('caddy'))

```

**Tool Output:**
```text
book Thing#1 'book'  center (0.627, 0.011, 0.041)  top 0.108  size 0.115×0.035×0.135  grip_yaw -40°  on table  2 views (agentview, wrist) ±1mm
  note: measured Mask#1 (score 0.89); other 'book' in agentview: Mask#2 at (1
```

#### Turn 2

**Tool Call (`python`):**
```python
print(robot.find('agentview', at=(187,235)))
print(robot.find('agentview', at=(90,215)))
print(robot.find('agentview', at=(287,201)))
print(robot.find('wrist', at=(550,378)))

```

**Tool Output:**
```text
Mask#7 agentview 'at (187, 235)' score 0.96  centroid (169, 242)  box (130, 224)-(207, 260)  2723 px
Mask#8 agentview 'at (187, 235)' score 0.29  centroid (138, 218)  box (50, 171)-(276, 259)  10477 px
Mask#9 agentview '
```

#### Turn 38

**Tool Call (`python`):**
```python
robot.goto((0.329,-0.213,0.16),pitch=90,yaw=90,grip='close',speed=.08)
print('bottom estimate',robot.state().at[2]-.119)
robot.gripper('open')
robot.look('all',tile=True)

```

**Tool Output:**
```text
EpisodeOver: the environment reports SUCCESS: the task is complete
— step 321 of 520 · reply 38 of 40
The episode is over: the environment reports SUCCESS: the task is complete.
```

## `A6` (Turns 1, 2, 16, 17)
#### Turn 1

**Tool Call (`python`):**
```python
print(robot.task)
print(robot.state())
print(robot.find('agentview', 'book'))
print(robot.find('agentview', 'caddy'))

```

**Tool Output:**
```text
Task: pick up the book and place it in the back compartment of the caddy
Budget: 520 steps; used 0, 520 left
Start pose of the arm: grasp point (0.453, 0.013, 0.262) pitch 87 yaw 0 roll 0

step 0 of 520 (520 left)
arm: g
```

#### Turn 2

**Tool Call (`python`):**
```python
b = robot.find('agentview', 'book')[0]
print(robot.measure(b))
print(robot.find('agentview', 'brown caddy'))
print(robot.find('agentview', at=(220,225)))
print(robot.look('agentview', grid=True, crop=(50,140,380,310), zoom=2))

```

**Tool Output:**
```text
Thing#1 'book'  center (0.627, 0.011, 0.041)  top 0.108  size 0.115×0.035×0.135  grip_yaw -40°  on table  2 views (agentview, wrist) ±1mm

[] (nothing found: name how it looks - colour, shape - or point at it with at=(x,
```

#### Turn 16

**Tool Call (`python`):**
```python
print('back view',robot.goto((0.32,-0.131,0.32),pitch=90,yaw=0,grip='open',speed=0.2))
print(robot.look('wrist'))
print('book',robot.measure('book'))

```

**Tool Output:**
```text
back view Move: at (0.319, -0.130, 0.318) pitch 89 yaw 0 roll 0  ±3 mm 1°  38 steps  [169 steps left]

[picture attached: wrist]

book Thing#2 'book'  center (0.507, -0.130, 0.028)  top 0.084  size 0.141×0.031×0.111  gri
```

#### Turn 17

**Tool Call (`python`):**
```python
print('grasp book',robot.goto((0.507,-0.130,0.060),pitch=90,yaw=0,grip='open',speed=0.2))
g=robot.gripper('close');print(g)
if g.holding:
    print('lift',robot.goto((0.507,-0.130,0.245),pitch=90,yaw=0,grip='close',speed=0.2))
    print('back over compartment',robot.goto((0.397,-0.130,0.245),pitch=9
```

**Tool Output:**
```text
grasp book Move: at (0.506, -0.131, 0.062) pitch 90 yaw 0 roll 0  ±2 mm 0°  42 steps  [127 steps left]

Grip: closed on something ~2.9 cm wide (holding)  8 steps  [119 steps left]

lift Move: at (0.507, -0.130, 0.242) pi
```
