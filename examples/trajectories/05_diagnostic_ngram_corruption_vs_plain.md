# Trajectory 05: Diagnostic Ablation — `ngram` Mamba Syntax Corruption vs Clean `bf16_plain` + `AsyncVisionWarmup`

- **Corrupted `ngram` episode (`05_ngram_corrupt.json`):** `smoke_lp2_5kpro_v3` / `libero_spatial_t0_BASE` (`fp8_kvfp8_ngram` on `5kpro`, vLLM `0.28.0`)
- **Clean `bf16_plain` episode (`05_clean_plain.json`):** `h200_w4d_lp2_a6_adapt_hist_96` / `libero_object_t1_S08` (`bf16_plain` on Yinhe H200, vLLM `0.35.0`, `--gdn-prefill-backend triton`)

## Side-by-Side Comparison

| Metric | `ngram` (`05_ngram_corrupt.json`) | Clean `bf16_plain` (`05_clean_plain.json`) |
|---|---|---|
| Success / Wall / Turns | `False` / `236.7s` / `19t` | **`True`** / **`52.1s`** / `15t` |
| `stream_aborted_early` | **`10`** (`10/19` turns aborted!) | `2` (1× `TypeError` self-corrected on Turn 3; 1× `EpisodeOver SUCCESS`) |
| `mean_ttft_s` | `1.0745s` (Turn 1 cold `68.45s`) | **`0.2441s`** |
| `attach_encode_s` / `llm_decode_s` | N/A (pre-sprint) | `0.1954s` (`10` calls) / `35.4703s` |
| `AsyncVisionWarmupManager` | N/A | `14/14` ok, `12` dedup hits, `0` errors |

## Verbatim `ngram` Token Corruption Evidence
Under `speculative_config={"method":"ngram"}` on hybrid Mamba-Attention (`Qwen3.5` / `SenseNova-RoboRSI-27B`), speculative n-gram drafting drops commas, quotes, and delimiters inside Python tool arguments (`stream_abort_reasons`: `['SyntaxError: unterminated string literal (detected at line 3) (<unknown>, line 3)', 'SyntaxError: unterminated string literal (detected at line 1) (<unknown>, line 1)', "SyntaxError: '(' was never closed (<unknown>, line 1)", "SyntaxError: '(' was never closed (<unknown>, line 1)"]`):

### `ngram` Turn 1 Raw Arguments
```text
{"code": "print(robot.task)\nprint(robot.find('agentview','akita black bowl'))\nprint(robot.find('agentview','plate)"}
```

### `ngram` Turn 3 Raw Arguments
```text
{"code": "bowl=robot.find('agentview',at'.replace('agentat','agentview'), at=(383,298))[0]\nprint(bowl)\nprint(robot.measure(bowl))\nprint(robot.measure(robot.find('agentview', at=(439,250)))\nprint(robot.measure(robot.find('agentview','plate')[0]))\nprint(robot.find('agentview', at=(454,249)))\npri
```

### `ngram` Turn 6 Raw Arguments
```text
{"code": "print(robot.to_world('agentview', (383,298)).replace('.replace','')\n"}
```

## Clean `bf16_plain` + `AsyncVisionWarmupManager` + Adaptive Recovery
With `ngram` disabled (`bf16_plain`), zero syntax corruption occurs. When Turn 2 hit a `TypeError` (`robot.measure('agentview', ...)`), `adaptive_escalations` switched Turn 3 to reasoning (`10586` prompt tok, `0.099s` TTFT!), immediately corrected the call, and finished in `52.1s`:

### Clean `bf16_plain` Turn 1 Code
```python
robot.find('agentview', 'blue cream cheese box')
robot.find('wrist', 'blue cream cheese box')
robot.find('agentview', 'basket')

```

### Clean `bf16_plain` Turn 2 Code
```python
robot.measure('agentview', 'blue cream cheese box')
robot.measure('wrist', 'blue cream cheese box')
robot.measure('agentview', 'basket')

```

### Clean `bf16_plain` Turn 3 Code
```python
robot.measure('blue cream cheese box')
robot.measure('basket')

```

### Clean `bf16_plain` Turn 15 Code
```python
r=robot.goto((0.63,0.268,0.125),pitch=90,yaw=0,roll=0,grip='close',speed=0.03); print(r)
r=robot.gripper('open'); print(r)

```
