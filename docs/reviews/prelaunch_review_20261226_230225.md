# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_230225`
- **Backend**: `astra`
- **Host**: `claude-dev-us`
- **Repository**: `/home/linuxuser/flashcua_rua`

## Tracked / Changed Files Snapshot

```text
A  README.md
A  docs/literature_synthesis.md
A  flashcua_rua/__init__.py
A  flashcua_rua/action_dsl.py
A  flashcua_rua/adapters/__init__.py
A  flashcua_rua/adapters/hexashell_hook.py
A  flashcua_rua/config.py
A  flashcua_rua/context_compressor.py
A  flashcua_rua/eval_runner.py
A  flashcua_rua/motion_transport.py
A  flashcua_rua/serving_profile.py
A  flashcua_rua/stream_pipeline.py
A  flashcua_rua/summarize.py
A  flashcua_rua/vision_cache.py
A  pyproject.toml
A  scripts/run_prelaunch_review.sh
A  scripts/serve_fast_vllm.sh
A  tests/test_action_dsl.py
A  tests/test_context_compressor.py
A  tests/test_hexashell_hook.py
A  tests/test_motion_transport.py
A  tests/test_serving_and_summarize.py
A  tests/test_stream_pipeline.py
```

## Review Output

# Pre-launch review — FAIL

**Launch recommendation: NO-GO.** Two P0 blockers remain against the hard constraints, alongside correctness and maintainability defects.

## Hard constraints

| Constraint | Verdict | Finding |
|---|---|---|
| Pure harness, zero training | PASS | No executable model-training implementation found. |
| Zero forbidden legacy paths | PASS | No active v3_async, Decision2, CAG, Best-of-K, MC, S1 or JEV implementation found. |
| Zero `/dev/shm` writes | **FAIL** | Write-based isolation probes and incomplete enforcement. |
| Strictly no A800 | **FAIL** | Endpoint verification can accept unconfirmed hardware provenance. |
| Conciseness, uniqueness, correctness | **FAIL** | Action semantics, streaming, cache concurrency and duplicated enforcement logic need correction. |

## P0 — Launch blockers

| ID | Exact location | Defect and concise fix |
|---|---|---|
| P0-1 | `flashcua_rua/eval_runner.py:1016–1048, 1821–1849` and `scripts/serve_fast_vllm.sh:1053–1082, 1106–1116` | Both launch paths attempt actual `/dev/shm` mutations during preflight. A failed isolation mechanism can create files before aborting. Serving also permits an `LD_PRELOAD`-only fallback. Setting `LD_PRELOAD` inside an existing Python process cannot activate interposition retroactively. **Fix:** Require kernel-enforced read-only shared-memory isolation before execution, verify mount state without writing, and abort when isolation is unavailable. |
| P0-2 | `flashcua_rua/eval_runner.py:226–241, 482–521, 1384–1399, 1433–1435` and `scripts/serve_fast_vllm.sh:1208–1233` | Missing live GPU UUIDs and failed `/provenance` requests can still produce `provenance_verified=True` using inventory metadata and a matching model ID. Profile timestamps are optional and the launcher omits them. A stale endpoint could therefore serve from prohibited hardware. **Fix:** Require fresh, trusted hardware provenance bound to the running endpoint, verify UUIDs and cluster identity for inference and SAM3, and reject missing evidence. |

**P0-2 was reproduced** with a mocked endpoint returning only the expected model ID, an unavailable provenance route and static inventory metadata. Strict verification returned `True`.

## P1 — Correctness defects

| ID | Exact location | Defect and concise fix |
|---|---|---|
| P1-1 | `flashcua_rua/action_dsl.py:228–238, 315–342, 534–552` | Keyword detection confuses comparisons with assignments and accepts missing required arguments. `@gr(force=2)` generates a positional gripper opening of `2` and assigns `force`. **Fix:** Parse arguments structurally, validate required parameters and reject unsupported keywords. |
| P1-2 | `flashcua_rua/action_dsl.py:1139–1172, 1647–1767` | Nested macro hoisting changes evaluation order. `@g(@w(@l(), @f(cam,"x")))` executes `find` before `look`. **Fix:** Preserve Python's left-to-right evaluation order through ordered temporaries or inline guards. |
| P1-3 | `flashcua_rua/stream_pipeline.py:32, 604–615, 1685–1695` and `flashcua_rua/adapters/hexashell_hook.py:2140–2165` | Streaming accepts multiple executable argument aliases and locks onto the first. `{"command":"robot.look()\n","code":"pass"}` emits `robot.look()` while the final JSON passes validation. **Fix:** Enforce one canonical executable field and reject ambiguous payloads before dispatch. |
| P1-4 | `flashcua_rua/vision_cache.py:239–285, 349–365` | An in-flight encoding can repopulate camera history after `invalidate()`. This can leave stale references for motion transport. **Fix:** Capture a per-camera generation counter before encoding and discard stale commits. |
| P1-5 | `flashcua_rua/summarize.py:117–122, 165–167, 319–323` | Malformed result JSON is silently omitted. Without an explicit manifest, incomplete runs can produce misleading success rates and speedups. **Fix:** Reject unreadable result files by default and report excluded records explicitly. |

P1-1 through P1-4 were reproduced locally using CPU-only, in-memory checks.

## P2 — Conciseness and maintainability

| ID | Exact location | Defect and concise fix |
|---|---|---|
| P2-1 | `flashcua_rua/eval_runner.py:592–978` and `scripts/serve_fast_vllm.sh:657–1045` | Two independently maintained C implementations of shared-memory interception. Consolidate enforcement into one reusable implementation. |
| P2-2 | `flashcua_rua/config.py:28–126` and `flashcua_rua/eval_runner.py:159–170, 1691–1704` | Overlapping forbidden-mode validators can drift. Centralize token normalization and policy validation. |
| P2-3 | `flashcua_rua/serving_profile.py:27–34` | Validation occurs before rounding. An accepted value such as `0.05001` becomes `0.05`, outside the declared interval. Validate the normalized value. |
| P2-4 | `flashcua_rua/eval_runner.py:2486–2489` | Both branches assign `res_p = None`. Retain the guard call and initialize the variable once. |
| P2-5 | `tests/test_hexashell_hook.py:506–543` | Static hygiene checks miss indirect shared-memory write probes. Extend coverage to constructed paths and enforce isolation at the process boundary. |

## Module coverage

| Module | Highest finding |
|---|---|
| `config.py` | P2 |
| `action_dsl.py` | P1 |
| `context_compressor.py` | No additional defect identified |
| `stream_pipeline.py` | P1 |
| `motion_transport.py` | No additional standalone defect identified |
| `vision_cache.py` | P1 |
| `serving_profile.py` | P2 |
| `adapters/hexashell_hook.py` | P1 |
| `eval_runner.py` | P0 |
| `summarize.py` | P1 |

The five-token n-gram speculative decoding configuration in `serving_profile.py:61–65` is compatible with the stated constraints. It performs inference-time prompt lookup and introduces neither drafter training nor K=5 Best-of-K sampling.

## Verification performed

- **185 selected CPU tests passed.**
- Additional targeted reproductions confirmed the defects identified above.
- Excluded integration tests that could attempt shared-memory mutations or invoke serving infrastructure.
- No KML connection, GPU execution, model loading, training or repository modifications performed.

This is a local static and targeted runtime review. Full hardware and integration compliance remains unverified.

**Final verdict: FAIL — resolve both P0 blockers and the P1 correctness defects before launching experiments.**
