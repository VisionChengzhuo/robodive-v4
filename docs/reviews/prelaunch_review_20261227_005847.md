# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261227_005847`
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
A  flashcua_rua/shm_isolation.py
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

**Verdict: NO-GO.** The supplied source contains launch-blocking isolation, hardware-verification, and execution-order defects despite the passing pytest output.

This is a static review of the supplied repository snapshot. I did not rerun pytest, access KML, launch experiments, or use GPUs.

## 1. Hard-constraint audit

| Constraint | Verdict | Finding |
|---|---|---|
| Pure harness, zero training | PASS | No implemented training workflow found. |
| Zero forbidden legacy paths | PASS | No implemented forbidden execution path found. References occur in validation, documentation, and rejection logic. |
| Zero `/dev/shm` writes | **FAIL** | Isolation begins too late on some entry points. |
| Strict no A800, Yinhe-only H200 | **FAIL** | Hardware verification can succeed without sufficient live binding evidence. |
| Conciseness, uniqueness, correctness | **FAIL** | Streaming, DSL guards, telemetry, cache consistency, and result validation have defects. |

The five-token `ngram` speculative configuration is prompt lookup, not K=5 Best-of-K. The DFlash compatibility probe performs configuration comparison only. Neither constitutes model training.

## 2. P0 — Launch blockers

### P0-1. Cache creation precedes SHM isolation

**File:** `scripts/serve_fast_vllm.sh`  
**Location:** Outermost `_FLASHCUA_OUTER_SHM_GUARD` initialization.

The script executes:

```bash
mkdir -p "${CACHE_ROOT}/tmp" 2>/dev/null || true
```

before canonicalizing `CACHE_ROOT` and establishing kernel isolation.

A path such as `/dev/../dev/shm/flashcua` passes the initial lexical prefix check and can create directories inside `/dev/shm`.

The PID-based environment marker also does not independently establish that isolation is active.

**Fix:** Canonicalize and validate the cache root before any filesystem mutation. Bootstrap isolation from a trusted persistent directory, reject unsafe path components, and eliminate reliance on the environment marker as proof.

### P0-2. Evaluation parent and review processes remain outside isolation

**Files:**
- `flashcua_rua/eval_runner.py`
- `flashcua_rua/shm_isolation.py`
- `scripts/run_prelaunch_review.sh`

`eval_runner.py` imports NumPy, Pillow-dependent modules, and the adapter before `_sanitize_process_shm_env_early()` runs. The parent runner writes plans, logs, metadata, and summaries outside the worker sandbox.

Setting `PYTHONDONTWRITEBYTECODE` after interpreter startup cannot prevent earlier import-time bytecode writes.

The review script wraps pytest and bundle generation, while other subprocesses remain unrestricted.

**Fix:** Establish kernel-enforced isolation before interpreter startup for every supported entry point. Include the parent runner, dry-run, summarizer, review helpers, and descendants. Use `-B` from process creation.

### P0-3. GPU provenance accepts missing live binding evidence

**Files:**
- `flashcua_rua/eval_runner.py`
- `scripts/serve_fast_vllm.sh`

**Locations:** `_verify_local_proc_tree_gpu_binding`, `_verify_local_vllm_pid_ownership`, `probe_serving_endpoint`, sidecar `_live_check`.

Multiple checks fail open:

- GPU inventory and compute-process query failures become empty collections.
- Missing listening socket information can skip ownership verification.
- The sidecar returns success with an empty `active_tree_uuids`.
- The evaluator ignores `active_gpu_uuids`.
- A live UUID list and allowed cluster can establish `provenance_verified=True` without positive serving-process GPU evidence.

Consequently, a reported allowlisted GPU is insufficient to establish which GPU actually serves the request.

**Fix:** Require positive listener ownership and active process-tree-to-UUID binding after readiness. Reject unavailable, empty, inconsistent, or unauthorized evidence. Validate actual active devices against the approved allocation on every endpoint.

### P0-4. Yinhe H200 provenance is self-assertable

**Files:**
- `flashcua_rua/config.py`
- `scripts/serve_fast_vllm.sh`

**Locations:** `has_yinhe_dlc_runtime_provenance`, `enforce_gpu_allowlist`.

Any nonempty `YINHE_DLC_JOB` value is accepted. Generic DLC/DSW hostname patterns and a caller-supplied `FLASHCUA_NODE_HOST` can also establish provenance.

This does not strictly establish that an H200 belongs to the authorized Yinhe environment.

**Fix:** Require independently verified scheduler allocation metadata tied to the actual host, approved resource identity, and GPU UUIDs. Treat caller-provided environment variables as hints only.

### P0-5. Streaming can execute physical actions before argument validation

**File:** `flashcua_rua/stream_pipeline.py`  
**Locations:** `_is_side_effecting_stmt`, `_drain_contiguous`.

The actuation classifier omits:

- `@b(...)`
- `robot.both(...)`
- `robot.arc(...)`
- Indirect calls through aliases or helper functions.

In particular, `@b` is explicitly classified as perception despite compiling to dual-arm motion.

An incomplete JSON stream containing a completed `robot.arc(...)` statement can therefore dispatch motion before a subsequent malformed or duplicate argument invalidates the call.

The structured parser also accepts bare Python through `_raw_json_fallback`, bypassing canonical JSON validation.

**Fix:** Allow early execution only for positively identified, side-effect-free statements. Buffer everything else until canonical argument validation completes. Remove bare-code fallback from structured tool arguments.

## 3. P1 — High-priority correctness defects

| ID | Exact file path | Defect and concise fix |
|---|---|---|
| P1-1 | `flashcua_rua/action_dsl.py` | **Lazy expression guards execute too late.** `@g(x) and @g(y)` can execute the second motion before checking the first result's `.ok`. Apply inline guards at expression evaluation time. |
| P1-2 | `flashcua_rua/action_dsl.py` | **Grasp confirmation fails open.** Missing `.holding` defaults to `True` for closing grips. Require affirmative holding evidence where the API promises grasp verification. |
| P1-3 | `flashcua_rua/action_dsl.py` | **Dynamic gripper arguments bypass validation.** `_build_gripper_call_with_opening()` bypasses `_expand_macro()` keyword and arity checks. Validate once before every emission path. |
| P1-4 | `flashcua_rua/action_dsl.py` | **Prompt compaction silently drops constraints.** The 240-character cutoff and keyword filter discard unrecognized safety instructions, workspace limits, and long signatures. Preserve mandatory sections verbatim. |
| P1-5 | `flashcua_rua/stream_pipeline.py` | **Fragmented function names break dispatch.** Receiving `"py"` followed by `"thon"` permanently sets `streaming_halted_at_non_python`. Resolve fragmented names before committing to the non-Python barrier. |
| P1-6 | `flashcua_rua/stream_pipeline.py` | **Malformed raw calls can execute earlier statements.** `raw_abort_reason` is checked after dispatching `raw_extracted`. Validate the entire raw fallback before dispatch, or introduce explicit validated call boundaries. |
| P1-7 | `flashcua_rua/adapters/hexashell_hook.py` | **Wire-byte telemetry is incorrect.** `_flush_turn_r2_commits()` counts JPEG payload length as transmitted wire length, even when `wire_size` exists. Measure serialized data-URL bytes separately from raw JPEG bytes. |
| P1-8 | `flashcua_rua/adapters/hexashell_hook.py` | **R2 commit errors are suppressed.** `return orig_pics(...)` inside `finally` discards exceptions from `_flush_turn_r2_commits()`. Remove the `return` from `finally` and propagate commit failures. |
| P1-9 | `flashcua_rua/adapters/hexashell_hook.py` | **Unhashable picture references can crash trimming.** `_invalidate_trimmed_cameras()` performs `item in before_pic_kinds` without checking hashability. Reuse `_lookup_picture()` or normalize references to picture numbers. |
| P1-10 | `flashcua_rua/context_compressor.py` | **Pinned picture metadata can be lost.** `_is_pinned_part()` ignores `_picture` object metadata and the conversation's picture registry. Pass explicit pinned IDs and camera metadata into compaction snapshots. |
| P1-11 | `flashcua_rua/vision_cache.py` | **Concurrent encodes can regress delivered history.** Generation counters change on invalidation only. An older outstanding encode can overwrite a newer committed frame. Use ordered delivery generations or explicit commit-only history updates. |
| P1-12 | `flashcua_rua/motion_transport.py` | **Invalid homographies are insufficiently rejected.** Singular inverse fallback returns the original image with an all-valid mask. Reject singular, nonfinite, degenerate, or insufficient-overlap transforms and emit a keyframe. |
| P1-13 | `flashcua_rua/serving_profile.py` | **Live parameter verification accepts missing fields.** `verify_live_serving_params()` validates only supplied values. An empty metadata mapping passes. Require a complete effective-profile schema and strict types. |
| P1-14 | `flashcua_rua/eval_runner.py` | **Serving metadata is incorrectly treated as live evidence.** `probe_serving_endpoint()` merges inventory, file, and live values before verification. Verify live fields independently and compare them against configured expectations. |
| P1-15 | `flashcua_rua/eval_runner.py` | **Single-episode memory guard cannot guarantee termination.** `_ep_monitor()` merely attempts `sess.over = True` and suppresses failures. Always supervise episodes externally and terminate their entire process group at the critical threshold. |
| P1-16 | `flashcua_rua/eval_runner.py` | **Simulator environment can override policy.** `sim_env_file` is path-checked but its contents are handed to upstream `make_session()` without validation. Validate and filter simulator environment assignments, including GPU selection and forbidden-mode variables. |
| P1-17 | `flashcua_rua/summarize.py` | **Resume index and final summarization disagree.** `build_validated_result_index()` silently overwrites duplicate canonical episode keys, while `summarize_run()` raises. Reject duplicates during indexing before any episode is skipped. |
| P1-18 | `flashcua_rua/summarize.py` | **Malformed telemetry can invalidate completed runs.** Resume indexing validates only success and seconds. Final extraction additionally parses tokens, turns, and telemetry, with some conversion failures escaping `allow_corrupt_skip`. Share one strict record validator. |
| P1-19 | `flashcua_rua/eval_runner.py` | **Run fingerprints omit implementation identity.** Changing harness or upstream HexaShell source in place can reuse old results under the same fingerprint. Include source revision/content digests and effective backend identity. |
| P1-20 | `scripts/run_prelaunch_review.sh` | **Review workflow violates the supplied AGENTS.md.** It invokes `codex exec` and has an SSH-based KML review fallback without the mandatory live document reads. Remove CLI-based agent dispatch and use the authorized T3 mechanism. |

### Additional P1 — Streaming validation remains incomplete

**Files:** `flashcua_rua/stream_pipeline.py`, `flashcua_rua/adapters/hexashell_hook.py`

A structured call becomes executable as soon as its accumulated arguments first form a complete JSON object. Later fragments for that same index can change the final arguments or invalidate the call after execution.

Furthermore, duplicate or empty tool-call IDs discovered during reconciliation can leave executed statements without corresponding finalized records.

**Fix:** Introduce explicit per-call lifecycle states covering collection, validation, execution, reconciliation, and finalization. Preserve an execution record even when subsequent protocol validation fails.

## 4. P2 — Conciseness, uniqueness, and maintainability

| File | Finding | Fix |
|---|---|---|
| `flashcua_rua/action_dsl.py` | `Any` is referenced without importing it. Several helpers and constants are unused. | Import `Any` and remove dead code. |
| `flashcua_rua/action_dsl.py` | Static and dynamic gripper classification duplicate logic and can disagree. | Use one canonical classification implementation. |
| `flashcua_rua/config.py` | GPU UUID validation accepts arbitrary strings such as `GPU-x`. | Enforce the actual UUID format and uniqueness. |
| `flashcua_rua/config.py` | `from_ablation_id()` permits conflicting `dual_arm` overrides that `merge_overrides()` rejects. | Centralize benchmark and arm validation. |
| `flashcua_rua/serving_profile.py` | Duplicate fallback ladder, speculative configuration, and profile aliases already exist in `config.py`. | Keep one authoritative registry. |
| `flashcua_rua/serving_profile.py` | `extra_args` can override already-generated profile flags. | Reject duplicate managed flags or normalize them before command construction. |
| `flashcua_rua/stream_pipeline.py` | Duplicate JSON validation, lexical scanning, and fallback definitions increase semantic drift. | Share canonical parsing and validation utilities. |
| `flashcua_rua/context_compressor.py` | Negative `max_hash_cache` can cause deque underflow. | Validate cache capacity during initialization. |
| `flashcua_rua/motion_transport.py` | Unknown transport modes silently follow the foveated branch. JPEG quality is silently capped at 95 despite config accepting 100. | Validate modes and unify quality ranges. |
| `flashcua_rua/vision_cache.py` | Custom `encode_fn` identity is absent from the cache key. | Require a stable encoder signature or bypass caching for anonymous custom encoders. |
| `flashcua_rua/adapters/hexashell_hook.py` | The gateway `ask` wrapper is a no-op. Nonstream Python calls can be compiled twice. | Remove redundant wrapping and reuse validated compiled code. |
| `flashcua_rua/adapters/hexashell_hook.py` | Pre-encoding runs synchronously after dispatch, and `_gw_thinking` entries are never removed. | Measure actual overlap and clean gateway state during teardown. |
| `flashcua_rua/eval_runner.py` | Repeated GPU inventory parsing, endpoint checks, guard loops, and output-directory scans. | Consolidate verification and supervision helpers. |
| `flashcua_rua/summarize.py` | Missing R2 telemetry is reported as zero bytes, making missing measurements indistinguishable from genuine zero transmission. | Report `null` and telemetry coverage. |
| `scripts/run_prelaunch_review.sh` | The review bundle excludes tests and `pyproject.toml`, despite its “Full Repository Source” heading. A negative review still exits successfully when pytest passes. | Include test sources and dependency metadata, and enforce a structured review verdict. |

## 5. Required regression tests before launch

Add the following tests using mocks and isolated CPU-only fixtures:

| Test | Required outcome |
|---|---|
| Noncanonical SHM cache paths and symlink components | Reject before the first filesystem mutation |
| Missing GPU process inventory or empty active UUIDs | Reject launch |
| H200 with self-declared provenance only | Reject launch |
| Truncated structured `@b`, `robot.both`, `robot.arc`, and indirect motion | Zero actuator calls |
| Failed first motion inside a Boolean expression | Zero subsequent motions |
| Dynamic gripper with unsupported keywords | Compile-time rejection |
| Fragmented SSE function names and late argument fragments | Exactly-once execution with valid final records |
| Concurrent cache commits completing out of order | Preserve newest delivered reference |
| Reference eviction during context compression | Next dependent observation becomes a keyframe |
| JPEG payload versus base64 wire size | Distinct, accurate byte counts |
| Duplicate result keys and corrupted telemetry | Consistent resume and summary decisions |
| Critical memory threshold with an unresponsive episode | Entire worker process group terminated |

## Final assessment

The architecture is consistent with a pure-harness, training-free acceleration approach. The supplied pytest run is encouraging, but it does not establish the required runtime isolation and hardware guarantees.

**Release gate: BLOCKED.** Resolve all five P0 findings and the P1 correctness defects before launching formal experiments.
