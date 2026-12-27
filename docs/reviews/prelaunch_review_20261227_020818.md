# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261227_020818`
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

# Pre-launch review — NO-GO

**Verdict: FAIL**

The supplied production source contains launch-blocking defects despite all 240 reported tests passing. The most significant issues concern GPU provenance, shared-memory isolation, and premature robot actuation.

This is a static review of the complete supplied production source and test inventory. I did not independently execute pytest, access KML, or launch GPU workloads.

## 1. Hard-constraint assessment

| Constraint | Verdict | Assessment |
|---|---|---|
| Pure harness, zero training | PASS | No implemented training, optimization, or weight-update pipeline found. |
| Zero prohibited legacy paths | PASS | Prohibited names appear in rejection logic and documentation. No implemented legacy execution pipeline found. |
| Zero `/dev/shm` writes | **FAIL** | Isolation does not cover every startup and subprocess path. |
| Strict no A800 usage | **FAIL** | Endpoint verification and worker revalidation contain fail-open paths. |
| Conciseness, uniqueness, correctness | **FAIL** | Execution-order defects, cache invalidation errors, duplicated logic, and evaluation integrity issues remain. |

`num_speculative_tokens=5` implements n-gram speculative decoding and does not constitute K=5 Best-of-K. The DFlash compatibility probe performs configuration inspection only.

## 2. P0 — Launch blockers

### P0-01 — Live GPU provenance can succeed without a live GPU type

**File:** `flashcua_rua/eval_runner.py`  
**Function:** `probe_serving_endpoint()`

The final provenance predicate is:

```python
live_provenance_ok = bool(live_uuids) and (
    live_cluster in _ALLOWED_CLUSTERS
) and has_active_gpu_evidence
```

It does not require `live_gpu_type` or `live_node_host`. A remote endpoint can supply UUIDs, cluster, and active UUIDs while its GPU type is inherited from static inventory. Strict verification can consequently accept an endpoint without independently establishing its physical GPU model.

**Fix:** Require live GPU type, node identity, cluster, UUIDs, and active binding. Validate their pairing together before setting `provenance_verified=True`. Never substitute static metadata for missing live hardware evidence.

### P0-02 — Workers bypass live serving and SAM3 revalidation

**File:** `flashcua_rua/eval_runner.py`  
**Function:** `_run_single_episode_json_stdin()`

The parent performs strict live verification, but workers only invoke `validate_no_a800_hardware()`. They subsequently enter `_run_single_episode_after_verified()` without repeating the live serving or SAM3 probes.

An endpoint can restart, change its backing GPU, or change its serving profile during a long evaluation.

**Fix:** Invoke `_verify_runtime_endpoints_and_sam3()` inside each worker immediately before creating the session. Compare the resulting hardware and effective serving identity against the parent-approved configuration. Monitor long-running endpoint changes.

### P0-03 — SAM3 provenance is insufficiently bound to the actual endpoint

**File:** `flashcua_rua/eval_runner.py`  
**Functions:** `probe_sam3_endpoint()`, `_candidate_provenance_urls()`

Remote SAM3 verification accepts an explicitly supplied provenance URL without requiring the response to identify the requested SAM3 service and port. Local SAM3 can also pass using reported active UUIDs when no independently verified listening process is found.

The provenance service can therefore describe a different workload.

**Fix:** Require service identity, endpoint host and port, process identity, and active GPU binding. For local endpoints, require verified socket ownership and compute-process evidence. For remote endpoints, require an authenticated allocation or service binding.

### P0-04 — Streaming permits actuator execution before complete argument validation

**File:** `flashcua_rua/stream_pipeline.py`  
**Functions:** `_is_safe_perception_stmt()`, `_is_safe_value_expr()`, `_drain_contiguous()`

`ast.AnnAssign` validates the target and value but ignores the annotation expression.

For example, this statement passes the early-execution classifier:

```python
x: robot.goto(target) = 1
```

In Python execution environments that eagerly evaluate module-level annotations, this can invoke motion before the enclosing tool JSON has been validated.

The classifier also trusts builtin names such as `len` without establishing their current binding in the persistent kernel.

**Fix:** Defer annotated assignments and dynamically resolved Python expressions until complete canonical argument validation. Restrict early execution to explicitly verified perception operations with controlled bindings.

### P0-05 — RIL result reassignment can silently remove a failed grasp guard

**File:** `flashcua_rua/action_dsl.py`  
**Function:** `compile_ril_or_python()`

Consider single-arm RIL:

```python
r = @gr(0)
r = @f("front", "object")
@g(target)
```

`@f` is excluded from `_is_motion_stmt()`. The subsequent RIL-binding branch pops the existing same-scope pending guard for `r` without preserving the earlier grasp result.

The later motion can proceed without checking whether the gripper is holding the object.

**Fix:** Preserve or discharge pending motion and grasp guards before every rebinding, including RIL-to-RIL assignments. Reuse the shadow-result mechanism already implemented for ordinary Python reassignment.

### P0-06 — Zero-SHM isolation begins too late for direct Python entry points

**Files:**

- `flashcua_rua/eval_runner.py`
- `flashcua_rua/summarize.py`
- `flashcua_rua/shm_isolation.py`

Module imports happen before `sys.dont_write_bytecode = True` and environment sanitization. Direct invocation with an inherited `PYTHONPYCACHEPREFIX` resolving into `/dev/shm` can produce bytecode writes before the safety checks execute.

Additionally, normal evaluation performs hardware queries and endpoint verification before installing its in-process Landlock restriction.

**Fix:** Establish the protected execution environment before Python package imports through a common launcher with bytecode disabled, sanitized environment variables, and kernel-enforced isolation. Apply it consistently to evaluation, summarization, and other supported entry points.

### P0-07 — Review launcher violates the supplied AGENTS.md execution rules

**File:** `scripts/run_prelaunch_review.sh`  
**Functions:** `run_astra_review()`, `run_gemini_fallback_review()`

The script launches an external reviewer through `codex exec`, explicitly prohibited by the supplied repository instructions for subtask/session dispatch.

The KML fallback also performs multiple SSH operations after one document-fetch sequence and only checks that the downloaded documents are nonempty. It does not establish that their complete latest instructions have been evaluated before every operation.

**Fix:** Remove CLI-based reviewer delegation. Use the authorized T3 Code delegation mechanism or report the unavailable dependency. Remove the automatic KML fallback unless each operation satisfies the mandatory live-document workflow.

## 3. P1 — Major correctness defects

| ID | Exact file path | Defect and concise fix |
|---|---|---|
| P1-01 | `flashcua_rua/stream_pipeline.py` | A clean iterator EOF without `[DONE]` or a terminal finish reason can trigger raw RIL execution. Require an explicit successful completion signal before executing buffered raw actions. |
| P1-02 | `flashcua_rua/stream_pipeline.py` | Structured tool indices accept negative values, booleans, and coercible non-integers through `int()`. Reject anything except bounded, nonnegative integer indices before reconciliation. |
| P1-03 | `flashcua_rua/stream_pipeline.py` | Structured calls execute statements incrementally after JSON validation without validating the complete Python/RIL program first. A later syntax or macro error can follow an earlier physical action. Compile and syntax-check the complete call before releasing deferred actuation. |
| P1-04 | `flashcua_rua/action_dsl.py` | `_NUMERIC_STR_PREDICATE_TMPL` and `_BOOL_FLAG_PREDICATE_TMPL` disagree with `is_closing_gripper_value()` for some dynamic strings. Generate guards from one canonical classifier and reject ambiguous values. |
| P1-05 | `flashcua_rua/action_dsl.py` | `_can_hoist_nested_macros()` omits `_ril_ph_w` from `guarded_ph`, although nested `@w` calls are hoisted. This can reorder `@w` relative to earlier side effects. Include it in the same evaluation-order analysis or use inline guards. |
| P1-06 | `flashcua_rua/action_dsl.py` | `build_compact_system_prompt()` preserves constraints through an English keyword heuristic. Instructions such as `Keep the gripper upright throughout.` can disappear. Preserve authoritative constraint sections structurally and retain unknown safety instructions. |
| P1-07 | `flashcua_rua/vision_cache.py` | `_lookup_or_encode()` retries after invalidation while reusing an explicit stale `prev_frame`. A second invalidation returns the stale packet with a telemetry marker. Discard stale references and regenerate a keyframe on unresolved invalidation. |
| P1-08 | `flashcua_rua/adapters/hexashell_hook.py` | `_flush_turn_r2_commits()` regenerates a partial foveated packet as a complete keyframe but leaves `was_partial=True`, preventing the replacement from advancing delivered history. Recompute packet completeness after regeneration. |
| P1-09 | `flashcua_rua/adapters/hexashell_hook.py` | A skipped frame can depend on a provisional reference subsequently removed by latest-eight retention. The skip branch never regenerates missing references. Validate reference survival for skipped observations and regenerate when necessary. |
| P1-10 | `flashcua_rua/adapters/hexashell_hook.py` | `_messages_prefix_sig()` excludes `reasoning_content` and other mutable message fields. `_sync_idle_compaction()` reads `snap_rev` without using it. A stale snapshot can overwrite independent updates. Compare complete immutable message snapshots or track mutation revisions per prefix. |
| P1-11 | `flashcua_rua/context_compressor.py` | `schedule_idle_compact()` overwrites `_queued_request` and returns the same future for distinct mutable histories. Intermediate callers can receive completion despite their histories never being processed. Give each request explicit completion or supersession semantics. |
| P1-12 | `flashcua_rua/motion_transport.py` | `is_tcp_motion()` accepts non-finite TCP deltas. NaN comparisons can classify unknown motion as stationary. Reject non-finite values and force conservative motion handling or a keyframe. |
| P1-13 | `flashcua_rua/eval_runner.py` | `--single-episode` returns the child exit status without validating its `result.json` or persisting the same fingerprint metadata as batch evaluation. Apply identical result validation and provenance persistence. |
| P1-14 | `flashcua_rua/eval_runner.py` | `_validate_sim_env_file()` catches malformed shell quoting and can reuse a previous iteration's `parsed_vals`. Reject parsing failures immediately, initialize parsing state per line, and pass validated assignments directly. |
| P1-15 | `flashcua_rua/eval_runner.py`, `flashcua_rua/summarize.py` | A manifest entry containing `"seed": null` is validated as seed zero but returned unchanged. Later `int(None)` fails. Store normalized task, seed, and layout values in each returned manifest entry. |
| P1-16 | `flashcua_rua/serving_profile.py`, `flashcua_rua/eval_runner.py`, `scripts/serve_fast_vllm.sh` | Live verification drops `dtype` during parameter extraction. The sidecar also omits several effective execution parameters, including tensor parallelism and cache configuration. Generate and validate one complete effective serving schema. |
| P1-17 | `scripts/serve_fast_vllm.sh` | The resource guard runs after starting the server, and unexpected guard-helper failures can return success. Execute the guard before launch, fail closed on measurement errors, and supervise sidecar liveness. |
| P1-18 | `scripts/run_prelaunch_review.sh` | The review gate recognizes only selected negative verdict formats. A response containing P0 defects or a differently formatted failure can exit successfully. Require an explicit machine-readable PASS verdict and reject missing or ambiguous verdicts. |
| P1-19 | `scripts/run_prelaunch_review.sh` | Review execution mutates the real Git repository through initialization, configuration, commits, and `git add -A`. Perform review against a read-only source snapshot or isolated temporary Git index. |

## 4. P2 — Maintainability and conciseness

| ID | Exact file path | Recommended cleanup |
|---|---|---|
| P2-01 | `flashcua_rua/action_dsl.py` | Consolidate repeated lexical scanners, argument parsing, and macro expansion. Replace the large indentation-based guard state machine incrementally with AST-based transformations. |
| P2-02 | `flashcua_rua/stream_pipeline.py` | Remove obsolete optional-import fallbacks and duplicated strict JSON and tool-error contracts. Import the canonical implementations from `config.py`. |
| P2-03 | `flashcua_rua/config.py` | Consolidate overlapping forbidden-token regexes and duplicated profile metadata. Use one canonical profile resolver for comparisons. |
| P2-04 | `flashcua_rua/eval_runner.py` | Centralize duplicated GPU inventory parsing, endpoint verification, subprocess management, and memory-monitor implementations. |
| P2-05 | `flashcua_rua/adapters/hexashell_hook.py` | Extract shared streaming/non-streaming turn preparation and finalization logic. Remove unused fields and imports, including unused pre-encoded packet storage. |
| P2-06 | `flashcua_rua/motion_transport.py`, `flashcua_rua/adapters/hexashell_hook.py` | Share the picture limit, visual-token estimation, and camera classification utilities. Distinguish JPEG payload bytes from encoded wire bytes consistently. |
| P2-07 | `flashcua_rua/summarize.py` | Unify result discovery between `glob("*/result.json")` and `rglob("result.json")` so resume and summary operate on identical cohorts. |
| P2-08 | `scripts/serve_fast_vllm.sh` | Move embedded Python provenance, hardware, and resource-monitor implementations into importable, unit-testable package modules. |
| P2-09 | `flashcua_rua/serving_profile.py`, `scripts/serve_fast_vllm.sh` | Remove the unused DFlash compatibility-probe path if no drafter integration is planned. It adds surface area without affecting serving selection. |
| P2-10 | `flashcua_rua/__init__.py` | Derive `__all__` from the lazy export registry to eliminate duplicated export declarations. |

## 5. Required regression tests before launch

At minimum, add coverage for:

- Missing live GPU type and node identity despite valid inventory.
- Endpoint replacement between parent verification and worker startup.
- SAM3 provenance describing a different service or port.
- Truncated streamed arguments containing executable annotations and rebound builtin names.
- Failed grasp followed by RIL result reassignment.
- Direct CLI startup with inherited SHM-backed bytecode configuration, using an isolated test filesystem.
- Two consecutive cache invalidations with an explicit previous frame.
- Latest-eight retention removing the reference of a skipped image.
- Null manifest seeds and single-episode result validation.
- Review output containing P0 findings without a recognized verdict heading.

## Final release gate

| Severity | Findings | Status |
|---|---:|---|
| P0 | 7 | Blocking |
| P1 | 19 | Requires correction |
| P2 | 10 | Cleanup recommended |

**NO-GO.** The supplied 240 passing tests establish useful regression coverage, but they do not establish the hard GPU, shared-memory, and execution guarantees. Resolve the P0 and P1 findings and repeat the strict review before launching experiments.
