# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261227_031553`
- **Backend**: `astra`
- **Host**: `claude-dev-us`
- **Repository**: `/home/linuxuser/flashcua_rua`

## Tracked / Changed Files Snapshot

```text
F  README.md
F  pyproject.toml
F  docs/literature_synthesis.md
F  flashcua_rua/__init__.py
F  flashcua_rua/action_dsl.py
F  flashcua_rua/adapters/__init__.py
F  flashcua_rua/adapters/hexashell_hook.py
F  flashcua_rua/config.py
F  flashcua_rua/context_compressor.py
F  flashcua_rua/eval_runner.py
F  flashcua_rua/motion_transport.py
F  flashcua_rua/serving_profile.py
F  flashcua_rua/shm_isolation.py
F  flashcua_rua/stream_pipeline.py
F  flashcua_rua/summarize.py
F  flashcua_rua/vision_cache.py
F  scripts/run_prelaunch_review.sh
F  scripts/serve_fast_vllm.sh
F  tests/test_action_dsl.py
F  tests/test_context_compressor.py
F  tests/test_hexashell_hook.py
F  tests/test_motion_transport.py
F  tests/test_serving_and_summarize.py
F  tests/test_stream_pipeline.py
```

## Review Output

# Strict pre-launch code review

**Launch recommendation — NO-GO**

The supplied pytest run reports **247 passed**, but static inspection of the complete production source identifies unresolved launch blockers.

| Severity | Findings | Release impact |
|---|---:|---|
| P0 | 4 | Hard-constraint violations or insufficient enforcement |
| P1 | 10 | Execution correctness, verification, or evaluation integrity |
| P2 | 6 | Maintainability, robustness, and efficiency |
| **Total** | **20** | **Blocked** |

This review uses the supplied source, pytest output, and test inventory. I did not independently execute tests, access KML servers, or launch GPU workloads.

## 1. Hard-constraint assessment

| Constraint | Status | Assessment |
|---|---|---|
| Pure harness, zero model training | PASS | No implemented training loop, optimizer, gradient update, or learned drafter training found. |
| Zero prohibited legacy paths | PASS | No implemented legacy execution path found. Forbidden identifiers predominantly appear in rejection logic and documentation. |
| Zero `/dev/shm` writes | FAIL | Bootstrap and isolation enforcement have gaps. |
| Strict no A800 usage | FAIL | Hardware verification and endpoint provenance can accept insufficient evidence. |
| Conciseness, uniqueness, correctness | FAIL | Execution-order defects, provenance inconsistencies, and substantial duplicated logic remain. |

The configured five-token n-gram speculative decoding is compatible with the stated constraints. It does not implement five-candidate Best-of-K selection or train a drafter.

The R4 external review gate is accepted as explicitly authorized and is not classified as T3 Code subtask delegation.

---

## 2. P0 findings

### P0-01 — Python bytecode can be written before isolation

**Files**

- `flashcua_rua/__init__.py`
- `flashcua_rua/eval_runner.py`
- `flashcua_rua/summarize.py`
- `flashcua_rua/shm_isolation.py`

Setting `sys.dont_write_bytecode = True` inside the package cannot prevent Python from generating bytecode while initially loading that package.

An inherited `PYTHONPYCACHEPREFIX` pointing into shared memory can therefore cause writes before the package executes its rejection logic. The CLI self-wrapping logic also runs after interpreter startup and module imports.

**Fix:** Establish the safe environment and kernel isolation before starting the application interpreter. Require `-B` through supported launch entry points and validate inherited cache paths before Python startup.

### P0-02 — Landlock policy can grant unintended shared-memory write access

**File:** `flashcua_rua/shm_isolation.py`

**Location:** `_LANDLOCK_C_SOURCE`, `add_dir_children_except()`

The Landlock implementation resolves directory entries with `realpath()` and grants broad writable permissions to resolved paths that are neither the protected target nor its ancestors.

It does not explicitly exclude resolved descendants of the protected target. Landlock permissions are additive, so a separate writable grant can undermine the intended read-only restriction.

The read-only mount verification also examines the mount covering `/dev/shm` without checking writable nested mounts.

**Fix:** Exclude the entire protected subtree from writable grants, reject unexpected filesystem aliases, and verify nested mount permissions. Prefer a recursively read-only mount namespace where supported.

### P0-03 — Remote GPU provenance is insufficiently bound to the actual serving endpoint

**Files**

- `flashcua_rua/eval_runner.py`
- `flashcua_rua/config.py`

**Locations:** `_candidate_provenance_urls()`, `_fetch_live_provenance()`, `_validate_provenance_binding()`, `probe_serving_endpoint()`, `_verify_yinhe_scheduler_proof()`

Remote hardware verification accepts reported GPU names, UUIDs, active UUIDs, PID values, and scheduler-proof strings without independently establishing that they describe the process serving the requested endpoint.

Specific gaps include:

- An explicitly configured provenance URL can refer to a different host.
- Reading `/models` and provenance from separate services does not establish process identity.
- Remote PID validation checks only that the PID is a positive integer.
- Yinhe scheduler proof is accepted through substring matching.
- Remote serving `endpoint_host` is not consistently compared against the requested API host.

Consequently, an allowed GPU reported by an unrelated service could incorrectly certify a disallowed serving endpoint.

**Fix:** Require trusted, independently verified endpoint-to-process-to-GPU bindings. Bind provenance to the actual serving address, model, allocation identity, node, and active GPU UUIDs. Reject unverifiable remote endpoints.

### P0-04 — Streaming prevalidation permits execution before canonical JSON validation

**File:** `flashcua_rua/stream_pipeline.py`

**Locations:** `_is_safe_value_expr()`, `_is_direct_perception_call()`, `_is_safe_perception_stmt()`, `_drain_contiguous()`

The early-dispatch classifier treats ordinary variable references, subscriptions, arithmetic expressions, and internal-looking perception function names as safe.

These operations are not necessarily side-effect-free in a persistent Python kernel. Previously bound objects and callable aliases can execute arbitrary behavior.

Consequently, malformed or truncated structured tool arguments can produce effects before the complete JSON object passes validation.

**Fix:** Buffer executable Python until canonical JSON and Python syntax validation succeed. If early perception dispatch is essential, expose a separate restricted perception interface with validated literal arguments and immutable callable bindings.

---

## 3. P1 findings

### P1-01 — Verified serving profiles conflict with live timestamps

**Files**

- `flashcua_rua/eval_runner.py`
- `flashcua_rua/serving_profile.py`

**Locations:** `probe_serving_endpoint()`, `run_provenance_sidecar()`

The sidecar regenerates `generated_at` on every request. The evaluation runner includes `generated_at` in `_extract_serving_params()` and compares configured and live fields for exact equality.

The static profile timestamp and live response timestamp will ordinarily differ, causing valid serving deployments to fail strict verification.

**Fix:** Check freshness independently and exclude volatile timestamps from configuration equality comparisons.

### P1-02 — Worker provenance comparison silently omits critical identity fields

**File:** `flashcua_rua/eval_runner.py`

**Locations:** `probe_serving_endpoints()`, `_build_expected_provenance()`, `_assert_expected_provenance_matches()`

Aggregate serving results omit several fields consumed by `_build_expected_provenance()`:

- `gpu_uuids`
- `cluster`
- `node_host`
- `vllm_pid`

These fields consequently become empty or `None`, disabling the corresponding worker comparisons.

**Fix:** Build expected provenance from the selected endpoint's individual `per_endpoint` record. Require all mandatory identity fields before dispatch.

### P1-03 — Local socket ownership verification can succeed without ownership evidence

**Files**

- `flashcua_rua/eval_runner.py`
- `flashcua_rua/serving_profile.py`

**Locations:** `_verify_local_vllm_pid_ownership()`, `_proc_net_tcp_has_listening_port()`, `check_live_vllm_gpu_binding()`

`/proc/<pid>/net/tcp` describes sockets visible in the process's network namespace. It does not establish ownership by that PID.

The evaluation fallback accepts same-UID, same-namespace evidence when descriptor inspection fails. The serving helper can also succeed when no process descriptor directory is readable.

**Fix:** Require positive process-tree ownership of the listening socket or a trusted supervisor-provided binding. Fail verification when ownership cannot be established.

### P1-04 — Raw RIL dry compilation does not validate executable syntax

**File:** `flashcua_rua/stream_pipeline.py`

**Location:** `StreamPipeline.run_streaming_turn()`, raw fallback prevalidation

The raw execution path calls `dry_compiler.compile_next()` but never parses or compiles every returned Python statement before dispatch.

The compiler can return malformed Python unchanged. An earlier valid motion can execute before a later malformed statement fails.

Structured tool calls already perform stronger full-code syntax validation.

**Fix:** Compile and syntax-check the entire raw execution plan before dispatching its first statement. Execute the validated plan directly.

### P1-05 — Explicit attribute inspection can suppress required RIL guards

**File:** `flashcua_rua/action_dsl.py`

**Location:** `compile_ril_or_python()`, `explicit_pred_after` and `explicit_len_before`

Expressions accessing `.ok`, `.holding`, or appearing inside `len(...)` bypass inline guard injection regardless of whether the result controls subsequent execution.

For example:

```python
print(@gr(0).ok)
@g(target)
```

The printed status does not establish a successful grasp, and the compiler creates no pending grasp guard for that expression.

**Fix:** Exempt only verified control-flow success predicates. Preserve required motion and holding checks for expressions that merely inspect or display status.

### P1-06 — Conditional expression guards can execute too late

**File:** `flashcua_rua/action_dsl.py`

**Location:** `compile_ril_or_python()`, `embedded_pending`

Certain conditional-expression macros receive a temporary assignment and a deferred guard.

For example:

```python
robot.goto(@m(target) if enabled else fallback)
```

The enclosing motion can receive the failed measurement before the deferred guard is registered.

**Fix:** Apply expression-level guards inside the selected conditional branch before returning its value to the enclosing call.

### P1-07 — Streaming execution loses guard continuity across deferred calls

**Files**

- `flashcua_rua/stream_pipeline.py`
- `flashcua_rua/adapters/hexashell_hook.py`

**Locations:** `_compile_with_history()`, `_run_streaming_loop()`, `_make_episode_answer_wrapper()`

The streaming compiler maintains turn-level history inside `StreamPipeline`. After a non-Python tool creates a dispatch barrier, subsequent Python calls are handled through `_answer()` using a separate compiler or no cumulative compiler.

This loses pending guards from earlier streamed statements.

**Fix:** Maintain a single per-turn compiler shared by streaming execution and deferred Python execution. Preserve its state through reconciliation.

### P1-08 — Result stamping accepts records rejected by strict summarization

**Files**

- `flashcua_rua/eval_runner.py`
- `flashcua_rua/summarize.py`

**Locations:** `_validate_and_stamp_episode_result()`, `_extract_episode_record()`, `validate_result_payload()`

The runner uses `int(raw_seed)` during matching, allowing fractional numeric seeds to be truncated. The summarizer rejects floats.

The stamping function validates only `success` and `seconds` before writing run metadata. Invalid token counts, telemetry, and other malformed fields can therefore be stamped as valid.

**Fix:** Use one canonical episode-record validator for stamping, resume indexing, and summarization. Validate the entire record before persisting metadata.

### P1-09 — R4 gate can accept contradictory review output

**File:** `scripts/run_prelaunch_review.sh`

**Location:** Final embedded Python verdict parser

The gate detects only selected P0/P1 heading and table formats. Ordinary findings such as bullet-form severity labels are not reliably recognized.

It also accepts a positive verdict found anywhere in the response, provided the negative verdict matches none of its supported patterns.

**Fix:** Require a single machine-readable final verdict with explicit integer severity counts. Reject malformed, ambiguous, or contradictory responses and require both P0 and P1 counts to equal zero.

### P1-10 — Resource monitoring fails open when measurements fail

**File:** `flashcua_rua/eval_runner.py`

**Locations:** `_read_cgroup_ram_pct()`, `read_mem_shm_pct()`, `_snapshot_shm_entries()`, `detect_forbidden_shm_writes()`

Measurement failures are frequently converted to zero utilization or empty observations.

A monitoring failure can therefore make resource usage appear healthy and prevent the required 85% warning or 95% termination.

The serving-side resource guard already follows a stricter approach.

**Fix:** Treat unavailable mandatory measurements as guard failures. Share validated resource measurement logic between serving and evaluation, and perform a successful initial check before episode creation.

---

## 4. P2 findings

| ID | Exact file path | Defect | Concise fix |
|---|---|---|---|
| P2-01 | `flashcua_rua/action_dsl.py` | The compiler combines lexical scanning, AST extraction, control-flow tracking, temporary allocation, guard generation, and prompt compaction in one oversized module. | Separate parsing, transformation, guard analysis, and prompt construction. |
| P2-02 | `flashcua_rua/context_compressor.py` | Superseded futures are resolved while holding `_sched_lock`. Synchronous future callbacks that re-enter the scheduler can deadlock. | Remove superseded requests under the lock and resolve their futures after releasing it. |
| P2-03 | `flashcua_rua/motion_transport.py` | `TransportPacket.wire_bytes` contains JPEG payload length, while adapter telemetry uses encoded data-URI length. | Define separate `jpeg_payload_bytes` and `wire_bytes` fields consistently throughout transport and telemetry. |
| P2-04 | `flashcua_rua/vision_cache.py` | `_lookup_or_encode()` returns a stale custom-encoder packet after concurrent invalidation, marked only through telemetry. | Require a fresh custom encoding or return an explicit invalidation result that callers must handle. |
| P2-05 | `flashcua_rua/config.py`, `flashcua_rua/eval_runner.py`, `flashcua_rua/serving_profile.py`, `flashcua_rua/shm_isolation.py`, `flashcua_rua/summarize.py` | Environment validation, path checks, GPU inventory parsing, process-tree traversal, and provenance normalization overlap substantially. | Consolidate each policy into one authoritative implementation and retain minimal startup safeguards. |
| P2-06 | `tests/test_motion_transport.py` | The supplied inventory lists `test_round40_nonfinite_tcp_delta_forces_keyframe_and_shared_camera_wire_utils` twice. Duplicate module-level function names cause the earlier definition to be overwritten. | Rename or merge the duplicate tests and add an AST-based duplicate-test-name check. |

---

## 5. Module-level disposition

| Module | Status | Primary concern |
|---|---|---|
| `flashcua_rua/config.py` | BLOCKED | Remote hardware provenance |
| `flashcua_rua/action_dsl.py` | BLOCKED | Guard completeness and evaluation order |
| `flashcua_rua/context_compressor.py` | Conditional | Scheduler callback locking |
| `flashcua_rua/stream_pipeline.py` | BLOCKED | Premature execution and incomplete validation |
| `flashcua_rua/motion_transport.py` | Conditional | Transport accounting consistency |
| `flashcua_rua/vision_cache.py` | Conditional | Custom encoder invalidation |
| `flashcua_rua/serving_profile.py` | BLOCKED | Socket ownership and metadata consistency |
| `flashcua_rua/adapters/hexashell_hook.py` | BLOCKED | Deferred execution guard continuity |
| `flashcua_rua/eval_runner.py` | BLOCKED | Hardware binding, monitoring, and result validation |
| `flashcua_rua/summarize.py` | BLOCKED | Bootstrap protection and validator consistency |
| `flashcua_rua/shm_isolation.py` | BLOCKED | Filesystem isolation completeness |
| `scripts/serve_fast_vllm.sh` | BLOCKED | Depends on incomplete isolation and provenance enforcement |
| `scripts/run_prelaunch_review.sh` | BLOCKED | Verdict parsing robustness |
| `pyproject.toml` | PASS | No prohibited training dependencies identified |

## 6. Required regression coverage before release

The existing 247 passing tests are useful evidence of covered behavior. The following additional regression cases are required to close the identified blockers.

1. **Interpreter bootstrap** — Verify bytecode suppression is established before package loading.
2. **Filesystem isolation** — Verify protected subtree aliases and nested writable mounts cannot receive write permissions.
3. **Hardware provenance** — Reject unrelated sidecars, mismatched endpoint addresses, and missing positive socket ownership.
4. **Serving integration** — Verify static profile metadata and refreshed live timestamps coexist successfully.
5. **Worker provenance** — Verify replacement of a serving PID, node, cluster, or GPU UUID invalidates dispatch.
6. **Streaming execution** — Verify malformed structured arguments cannot trigger side effects through persistent-kernel objects.
7. **RIL guards** — Verify embedded conditional measurements and status-only grasp inspections cannot bypass guards.
8. **Evaluation integrity** — Verify stamping, resume, and summarization accept and reject identical payloads.
9. **Resource monitoring** — Verify unavailable RAM or shared-memory measurements abort execution.
10. **External gate** — Verify contradictory verdicts and unconventional P0/P1 formatting fail closed.

## Final decision

The implementation substantially satisfies the pure-harness and prohibited-legacy-path requirements. However, the zero-shared-memory-write guarantee and strict hardware restrictions are insufficiently enforced. Independent execution correctness defects also remain.

With **4 P0 and 10 P1 findings**, the pre-launch acceptance criterion is not met.

Verdict: FAIL
