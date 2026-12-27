# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261227_034237`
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
F  scripts/run_eval.sh
F  scripts/run_prelaunch_review.sh
F  scripts/run_summarize.sh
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

**Verdict — FAIL. Launch must remain blocked.**

The supplied test run reports **254 passed**, but several critical execution paths remain incorrect or insufficiently enforced.

This is a static review of the supplied production source and test inventory. I did not independently execute pytest, access KML servers, launch GPU workloads, or invoke external reviewers.

## 1. Hard-constraint assessment

| Constraint | Assessment | Finding |
|---|---|---|
| Pure harness, zero training | Conditional pass | No implemented training pipeline found. External execution boundaries remain insufficiently restricted. |
| Zero prohibited legacy paths | Conditional pass | No implemented legacy decision or Best-of-K pipeline found. Environment and executable validation have gaps. |
| Zero `/dev/shm` writes | **FAIL** | Bootstrap, path resolution, isolation and review-gate gaps prevent an unconditional guarantee. |
| Strict no A800 | **FAIL** | Hardware provenance and simulator device binding remain insufficiently enforced. |
| Conciseness, uniqueness and correctness | **FAIL** | Launch, action safety, streaming, cache consistency and evaluation integrity defects remain. |

The five speculative tokens in the n-gram serving profile implement inference-time speculative decoding. They do not constitute K=5 Best-of-K or drafter training.

The R4 external review gate is assessed as an authorized review mechanism. Its Astra/Gemini invocation is **not counted as a delegation violation**.

---

## 2. P0 — Critical launch blockers

### P0-01 — Mount isolation destroys the command being executed

**Files**
- `flashcua_rua/shm_isolation.py`
- `scripts/serve_fast_vllm.sh`

`_UNSHARE_RO_SHM_SHELL` parses mount records with `set -- $_mi`. This replaces the shell's original positional arguments. The subsequent `exec "$@"` receives fields from the last mount record.

The availability probe uses a hardcoded Python command and can succeed despite the broken production execution path. The serving launcher duplicates the same defect.

**Fix:** Parse mount fields into dedicated variables without modifying positional arguments. Test the actual wrapped command with multiple arguments on the unshare backend.

### P0-02 — Zero-SHM isolation does not cover all filesystem aliases

**Files**
- `flashcua_rua/__init__.py`
- `flashcua_rua/config.py`
- `flashcua_rua/shm_isolation.py`
- `flashcua_rua/summarize.py`

The Python path checks compare against the literal `/dev/shm` prefix. The Landlock implementation explicitly supports `/dev/shm` resolving to `/run/shm`, but the Python validators do not consistently recognize that physical target.

Additionally, `reject_dev_shm_path()` checks the original string before expanding `~`, then returns the expanded path without validating it again. Bootstrap directory creation can occur before kernel enforcement.

**Fix:** Centralize path validation, expand user paths first, compare against the actual resolved SHM root, and reject writable mount aliases before any directory or artifact creation.

### P0-03 — Remote GPU provenance is self-reported

**Files**
- `flashcua_rua/config.py`
- `flashcua_rua/eval_runner.py`
- `flashcua_rua/serving_profile.py`

`_verify_yinhe_scheduler_proof()` accepts unsigned JSON or a textual mountinfo record. The mountinfo alternative does not bind the proof to a particular node or GPU UUID.

Remote serving and SAM3 verification also accept endpoint-reported GPU names, UUIDs, PIDs and active GPU lists without independently authenticated hardware evidence.

A disallowed backend can therefore be represented as an allowed backend in consistent metadata.

**Fix:** Require authoritative scheduler or infrastructure inventory that binds the actual endpoint, node, GPU UUIDs and GPU type. Reject unverifiable remote endpoints.

### P0-04 — Simulator GPU selection is not bound to the verified physical GPU

**File:** `flashcua_rua/eval_runner.py`

`_configure_episode_env()` sets `CUDA_VISIBLE_DEVICES` to a verified UUID but sets `MUJOCO_EGL_DEVICE_ID` and `HEXASHELL_EGL_DEVICE` to the original numeric GPU index.

`_run_single_episode_after_verified()` also passes that original index as `egl`. The runner never verifies that the simulator's effective rendering device corresponds to the approved UUID.

On mixed-hardware systems, CUDA visibility and EGL device enumeration can select different devices.

**Fix:** Resolve EGL device identity against the verified physical UUID, validate the effective simulator device, and reject ambiguous mappings before creating a session.

### P0-05 — Direct gripper predicates bypass mandatory holding checks

**File:** `flashcua_rua/action_dsl.py`

`_macro_span_expr_context()` exempts direct `.ok`, `.holding` and `len()` predicates from inline guards without verifying that the predicate proves the full success condition.

For example:

```python
if @gr(0).ok:
    @g(target)
```

A successful gripper operation with `holding=False` can reach the subsequent motion. No pending gripper result is retained for an additional check.

**Fix:** Make predicate exemptions specific to the operation and required postconditions. Require both successful closure and confirmed holding before dependent motion.

### P0-06 — Early streaming execution trusts mutable Python bindings

**File:** `flashcua_rua/stream_pipeline.py`

`_classify_safe_perception_stmt()` identifies safe calls by syntactic names such as `robot.find`. The persistent kernel can retain modified bindings or methods from earlier statements or turns.

The classifier also treats `_ril_f`, `_ril_m` and similar names as authentic macro placeholders whenever the statement contains an `@` character.

Consequently, syntactic classification alone cannot establish that an early call is read-only.

**Fix:** Execute early perception exclusively through immutable, harness-owned dispatch capabilities. Defer arbitrary Python execution until complete argument and code validation.

### P0-07 — Raw assistant text can trigger unrelated executable Python

**Files**
- `flashcua_rua/stream_pipeline.py`
- `flashcua_rua/adapters/hexashell_hook.py`

`_select_needed_python_stmts()` retains every statement classified as `is_guard_or_effect`, including unrelated calls, imports and other executable statements.

`_flush_trailing_compound_ril()` similarly retains arbitrary nonconstant statements. The nonstreaming raw fallback can promote an entire assistant response into a Python tool call when RIL expansion changes the text.

A single recognized macro can therefore authorize unrelated executable content in ordinary assistant text.

**Fix:** Restrict raw fallback to explicit RIL and a narrowly defined set of necessary, side-effect-free dependencies and guards. Require canonical Python tool calls for general Python execution.

### P0-08 — External execution paths bypass the pure-harness allowlist

**Files**
- `flashcua_rua/eval_runner.py`
- `scripts/serve_fast_vllm.sh`
- `flashcua_rua/serving_profile.py`

Arbitrary episode scripts are correctly blocked by an empty digest allowlist. Comparable restrictions are absent for `--sim-python`, `--hexashell-root`, inherited `PYTHONPATH`, `--python-bin` and `HELPER_PY`.

In the serving launcher, the selected helper executable can run before hardware validation. The evaluation runner imports external backend code directly from configurable locations.

The supplied source contains no training implementation, but these execution boundaries prevent enforcement of an unconditional pure-harness guarantee.

**Fix:** Pin reviewed backend roots and executable identities, sanitize interpreter startup paths, and establish isolation and hardware validation before invoking workload-controlled executables.

---

## 3. P1 — High-priority correctness defects

### P1-01 — H200 launcher emits an incompatible provenance proof

**Files**
- `flashcua_rua/serving_profile.py`
- `flashcua_rua/config.py`
- `scripts/serve_fast_vllm.sh`

`extract_validated_hardware_fields()` generates strings such as:

```text
fuse.aliyun-alinas-efc:/mnt/project/humanoid-vla
```

`_verify_yinhe_scheduler_proof()` accepts a structured JSON object or a complete mountinfo record. The generated abbreviated string satisfies neither format.

Because a nonempty invalid proof prevents mountinfo fallback, the launcher's own H200 metadata can fail evaluation.

**Fix:** Preserve and transmit a validated proof in the exact canonical format accepted by the verifier.

### P1-02 — Live timestamp validation is discarded

**Files**
- `flashcua_rua/eval_runner.py`
- `flashcua_rua/serving_profile.py`

`_extract_serving_params()` omits `generated_at`. Consequently, `verify_live_serving_params()` generally receives no timestamp and skips its 600-second freshness check.

The runner's separate timestamp parser also accepts nonfinite numeric values, allowing an invalid `NaN` timestamp to evade ordinary age comparisons.

**Fix:** Preserve and require live timestamps, reuse the finite timestamp parser, and apply one consistent freshness policy.

### P1-03 — Local socket ownership can be accepted without direct proof

**File:** `flashcua_rua/eval_runner.py`

`_verify_local_vllm_pid_ownership()` accepts the `landlock_ptrace_blocked` fallback using matching user IDs, a reported socket inode and `NoNewPrivs`.

Those conditions do not establish that the claimed process owns the listening socket. `NoNewPrivs` alone also does not establish Landlock enforcement.

**Fix:** Require positive socket-to-process ownership through an authoritative local verifier. Fail closed when that evidence is unavailable.

### P1-04 — Simulator environment validation is not applied to execution

**File:** `flashcua_rua/eval_runner.py`

`_parse_sim_env_assignments()` produces validated assignments, but `_validate_sim_env_file()` discards them. The original file path is subsequently supplied to `make_session()`.

This permits validation and execution to use different file contents or parsing semantics.

**Fix:** Pass the validated assignments directly or materialize a private immutable environment file from the validated mapping.

### P1-05 — Resource monitoring can silently fall back to incorrect limits

**File:** `flashcua_rua/serving_profile.py`

`check_pod_resource_guard()` treats cgroup read failures and unlimited limits similarly. It can silently fall back to host memory statistics when the actual container limit is unavailable.

Missing `MemAvailable` also defaults to total memory, producing an apparent zero usage.

**Fix:** Discover the effective cgroup, distinguish unlimited limits from read failures, and abort when the effective resource boundary cannot be established.

### P1-06 — Single-episode interruption can leave workers running

**File:** `flashcua_rua/eval_runner.py`

The single-episode branch starts a new process session but lacks the batch branch's signal handling and unconditional worker termination.

An interruption during `communicate()` can remove the child from `procs_se` while its process group remains running.

**Fix:** Use one shared subprocess supervisor with signal-safe cancellation and unconditional process-group cleanup.

### P1-07 — Server descendants can survive normal leader exit

**File:** `scripts/serve_fast_vllm.sh`

After a ready server exits, the script waits for the leader and immediately clears `ACTIVE_PID`.

The exit cleanup subsequently lacks the process-group identifier required to terminate surviving descendants.

**Fix:** Retain the process-group ID until all descendants have been terminated and verified absent.

### P1-08 — Structured streaming accepts incomplete terminal states

**File:** `flashcua_rua/stream_pipeline.py`

Explicit completion is required for raw fallback but not for structured tool calls. A structured call can execute as soon as its JSON object closes, and an unexpected EOF can subsequently produce a successful turn.

Additional terminal conditions such as non-success finish reasons are insufficiently classified.

**Fix:** Require an accepted terminal event for successful turn completion. Reconcile already-executed statements as partial execution on unexpected EOF or abnormal termination.

### P1-09 — Persistent-kernel restart does not halt remaining statements

**File:** `flashcua_rua/adapters/hexashell_hook.py`

`exec_stmt()` records `restarted` but excludes it from the `ok` calculation.

After a kernel restart, subsequent statements can run with missing variables, lost perception results or invalid cumulative guard state.

**Fix:** Treat kernel restart as a hard turn barrier and reset compiler and runtime bindings before retrying.

### P1-10 — Deferred streaming calls lose structured failure semantics

**File:** `flashcua_rua/adapters/hexashell_hook.py`

The nonstreaming loop handles mapping-valued tool results explicitly. The streaming loop passes deferred `ep._answer()` results directly to `_TOOL_ERROR_RE.search()`.

A mapping result can cause `TypeError`, while a failure represented only by structured status can escape text-based detection.

**Fix:** Use one shared outcome normalizer for streaming, deferred and nonstreaming calls.

### P1-11 — Rejected finish calls can terminate an episode

**File:** `flashcua_rua/adapters/hexashell_hook.py`

`_run_nonstream_loop()` sets `finished_in_turn` whenever the requested function name is `finish`, even if execution failed and `ep.finish` remains unset.

**Fix:** End an episode only after explicit successful finish confirmation.

### P1-12 — Nonstreaming raw RIL is compiled twice

**File:** `flashcua_rua/adapters/hexashell_hook.py`

`_run_nonstream_loop()` calls `compile_next(reply.text)` to build a synthetic Python call and subsequently sends the already-compiled output through `_validate_python_call_structured()` using the same cumulative compiler.

This duplicates compiler-history processing and can introduce unintended guards or rebinding behavior.

**Fix:** Cache the first validated compilation and consume it directly during `_answer()`.

### P1-13 — Statement boundary marker can corrupt cumulative compilation

**Files**
- `flashcua_rua/action_dsl.py`
- `flashcua_rua/stream_pipeline.py`

`compile_cumulative_statement()` splits compiled output using a fixed textual marker and selects the last matching line.

The same marker can occur in user comments or multiline strings, causing statements or injected guards to be omitted.

**Fix:** Use structural source spans or compiler-owned statement identifiers that cannot collide with user text.

### P1-14 — RIL argument validation accepts conflicting bindings

**File:** `flashcua_rua/action_dsl.py`

`_validate_macro_args_ast()` converts keyword pairs into a dictionary before checking all duplicate and mutually exclusive bindings.

Examples include multiple target aliases in `@g`, positional and keyword camera assignments in `@m`, and excessive bindings in `@b`.

**Fix:** Define canonical argument schemas for each macro and reject duplicate keywords, alias collisions, positional conflicts and invalid cardinality before expansion.

### P1-15 — Prompt compression can remove authoritative instructions

**File:** `flashcua_rua/action_dsl.py`

`build_compact_system_prompt()` removes narrative-section lines using keyword heuristics and globally deduplicates normalized lines.

Operational requirements written outside recognized headings or using unrecognized vocabulary can disappear. Whitespace normalization also destroys indentation-sensitive examples.

**Fix:** Preserve all authoritative content by default. Remove only explicitly identified optional prose and retain structured code blocks intact.

### P1-16 — Delta transport commits unseen image regions

**Files**
- `flashcua_rua/motion_transport.py`
- `flashcua_rua/vision_cache.py`
- `flashcua_rua/adapters/hexashell_hook.py`

A delivered `delta_roi` contains only a crop, yet `_flush_turn_r2_commits()` and `commit_delivered()` advance the reference history to the entire current image.

Changes outside the transmitted crop can enter the internal reference without ever reaching the model. Homography compensation increases this discrepancy because the actual transformation is not transmitted to reconstruct the reference.

**Fix:** Maintain a reference corresponding to the delivered visual information, update only represented regions, and force a keyframe when reconstruction cannot be guaranteed.

### P1-17 — Camera reference retention does not track exact dependencies

**Files**
- `flashcua_rua/context_compressor.py`
- `flashcua_rua/adapters/hexashell_hook.py`

Reference validation primarily tracks camera names and inferred captions. A live picture from a camera does not prove that the particular keyframe required by a delta remains available.

Compaction can also preserve a delta after removing its actual reference.

**Fix:** Assign explicit frame IDs, parent-reference IDs and view types. Validate dependency closure after trimming, compaction and latest-eight retention.

### P1-18 — Cache invalidation retry can overwrite newer history

**File:** `flashcua_rua/vision_cache.py`

`_lookup_or_encode()` allocates a new sequence number on each retry. An older request interrupted by invalidation can retry after a newer frame is committed and receive a larger sequence number.

It can then overwrite the newer delivered reference with an older image. The supplied `step_id` is discarded.

**Fix:** Allocate one immutable request sequence before retrying and reject commits older than the latest delivered frame or generation.

### P1-19 — Mutable frame buffers can invalidate cache-key correctness

**File:** `flashcua_rua/vision_cache.py`

`_prepare_image()` and `_ensure_rgb_uint8()` can return the original contiguous array. Hashing occurs before encoding outside the lock.

If a simulator reuses or mutates that buffer, the cached packet can contain pixels different from those represented by its key.

**Fix:** Capture immutable current-frame and reference snapshots before hashing and encoding.

### P1-20 — Episode output paths are insufficiently constrained

**Files**
- `flashcua_rua/eval_runner.py`
- `flashcua_rua/summarize.py`

Manifest tasks are coerced to strings and interpolated directly into log filenames. Path separators and traversal components are unrestricted.

The existing path check rejects SHM destinations but does not ensure that generated logs remain under `out_dir`.

**Fix:** Require valid string task identifiers, encode them into safe filenames, and enforce resolved output-directory containment.

### P1-21 — Resume fingerprints omit effective execution dependencies

**File:** `flashcua_rua/eval_runner.py`

`compute_run_fingerprint()` hashes HexaShell sources only when an explicit root is supplied. It records the simulator interpreter path without immutable interpreter or environment identity.

For multi-GPU runs, it fingerprints the first effective SAM3 URL even though workers can use different SAM3 services.

**Fix:** Fingerprint the resolved backend, environment identity and every effective serving/SAM3 configuration used by the run.

### P1-22 — Summary accepts incomplete episode identities

**File:** `flashcua_rua/summarize.py`

`_extract_episode_record()` permits missing tasks and seeds, silently assigns a default benchmark, and accepts missing token counters as zero.

`summary_run`'s actual implementation, `summarize_run()`, can consequently include records with insufficient identity or mix benchmarks when no expected benchmark is supplied.

**Fix:** Require canonical task, seed and benchmark identity for strict evaluation. Reject mixed benchmarks unless explicitly requested.

### P1-23 — Telemetry persistence failures are silently ignored

**Files**
- `flashcua_rua/adapters/hexashell_hook.py`
- `flashcua_rua/eval_runner.py`
- `flashcua_rua/summarize.py`

The wrap-up hook suppresses exceptions from `rec.write_json()`. Episode stamping accepts a valid `result.json` without requiring telemetry.

The runner can therefore report successful completion despite incomplete acceleration measurements.

**Fix:** Require valid telemetry for harness evaluations, propagate persistence errors, and prevent incomplete episodes from being marked resumable.

### P1-24 — Review gate does not evaluate an immutable source snapshot

**File:** `scripts/run_prelaunch_review.sh`

The script captures workspace status, executes pytest against the working tree, and subsequently reads production sources directly from that tree.

The tested source and reviewed source can differ. On macOS, non-destructive synchronization can also retain obsolete production files on the VPS.

**Fix:** Build a versioned, content-addressed snapshot in a fresh directory. Run tests and construct the review bundle from that same snapshot. Record its digest in the transcript.

### P1-25 — Review bootstrap is outside comprehensive SHM isolation

**File:** `scripts/run_prelaunch_review.sh`

The script performs filesystem setup, workspace inspection, selected Python invocations and transcript writes outside the kernel wrapper.

`resolve_realpath()` can return the original unresolved input after resolution failure, weakening the path guarantee.

**Fix:** Run the complete review supervisor under verified isolation after minimal trusted bootstrap. Reject unresolved destinations and validate remote destinations on the remote host before synchronization.

---

## 4. P2 — Maintainability, measurement and robustness defects

| ID | Exact file path | Defect and concise fix |
|---|---|---|
| P2-01 | `flashcua_rua/__init__.py`, `flashcua_rua/config.py`, `flashcua_rua/shm_isolation.py` | Three copies of early SHM validation and environment policy can diverge. Extract a dependency-light bootstrap module. |
| P2-02 | `flashcua_rua/eval_runner.py`, `flashcua_rua/serving_profile.py` | Duplicate GPU inventory, socket, timestamp and process-tree helpers have differing semantics and return ordering. Consolidate them into typed shared helpers. |
| P2-03 | `flashcua_rua/action_dsl.py` | Static and generated dynamic gripper classifiers duplicate complex logic. Generate both from one canonical classifier representation. |
| P2-04 | `flashcua_rua/action_dsl.py`, `flashcua_rua/stream_pipeline.py` | Multiple independent Python lexical scanners disagree on macro recognition, strings and comments. Share a tokenizer and structural macro parser. |
| P2-05 | `flashcua_rua/stream_pipeline.py` | Repeated cumulative compilation, rescanning and AST parsing produce substantial superlinear processing overhead. Retain incremental lexical and compiler state. |
| P2-06 | `flashcua_rua/context_compressor.py` | `close()` clears worker state before an active worker necessarily finishes. Define an explicit closed state and synchronize shutdown. |
| P2-07 | `flashcua_rua/context_compressor.py` | A one-shot `pinned_picture_ids` iterable is consumed on the first image scan and may lose pin protection during the second. Normalize it once per compaction. |
| P2-08 | `flashcua_rua/context_compressor.py` | Downscaling can replace an image with a larger encoded payload while recording zero savings. Retain the smaller payload. |
| P2-09 | `flashcua_rua/motion_transport.py` | The NumPy warp excludes the final row and column even for an identity transformation. Implement boundary-safe bilinear sampling. |
| P2-10 | `flashcua_rua/motion_transport.py` | `encode_turn_batch()` drops trailing observations, whereas the adapter retains the latest eight. Establish one consistent retention policy. |
| P2-11 | `flashcua_rua/motion_transport.py` | Public constructor thresholds accept nonfinite and inconsistent values. Validate finite values, valid fractions and threshold ordering. |
| P2-12 | `flashcua_rua/vision_cache.py` | `step_id` is accepted and discarded, and cache telemetry is absent from episode telemetry. Define its ordering semantics and export cache hit, miss and invalidation statistics. |
| P2-13 | `flashcua_rua/adapters/hexashell_hook.py` | Gateway state uses both `ep.gw` and `ep.gateway`, allowing stale bookkeeping. Resolve the gateway once and consistently remove its state. |
| P2-14 | `flashcua_rua/adapters/hexashell_hook.py` | Pre-encoding runs synchronously after dispatch returns. Its claimed overlap with simulator execution is therefore unproven. Introduce bounded background encoding or correct the performance description. |
| P2-15 | `flashcua_rua/adapters/hexashell_hook.py` | Nonstreaming DSL telemetry counts expanded calls while streaming telemetry counts regex matches, including possible strings and comments. Record compiler-confirmed macro counts consistently. |
| P2-16 | `flashcua_rua/serving_profile.py` | Custom profiles lack comprehensive validation of quantization, dtype, integer limits and boolean properties. Validate the complete profile schema before command generation. |
| P2-17 | `flashcua_rua/eval_runner.py` | Repeated recursive result discovery before and after every episode can produce quadratic filesystem overhead. Maintain an incremental result index or isolate outputs per episode. |
| P2-18 | `flashcua_rua/eval_runner.py` | The CLI advertises `--episode-script` despite an empty immutable allowlist and no corresponding execution branch. Remove the unavailable option and dead validation machinery. |
| P2-19 | `flashcua_rua/summarize.py` | Missing JPEG payload measurements fall back to wire-byte counts, conflating different metrics. Return unavailable values and report metric-specific coverage. |
| P2-20 | `flashcua_rua/summarize.py` | Speedups and success-rate differences are calculated from already-rounded measurements. Preserve full precision until presentation. |
| P2-21 | `scripts/run_prelaunch_review.sh` | The gate requires unique P0 and P1 counts but never validates `P2_COUNT` or the exact terminal block. Parse all four fields in one anchored validation step. |
| P2-22 | `scripts/run_prelaunch_review.sh` | Gemini credentials are passed through process arguments. Supply credentials through a protected descriptor or narrowly scoped environment. |
| P2-23 | `pyproject.toml` | The supported Python range and optional dependencies do not establish a reproducible serving and evaluation environment. Record compatible runtime dependency versions separately from the lightweight harness package. |

---

## 5. Required regression coverage before approval

The existing test inventory is extensive. The following integration cases remain necessary to establish the launch guarantees.

| Area | Required acceptance test |
|---|---|
| Kernel isolation | Execute a real wrapped harmless command through both unshare and Landlock, verifying exact argument preservation. |
| Zero SHM | Validate canonical paths, expanded home paths, `/run/shm` aliases, nested mounts and pre-bootstrap destinations without SHM write probes. |
| H200 | Round-trip launcher-generated hardware proof through strict evaluation verification. |
| GPU binding | Verify the simulator's effective EGL device and serving devices against authoritative physical UUIDs. |
| RIL safety | Reject dependent motion after `@gr(0).ok` when holding is false. |
| Streaming | Cover mutable kernel bindings, kernel restart, unexpected EOF, malformed terminal events and unrelated raw Python. |
| Visual transport | Test cumulative unseen-region drift, exact parent-reference eviction and concurrent invalidation followed by a newer commit. |
| Evaluation | Test interruption cleanup, immutable environment consumption, missing telemetry and multi-endpoint fingerprint consistency. |
| Review gate | Bind pytest evidence, reviewed source and transcript to one immutable snapshot digest. |

## 6. Release decision

The supplied code demonstrates substantial defensive engineering and contains no direct model-training implementation or prohibited legacy execution pipeline. However, the current launch process cannot reliably establish the zero-SHM and approved-GPU guarantees. The RIL and streaming paths also retain actionable correctness defects.

**Do not launch formal experiments until all P0 and P1 findings are resolved and independently reviewed.** The supplied passing pytest result does not supersede these findings.

FINAL_VERDICT: FAIL
P0_COUNT: 8
P1_COUNT: 25
P2_COUNT: 23
