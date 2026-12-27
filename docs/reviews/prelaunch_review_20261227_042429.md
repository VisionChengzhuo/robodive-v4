# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261227_042429`
- **Backend**: `astra`
- **Host**: `claude-dev-us`
- **Repository**: `/home/linuxuser/flashcua_rua`
- **Snapshot SHA-256**: `05ca8c41f3f25b77d6d1a2b966985b65610374832d68be45437bfea37df761fd`
- **Pytest Exit**: `0`

## Tracked / Changed Files Snapshot

```text
F  README.md
F  pyproject.toml
F  docs/literature_synthesis.md
F  flashcua_rua/__init__.py
F  flashcua_rua/_bootstrap.py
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

# Pre-launch code review — FAIL

**Snapshot SHA-256** `05ca8c41f3f25b77d6d1a2b966985b65610374832d68be45437bfea37df761fd`

**Release recommendation: Block launch.** The supplied source contains unresolved hardware-provenance, shared-memory isolation, execution-safety, and evaluation-integrity defects.

This is a static review of the supplied production source and test inventory. The supplied pytest report shows 259 passing tests. I did not independently recompute the snapshot digest, execute the tests, access KML, or launch GPU workloads.

## 1. Hard-constraint assessment

| Constraint | Assessment | Finding |
|---|---|---|
| Pure harness, zero training | PASS — implementation | No implemented training loop, optimizer, fine-tuning pipeline, or learned drafter training found. |
| Zero forbidden legacy paths | PASS — implementation | No implemented legacy execution engine found. Negative validation rules and documentation references are legitimate. |
| Zero `/dev/shm` writes | FAIL | Isolation has uncovered execution and filesystem paths. |
| Strict no A800 usage | FAIL | Remote hardware attestation and EGL binding remain insufficient. |
| Conciseness, uniqueness, correctness | FAIL | Execution semantics, reference tracking, evaluation integrity, and duplicated policy implementations require correction. |

The n-gram configuration with `num_speculative_tokens=5` is inference-time speculative decoding. It does not constitute Best-of-K sampling or drafter training.

The R4 external review gate is evaluated as a review mechanism, consistent with the stated exemption.

---

## 2. P0 — Critical release blockers

### P0-01 — Remote RTX hardware attestation accepts unauthenticated inventory

**File:** `flashcua_rua/eval_runner.py`  
**Function:** `_verify_remote_endpoint_attestation`

When neither a secret nor signature is configured, remote RTX verification accepts matching inventory metadata. An absent `provenance_verified_by` becomes an empty string, which passes the rejection list.

Matching self-reported hardware fields cannot establish the physical GPU performing inference.

**Fix:** Require independently authenticated infrastructure inventory or signed endpoint attestation. Reject missing verifier identity and unauthenticated remote metadata.

### P0-02 — Unsigned Yinhe scheduler proofs are accepted remotely

**Files:** `flashcua_rua/config.py`, `flashcua_rua/eval_runner.py`  
**Functions:** `_verify_yinhe_scheduler_proof`, `_verify_remote_endpoint_attestation`

Scheduler proofs can pass with only the expected workspace, resource, hostname and UUID fields. Authentication is optional when no secret or signature is present.

The launcher also constructs scheduler-shaped proofs locally.

**Fix:** Require authenticated scheduler-issued evidence for remote H200 endpoints. Bind evidence to the service, GPU allocation, endpoint, and validity period.

### P0-03 — Local endpoint GPU evidence can be entirely self-reported

**File:** `flashcua_rua/eval_runner.py`  
**Functions:** `probe_serving_endpoint`, `probe_sam3_endpoint`, `_verify_local_proc_tree_gpu_binding`

Both probes accept reported active UUIDs when independently observed local compute bindings are empty. The vLLM probe additionally permits missing live PID evidence in some local configurations.

This leaves a verification gap between a listening process and its actual inference GPU.

**Fix:** Require positive local socket ownership and independently observed matching GPU compute bindings for both services. Reject empty local evidence.

### P0-04 — EGL selection does not establish physical GPU identity

**File:** `flashcua_rua/eval_runner.py`  
**Functions:** `resolve_egl_device_for_uuid`, `_configure_episode_env`, `_run_single_episode_after_verified`

The resolver falls back to an NVIDIA inventory index or caller-supplied index. Its DRM mapping is used only when exactly one DRM card exists.

CUDA, DRM and EGL device enumeration orders are not guaranteed to coincide. Comparing two environment strings does not verify the selected rendering device.

**Fix:** Enumerate EGL devices, map each to its physical PCI identity, require an exact match to the approved UUID, and verify the initialized rendering device. Remove numeric fallback.

### P0-05 — SHM isolation does not cover all aliases of the underlying filesystem

**Files:** `flashcua_rua/shm_isolation.py`, `flashcua_rua/_bootstrap.py`  
**Functions:** `_install_ro_shm_landlock`, `add_dir_children_except`, `_read_mountinfo_shm_readonly`

The isolation implementation relies on canonical pathname relationships. An additional writable bind mount of the SHM filesystem outside those paths is not identified through `realpath()`.

The Landlock rules grant write access broadly outside the recognized subtree. The mount-namespace implementation similarly remounts the recognized SHM subtree without checking external aliases.

**Fix:** Identify all mounts sharing the protected filesystem and bind-mounted subtrees through authoritative mount metadata. Restrict writable locations to explicitly approved disk-backed roots and reject unresolved aliases.

### P0-06 — Existing writable file descriptors survive SHM isolation

**File:** `flashcua_rua/shm_isolation.py`  
**Functions:** `_install_ro_shm_landlock`, `enforce_kernel_shm_readonly_in_process`, `build_kernel_shm_wrapped_cmd`

Neither isolation mechanism checks inherited writable descriptors. Installing filesystem restrictions does not revoke previously opened writable file descriptions.

The zero-write guarantee therefore excludes inherited output, logging, or other writable SHM-backed descriptors.

**Fix:** Before executing protected workloads, inspect inherited descriptors, reject SHM-backed writable descriptors, and close unnecessary descriptors. Cover standard streams explicitly.

### P0-07 — Raw assistant fallback can execute unapproved Python

**Files:** `flashcua_rua/stream_pipeline.py`, `flashcua_rua/adapters/hexashell_hook.py`  
**Functions:** `_extract_raw_ril_lines`, `_select_needed_python_stmts`, `_flush_trailing_compound_ril`, `_extract_safe_ril_fallback_source`

The streaming fast path accepts a complete physical line beginning with a recognized macro without validating every statement on that line against the raw-fallback allowlist.

The dependency slicer also selects AST nodes but emits complete physical lines. The non-streaming conditional-block branch compiles inner lines without applying `_is_compiled_ril_only_ast`.

Consequently, unrelated executable Python can accompany an approved raw macro.

**Fix:** Parse the complete raw candidate into AST nodes, recursively validate every node, and emit only approved statements. Share one implementation between streaming and non-streaming fallback.

### P0-08 — Early perception dispatch bypasses compiled safety guards

**Files:** `flashcua_rua/stream_pipeline.py`, `flashcua_rua/adapters/hexashell_hook.py`  
**Functions:** `_dispatch_perception`, `_make_episode_perception_fn`

Early perception compiles the statement and records the compiled result, but executes the original host operation directly. Any guard inserted into the compiled statement is skipped.

The host-side binding also ignores exceptions and unsuccessful kernel results, allowing a stale persistent-kernel variable to remain available.

**Fix:** Execute the same validated guard semantics on both paths. Require successful, typed kernel binding before considering a perception operation complete. Abort on binding failure or defer the operation.

### P0-09 — Raw fallback can silently remove safety preconditions

**Files:** `flashcua_rua/stream_pipeline.py`, `flashcua_rua/adapters/hexashell_hook.py`  
**Functions:** `_select_needed_python_stmts`, `_flush_trailing_compound_ril`, `_extract_safe_ril_fallback_source`

Unsupported preceding statements are frequently skipped with `continue`. A safety condition involving an unrecognized function, explicit exception, or unsupported control-flow dependency can therefore disappear while a subsequent motion survives extraction.

This changes the intended robot-action program.

**Fix:** Reject the entire candidate when a potentially relevant precondition cannot be preserved. Restrict removable material to positively identified non-executable prose.

---

## 3. P1 — Major correctness and evaluation defects

### P1-01 — Worker environment loses attestation credentials

**File:** `flashcua_rua/eval_runner.py`  
**Functions:** `_configure_episode_env`, `_resolve_attestation_hmac_secret`, `_run_single_episode_json_stdin`

The child environment allowlist excludes all four supported attestation-secret and key-file variables. A parent that successfully verifies authenticated remote services can produce workers unable to repeat verification.

**Fix:** Supply verifier credentials through a protected mechanism available during child verification, then remove them before initializing the model-controlled kernel.

### P1-02 — Serving sidecar does not emit the required remote serving signature

**Files:** `flashcua_rua/serving_profile.py`, `scripts/serve_fast_vllm.sh`, `flashcua_rua/eval_runner.py`

`build_effective_serving_metadata` and `run_provenance_sidecar` do not generate `serving_attestation_hmac`, although the remote verifier requires it when a secret is configured. Scheduler-proof signing alone does not satisfy that requirement.

**Fix:** Implement a shared authenticated serving-attestation schema and generate fresh evidence in the sidecar.

### P1-03 — Wildcard serving hosts produce unusable remote provenance

**Files:** `flashcua_rua/serving_profile.py`, `flashcua_rua/eval_runner.py`, `scripts/serve_fast_vllm.sh`

The default `0.0.0.0` listener is advertised as `127.0.0.1`. Remote evaluation requires an endpoint hostname matching the requested URL. `_profile_file_host_matches` also rejects wildcard listeners for remote clients.

**Fix:** Separate bind address from advertised endpoint address and require an explicit reachable host for remote serving.

### P1-04 — Socket inode attestation is ignored

**Files:** `flashcua_rua/eval_runner.py`, `flashcua_rua/serving_profile.py`  
**Functions:** `_verify_local_vllm_pid_ownership`, `collect_listening_socket_inodes_and_uids`

The evaluator accepts `socket_inode` but never compares it against the observed socket. Socket discovery filters by port only, ignoring the bound address.

A different listener on the same port can satisfy the ownership test.

**Fix:** Match the exact endpoint address, port, reported inode, and owning process tree. Reject ambiguous listeners.

### P1-05 — Tensor-parallel GPU coverage is incomplete

**File:** `flashcua_rua/serving_profile.py`  
**Functions:** `select_verified_gpus`, `check_live_vllm_gpu_and_socket_binding`

GPU selection accepts any number of visible GPUs greater than or equal to `tp_size`. Live verification requires only one active matching UUID regardless of the declared tensor-parallel size.

**Fix:** Select the intended distinct TP allocation explicitly and verify the complete expected active allocation against the live worker processes.

### P1-06 — Serving interpreter validation breaks virtual environments

**Files:** `flashcua_rua/serving_profile.py`, `scripts/serve_fast_vllm.sh`  
**Function:** `validate_serving_python_executable`

The validator returns the resolved executable path. A virtual-environment interpreter symlink can resolve to the system Python binary, losing the environment that contains vLLM.

**Fix:** Validate both the invocation path and its resolved target, then preserve the validated virtual-environment invocation path.

### P1-07 — Backend allowlist accepts escaping symlinks

**File:** `flashcua_rua/eval_runner.py`  
**Functions:** `validate_allowed_exec_path`, `_sanitize_pythonpath_entries`

The prefix check accepts a match against either the lexical absolute path or the resolved path. A lexical path beneath an approved directory can therefore resolve outside approved roots.

**Fix:** Require the resolved target to reside beneath an approved real root. Preserve the original invocation path only after validating the complete resolution chain.

### P1-08 — Stream execution occurs before terminal validation

**File:** `flashcua_rua/stream_pipeline.py`  
**Function:** `run_streaming_turn._drain_contiguous`

Closing a JSON object immediately authorizes deferred motion. A subsequent abnormal termination, conflicting call ID, late argument fragment, or incomplete SSE stream is detected after execution.

The implementation records partial execution, but cannot undo physical actions.

**Fix:** Keep irreversible actions deferred until the call identity and required completion boundary are validated. Allow early execution only for independently verified read-only operations.

### P1-09 — Abnormal finish reasons can be accepted alongside `[DONE]`

**File:** `flashcua_rua/stream_pipeline.py`  
**Function:** `run_streaming_turn`

`has_explicit_completion` uses an OR between `[DONE]` and an accepted finish reason. An explicitly abnormal reason other than `length` can therefore be overridden by `[DONE]`, including during raw-action fallback.

**Fix:** Give an explicit abnormal finish reason precedence over the sentinel. Use the sentinel alone only when no finish reason was supplied.

### P1-10 — Synchronous gateway fallback always appears incomplete

**File:** `flashcua_rua/adapters/hexashell_hook.py`  
**Function:** `_reply_to_sse_chunks`

The synthetic SSE response emits usage but supplies neither a terminal finish reason nor `[DONE]`. The pipeline consequently marks ordinary structured replies incomplete and rejects raw fallback.

**Fix:** Emit a validated terminal event derived from the synchronous reply.

### P1-11 — Non-streaming raw fallback drops gripper commands

**File:** `flashcua_rua/adapters/hexashell_hook.py`  
**Constant:** `_ALLOWED_COMPILED_ROBOT_METHODS`

The allowlist contains `grip`, while the compiler emits `robot.gripper`. A legitimate standalone raw `@gr(...)` can be silently discarded while neighboring actions remain.

**Fix:** Derive the allowlist from the compiler's canonical operation registry and reject the complete program when a required action fails validation.

### P1-12 — Dynamic gripper inputs are validated after actuation

**File:** `flashcua_rua/action_dsl.py`  
**Functions:** `_build_dynamic_gripper_close_expr`, `_compile_statement_chunks`, `_guard_cond_and_msg`

Dynamic opening expressions are evaluated and passed to `robot.gripper` before the generated finite-value and ambiguity checks run. A terminal gripper statement can avoid those deferred checks entirely.

**Fix:** Validate and classify the opening before invoking the robot. Retain the postcondition check for `.ok` and `.holding`.

### P1-13 — Terminal motion failures can go unchecked

**File:** `flashcua_rua/action_dsl.py`  
**Function:** `_compile_statement_chunks`

EOF handling flushes loop guards, but ordinary pending motion and gripper guards are discarded. A final failed grasp or movement can therefore return normally if its result is never consumed.

**Fix:** Add an explicit end-of-program guard finalization phase, coordinated with cumulative streaming compilation so incomplete prefixes remain valid.

### P1-14 — Assertion-based raw preconditions disappear under optimized Python

**File:** `flashcua_rua/stream_pipeline.py`  
**Function:** `_is_allowed_raw_ril_precondition_stmt`

Raw `assert` statements are treated as mandatory retained guards. Python optimization can remove those statements. They cannot reliably protect arbitrary user-defined action preconditions.

**Fix:** Rewrite accepted raw assertions into explicit conditional exceptions or reject assertion-dependent raw programs.

### P1-15 — Context eviction leaves protected deltas without their parent

**File:** `flashcua_rua/context_compressor.py`  
**Function:** `compact_idle`

Eviction pass two permits removal of protected parent frames. Dependency closure subsequently records pinned or recent orphaned deltas as evicted without actually removing or repairing them.

The resulting conversation can contain a cropped observation without its required keyframe.

**Fix:** Preserve the complete dependency closure of pinned and retained frames. Regenerate a full frame or exceed the soft image budget when necessary.

### P1-16 — Provisional image history advances beyond delivered pixels

**Files:** `flashcua_rua/adapters/hexashell_hook.py`, `flashcua_rua/vision_cache.py`  
**Functions:** `wrapped_attach`, `_flush_turn_r2_commits`, `_compose_delivered_reference`

After a delta crop, `wrapped_attach` stores the entire current image as the provisional reference. The committed history later updates only the delivered crop.

Same-turn comparisons can consequently suppress changes outside previously transmitted regions.

**Fix:** Compose provisional references using the same patch-only operation used for committed references.

### P1-17 — Foveated reference history diverges between adapter and cache

**Files:** `flashcua_rua/adapters/hexashell_hook.py`, `flashcua_rua/vision_cache.py`

The cache treats a foveated packet as a complete current-frame reference. The adapter's commit logic handles keyframes and deltas but has no equivalent foveated reference update.

This leaves two inconsistent representations of the model-visible observation.

**Fix:** Define one canonical foveated reference representation and commit it atomically through a shared history owner.

### P1-18 — Cache invalidation can be reversed by a late delivery

**File:** `flashcua_rua/vision_cache.py`  
**Functions:** `commit_delivered`, `invalidate`, `_commit_reference_locked`

Explicit delivery commits allocate their sequence number at delivery time. They do not validate the generation under which the packet was encoded.

An old packet delivered after invalidation can restore a discarded reference. The adapter also ignores rejected commit results.

**Fix:** Attach the originating camera generation, sequence, and observation step to each packet. Reject stale deliveries and propagate commit rejection to adapter state.

### P1-19 — Camera-motion skip can retain stale pixel coordinates

**File:** `flashcua_rua/motion_transport.py`  
**Function:** `encode_observation`

In `homography_delta`, the aligned low-residual skip branch runs before the moving-camera keyframe branch. A successful alignment can therefore suppress a changed viewpoint even though no homography is transmitted.

The model can retain old pixel coordinates for the new camera pose.

**Fix:** Require a keyframe for meaningful viewpoint changes unless the receiver receives and applies a validated coordinate transformation.

### P1-20 — Pose extraction can underreport rotational motion

**File:** `flashcua_rua/adapters/hexashell_hook.py`  
**Functions:** `_extract_tcp_pose`, `_compute_tcp_delta`

Flattened poses are interpreted by slicing `[3:6]`. This discards part of a quaternion and can misinterpret other pose encodings. Missing orientation is treated as zero rotation.

The same extracted pose can also be applied across different wrist cameras.

**Fix:** Parse documented pose representations explicitly, compute proper relative rotation, associate each wrist with its own pose, and conservatively handle missing orientation.

### P1-21 — Resume and result stamping can escape the output directory

**Files:** `flashcua_rua/summarize.py`, `flashcua_rua/eval_runner.py`  
**Functions:** `build_validated_result_index`, `_validate_and_stamp_episode_result`

Discovered `result.json` files are resolved and checked against SHM, but their resolved paths are not required to remain beneath the run directory.

The quarantine path can rename an external result, and the stamping path can overwrite adjacent external metadata.

**Fix:** Enforce run-directory containment for every discovered result, telemetry file, metadata file, and quarantine destination. Reject symlinked result artifacts.

### P1-22 — Required telemetry is insufficiently validated

**Files:** `flashcua_rua/summarize.py`, `flashcua_rua/eval_runner.py`  
**Functions:** `_extract_episode_record`, `_validate_and_stamp_episode_result`

A nonempty telemetry object containing only `r2_mode` satisfies the required-telemetry check. Missing transport metrics become zero. Telemetry ablation, configuration and freshness are not bound to the newly produced result.

Incomplete or stale telemetry can therefore enter resume and benchmark comparisons.

**Fix:** Require a versioned telemetry schema, validated configuration identity, matching episode/run identity, and fresh telemetry from the same execution.

### P1-23 — Single-episode metadata can overwrite full run metadata

**File:** `flashcua_rua/eval_runner.py`  
**Functions:** `main`, `_validate_and_stamp_episode_result`, `run_single_hexashell_episode`

The runner initially writes complete run metadata. Stamping later writes a smaller `run_meta.json` beside the result. If the result is directly under the run root, the complete record is replaced.

The direct programmatic entry point also lacks the CLI's existing-fingerprint compatibility check.

**Fix:** Separate run-level and episode-level metadata, preserve complete provenance, use atomic writes, and enforce identical fingerprint checks for every entry point.

### P1-24 — Simulator configuration can change after fingerprinting

**File:** `flashcua_rua/eval_runner.py`  
**Functions:** `compute_run_fingerprint`, `_parse_sim_env_assignments`, `_materialize_validated_sim_env`

The simulator environment is read independently for hashing, validation and worker execution. The fingerprinting function also silently substitutes an empty digest on parsing or reading failures.

Workers can execute different configuration content under the same parent fingerprint.

**Fix:** Parse once, materialize a private immutable snapshot, fingerprint its canonical contents, and require workers to verify that digest before execution.

### P1-25 — Review snapshot immutability is not independently enforced

**File:** `scripts/run_prelaunch_review.sh`

The snapshot is made read-only using `chmod -R a-w`. The same owner running pytest can restore permissions. `rsync -a` also preserves symlinks, potentially placing files outside the snapshot's effective boundary.

The digest is calculated before pytest and is never recomputed before accepting the review.

**Fix:** Use a genuinely read-only snapshot mount or separate restricted identity, reject escaping symlinks, and verify the digest again after tests and before accepting the verdict.

### P1-26 — Single-episode signal handling can deadlock

**File:** `flashcua_rua/eval_runner.py`  
**Function:** `_run_supervised_subprocess`

The signal handler calls `_terminate_active_procs`, which acquires `own_lock`. The main thread can receive the signal while already holding that non-reentrant lock during subprocess creation or registration.

**Fix:** Restrict signal handlers to setting cancellation state. Perform process-group termination from a separate supervisor execution context.

### P1-27 — Resource guard can underestimate Pod memory pressure

**File:** `flashcua_rua/serving_profile.py`  
**Function:** `check_pod_resource_guard`

The guard reads the selected cgroup's memory limit without considering tighter ancestor limits. When the current cgroup reports an unlimited value, the denominator can become host memory even when an ancestor imposes a smaller cap.

**Fix:** Resolve the effective cgroup hierarchy and evaluate usage against each applicable finite limit. Trigger warnings and termination using the highest observed pressure.

---

## 4. P2 — Maintainability, robustness, and measurement defects

| ID | Exact file path | Defect and concise fix |
|---|---|---|
| P2-01 | `flashcua_rua/__init__.py` | `is_dev_shm_path` and `sanitize_shm_env_vars` appear in both eager imports and lazy exports, producing duplicate `__all__` entries. Keep one export mechanism per symbol. |
| P2-02 | `flashcua_rua/config.py` | `validate_serving_profile_name` returns a validated alias while several callers compare raw names. Canonicalize before every profile equality comparison. |
| P2-03 | `flashcua_rua/config.py` | `HarnessConfig.from_dict` and direct construction do not enforce the benchmark/arm invariant imposed by presets. Centralize the invariant in `validate()`. |
| P2-04 | `flashcua_rua/config.py` | `strict_json_loads` permits nonstandard numeric constants through Python's default JSON decoder. Reject non-finite constants explicitly. |
| P2-05 | `flashcua_rua/action_dsl.py` | Static and generated dynamic gripper classifiers duplicate substantial logic. Generate both from one canonical implementation or shared validated predicate. |
| P2-06 | `flashcua_rua/action_dsl.py` | The large `_compile_statement_chunks` function combines lexical analysis, control flow, guard reconciliation and code generation. Separate these stages with explicit intermediate state. |
| P2-07 | `flashcua_rua/action_dsl.py` | Prompt compaction can discard authoritative instructions following an optional heading when their wording misses `_SPEC_KEEP_RE`. Remove only explicitly delimited optional sections. |
| P2-08 | `flashcua_rua/stream_pipeline.py` | `_ast_for_line_mapping` rewrites macro-like text inside literals and comments using unrestricted regex replacement. Reuse the compiler's lexical scanner. |
| P2-09 | `flashcua_rua/stream_pipeline.py` | `_eval_strict_perception_arg` cannot evaluate nested containers containing permitted perception attributes, although the classifier accepts them. Make validation and evaluation recursively consistent. |
| P2-10 | `flashcua_rua/stream_pipeline.py` | Repeated cumulative compilation and lexical rescanning introduce quadratic work for longer generated programs. Cache parsed statement state and guard dependencies. |
| P2-11 | `flashcua_rua/context_compressor.py` | `_extract_cam_and_is_keyframe` does not recognize the adapter's exact `"foveated"` view type. Use shared view-type constants. |
| P2-12 | `flashcua_rua/context_compressor.py` | `max_hash_cache=0` disables downscale idempotency tracking, permitting repeated resizing. Track downscale state independently of the bounded hash cache. |
| P2-13 | `flashcua_rua/motion_transport.py` | `global_scale` accepts `[0.25, 1.0]` but silently clamps to `[0.5, 0.65]`. Validate against the effective range or honor the supplied value. |
| P2-14 | `flashcua_rua/motion_transport.py` | `_clamp_crop` can return coordinates outside images smaller than eight pixels. Bound minimum dimensions to the actual image size. |
| P2-15 | `flashcua_rua/vision_cache.py` | Custom encoder callbacks receive no immutable prepared frame and may capture mutable caller buffers. Pass the prepared snapshot to the callback. |
| P2-16 | `flashcua_rua/vision_cache.py` | `invalidate()` retains per-camera committed step counters. A reused cache with a reset simulator step can reject subsequent legitimate commits. Add explicit episode-generation reset semantics. |
| P2-17 | `flashcua_rua/adapters/hexashell_hook.py` | `_count_ril_macros_in_source` counts regex matches inside strings on otherwise executable macro lines. Reuse an AST-confirmed counter. |
| P2-18 | `flashcua_rua/adapters/hexashell_hook.py` | `_flush_turn_r2_commits` truncates pictures before `_append_turn_pictures` calculates omitted-picture counts. Preserve the original count for the user-facing caption. |
| P2-19 | `flashcua_rua/adapters/hexashell_hook.py` | `_HttpxSSEStream.__enter__` raises on HTTP failure without exiting the underlying context manager. Close the response/context on every failed entry. |
| P2-20 | `flashcua_rua/adapters/hexashell_hook.py` | Pre-encoding runs synchronously after dispatch, adding encoding latency to the critical path despite the documented overlap objective. Use a bounded background executor with generation-aware cancellation. |
| P2-21 | `flashcua_rua/adapters/hexashell_hook.py` | Removed pictures can remain referenced by `delivered_frame_nodes` and the conversation registry. Prune unretained picture objects and dependency records together. |
| P2-22 | `flashcua_rua/serving_profile.py` | `verify_live_serving_params` omits processor-cache type/size, chunked prefill and batched-token settings. Include these effective parameters in metadata, verification and fingerprints. |
| P2-23 | `flashcua_rua/serving_profile.py` | `build_vllm_command` directly coerces numeric overrides without consistently validating positivity and ranges. Apply one shared override validator before generating commands or metadata. |
| P2-24 | `flashcua_rua/eval_runner.py` | GPU inventory, forbidden-token, socket, environment and resource-watch logic remains duplicated across modules. Consolidate policy and return typed verification results. |
| P2-25 | `flashcua_rua/eval_runner.py` | `read_mem_shm_pct` reparses rounded human-readable percentages and discards the authoritative guard status. Return structured numeric measurements and status directly. |
| P2-26 | `flashcua_rua/eval_runner.py` | An empty manifest can produce a successful batch exit with zero completed episodes. Require a nonempty manifest unless an explicit validation-only mode is selected. |
| P2-27 | `flashcua_rua/summarize.py` | `safe_task_slug` can collide with a distinct literal task name matching another task's sanitized-and-hashed representation. Append a stable digest to every slug and check uniqueness during planning. |
| P2-28 | `flashcua_rua/summarize.py` | Aggregate TTFT averages per-episode means equally, regardless of measured turn count. Report both episode-weighted and turn-weighted TTFT with measurement counts. |
| P2-29 | `flashcua_rua/summarize.py` | `compare_runs` accepts duplicate run labels and chooses the first matching baseline. Require unique, nonempty labels. |
| P2-30 | `flashcua_rua/shm_isolation.py` | SHM monitoring policies differ between serving and evaluation, including suspect-name filters, timestamp coverage, and ignored filesystem errors. Share a single fail-closed supplementary monitor. |
| P2-31 | `scripts/run_eval.sh`, `scripts/run_summarize.sh` | Nearly identical bootstrap and path-validation implementations can drift. Extract a common dependency-light shell bootstrap. |
| P2-32 | `scripts/run_prelaunch_review.sh` | The outer shell installs an EXIT cleanup trap and then replaces itself with `exec`. Successful replacement discards that trap, leaving temporary snapshots and logs. Run the supervisor as a child and propagate its status through cleanup. |
| P2-33 | `scripts/run_prelaunch_review.sh` | The review gate's negative-heading detection is formatting-dependent and does not reliably reconcile prose findings with terminal counts. Require a structured findings representation and validate counts against it. |
| P2-34 | `scripts/serve_fast_vllm.sh` | Failed startup attempts can replace `SHM_BEFORE_JSON` before a final post-termination SHM check. Verify every failed rung after cleanup before advancing. |

---

## 5. Mandatory regression coverage before launch

The existing passing suite should be supplemented with the following release-gate tests.

| Area | Required acceptance condition |
|---|---|
| Remote hardware | Unsigned, missing-verifier, stale, and inconsistent remote evidence is rejected. |
| Local hardware | Missing observed compute binding or mismatched socket ownership prevents execution. |
| EGL | Permuted CUDA, DRM and EGL enumeration still selects the verified physical UUID. |
| SHM | External mount aliases and inherited writable descriptors are rejected without performing SHM write probes. |
| Raw fallback | Unapproved statements and unsupported safety dependencies prevent the entire candidate from executing. |
| Streaming | Failed perception binding, abnormal terminal events, and invalid call identities prevent subsequent actuation. |
| RIL | Dynamic gripper inputs are validated before dispatch, and terminal postconditions are enforced. |
| R2 transport | Retained deltas always have valid parents, and provisional references contain only delivered information. |
| Vision cache | Late commits cannot restore invalidated references. |
| Evaluation | Worker provenance, simulator configuration, telemetry, and result identity remain bound to the same execution. |
| Review integrity | The snapshot digest remains identical before testing, after testing, and before verdict acceptance. |

**Final assessment:** The implementation meets the source-level pure-harness and legacy-engine removal requirements. The unresolved P0 findings prevent certification of the absolute hardware and SHM constraints, and several execution paths can change robot-action semantics. The supplied 259 passing tests do not establish launch readiness.

FINAL_VERDICT: FAIL
P0_COUNT: 9
P1_COUNT: 27
P2_COUNT: 34
