# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261227_020304`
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

**Verdict: NO-GO**

The supplied production source contains launch-blocking isolation and GPU-verification defects. The supplied test suite also fails its release gate.

| Constraint | Assessment |
|---|---|
| Pure harness, zero training | PASS — static review |
| Zero prohibited legacy paths | PASS — static review |
| Zero `/dev/shm` writes | **FAIL — enforcement gaps** |
| Strict RTX PRO 5000 / Yinhe H200 only | **FAIL — verification gaps** |
| Correctness, conciseness, uniqueness | **FAIL** |
| Pytest | **FAIL — 238/240 passed** |

## P0 — Launch blockers

| ID | Exact file path | Defect | Concise fix |
|---|---|---|---|
| P0-1 | `flashcua_rua/shm_isolation.py` · `tests/test_serving_and_summarize.py:163,3059,3941` | Both failing tests encounter `PermissionError` creating a temporary file under `/var/tmp` during the Landlock disposable-directory probe. The recursive rules grant read-only access to ancestors of the protected target, potentially preventing legitimate sibling creation. | Separate the disposable protected target from the writable control directory. Verify both isolation and permitted disk writes in the same sandbox. Retain ABI ≥3 enforcement. |
| P0-2 | `flashcua_rua/shm_isolation.py` | `add_dir_children_except()` resolves directory entries through `realpath()` and grants broad writable subtree permissions. Alternate mount aliases and symlinks resolving beneath the protected subtree are insufficiently excluded. | Reject writable aliases of the protected filesystem, including descendants and bind mounts. Prefer a verified read-only mount namespace and fail closed on ambiguous topology. |
| P0-3 | `flashcua_rua/eval_runner.py` | `_run_single_episode_json_stdin()` repeats inventory validation but skips strict live serving and SAM3 verification. The parent’s verification can become stale before subsequent episodes execute. The worker entry point also accepts independently supplied stdin payloads. | Revalidate live endpoint identity and GPU binding immediately before each episode, using a trusted supervisor where worker isolation prevents process inspection. |
| P0-4 | `flashcua_rua/eval_runner.py` | `probe_serving_endpoint()` allows `live_provenance_ok` without requiring a live GPU type or live node hostname. A remote endpoint can inherit its allowed GPU type from static inventory. | Require complete live GPU type, cluster, node identity, UUIDs, active UUIDs and endpoint binding before setting `provenance_verified=True`. |
| P0-5 | `flashcua_rua/config.py` · `flashcua_rua/eval_runner.py` | `_verify_yinhe_scheduler_proof()` accepts unauthenticated text containing matching filesystem and allocation substrings. Remote GPU provenance can therefore be self-reported. | Require trusted scheduler-issued allocation evidence bound to node, GPU UUIDs and current job. Reject unverifiable remote H200 endpoints. |
| P0-6 | `flashcua_rua/stream_pipeline.py` | `_is_safe_value_expr()` considers arbitrary previously bound names and selected builtins safe. In a persistent Python kernel, names can be rebound and expressions can invoke side effects before complete JSON validation. | Defer execution until canonical argument validation completes, or restrict early execution to an isolated, explicitly controlled perception interface. |
| P0-7 | `flashcua_rua/action_dsl.py` | Pending motion and grasp guards are discarded on function-scope exit. A function ending with `@gr(0)` can return without verifying holding, followed by an outer motion with no corresponding guard. | Flush outstanding motion/grasp guards before function exits, explicit returns and implicit fallthrough. Add nested-function regression tests. |
| P0-8 | `scripts/run_prelaunch_review.sh` | The release gate recognizes only particular negative-verdict formats. A substantive failed review with another heading or wording can exit successfully when pytest passes. | Require an explicit, machine-readable PASS verdict. Treat missing, malformed, ambiguous or negative verdicts as failure. |

## P1 — Major correctness defects

| ID | Exact file path | Defect | Concise fix |
|---|---|---|---|
| P1-1 | `flashcua_rua/vision_cache.py` | `_lookup_or_encode()` returns a potentially stale packet after a second in-flight invalidation. An explicitly supplied `prev_frame` also survives retry. | Discard invalidated references and return a fresh keyframe without committing stale history. |
| P1-2 | `flashcua_rua/adapters/hexashell_hook.py` | `_flush_turn_r2_commits()` retains `was_partial=True` after successfully regenerating a complete keyframe, preventing the regenerated frame from becoming the delivered reference. | Recalculate packet completeness after regeneration and commit the replacement keyframe. |
| P1-3 | `flashcua_rua/context_compressor.py` | Second-pass eviction can remove the latest full keyframe while retaining dependent delta crops. Cache invalidation only affects future encodings. | Preserve complete reference dependencies or replace orphaned retained deltas with keyframes before merging. |
| P1-4 | `flashcua_rua/adapters/hexashell_hook.py` | `_messages_prefix_sig()` excludes `reasoning_content` and other message fields. Background snapshot merging can overwrite concurrent changes to omitted fields. | Digest the complete relevant message representation and reject incompatible mutations. |
| P1-5 | `flashcua_rua/action_dsl.py` | Static and dynamic gripper classifiers disagree. For example, an unknown nonempty string supplied through `close=` is truthy in `is_closing_gripper_value()` but false in `_BOOL_FLAG_PREDICATE_TMPL`. | Use a single canonical classifier for both paths and reject ambiguous values. |
| P1-6 | `flashcua_rua/action_dsl.py` | `_validate_macro_args_ast()` incompletely checks duplicate keyword arguments, conflicting position aliases and excess positional arguments for several macros. | Define one explicit signature per macro and validate argument binding before expansion. |
| P1-7 | `flashcua_rua/stream_pipeline.py` | A completed JSON object triggers execution before the stream establishes final call identity. Late argument or name fragments are rejected after possible actuation. | Require a definitive call-completion boundary before actuator dispatch. |
| P1-8 | `flashcua_rua/eval_runner.py` | `_validate_sim_env_file()` suppresses `shlex.split()` errors and conditionally reuses `parsed_vals` from a previous iteration. Malformed assignments can pass validation. | Reject malformed quoting immediately and parse each assignment independently. |
| P1-9 | `flashcua_rua/eval_runner.py` | `_parse_profile_timestamp()` accepts nonfinite floating-point values. A `NaN` timestamp passes both freshness comparisons. | Require `math.isfinite(ts)` before timestamp comparisons and reject nonstandard JSON constants. |
| P1-10 | `flashcua_rua/serving_profile.py` · `flashcua_rua/eval_runner.py` | Live parameter validation omits required verification of dtype, MM cache settings and several execution parameters. `_extract_serving_params()` also drops dtype. | Use a shared complete parameter schema covering effective launcher overrides, live verification and fingerprinting. |
| P1-11 | `scripts/serve_fast_vllm.sh` | The sidecar reports `vllm_pid_bound=True` without independently checking that the process tree owns the serving socket. Its effective parameters are reconstructed from launch arguments. | Verify listening-socket ownership and actual effective serving configuration before advertising verified provenance. |
| P1-12 | `scripts/serve_fast_vllm.sh` | After successful readiness, the supervisor checks only the main server PID, resource thresholds and SHM snapshots. Sidecar death or loss of GPU binding does not immediately invalidate readiness. | Continuously check provenance health and terminate the server on verification loss. |
| P1-13 | `flashcua_rua/summarize.py` · `flashcua_rua/eval_runner.py` | `load_manifest_entries()` validates `seed=None` as zero but returns the original entry. Downstream `int(None)` raises `TypeError`. | Store normalized seed and layout values in returned manifest entries. |
| P1-14 | `flashcua_rua/summarize.py` | `build_validated_result_index()` searches one directory level while `summarize_run()` searches recursively. Resume and reporting can disagree about the episode cohort. | Share a single result-discovery and validation implementation. |
| P1-15 | `flashcua_rua/context_compressor.py` | `close()` clears pending scheduling state and calls `shutdown(wait=False)` while a worker may still be active. An unstarted worker can subsequently reach `assert latest is not None`. | Implement explicit closed-state handling, cancel queued work safely and join active workers deterministically. |
| P1-16 | `scripts/run_prelaunch_review.sh` | The script invokes `codex exec` for external review, conflicting with the supplied AGENTS.md subtask-dispatch restriction. Its KML fallback checks only that fetched documents are nonempty. | Remove CLI-based agent dispatch. Use the authorized T3 mechanism and validate complete current policy documents before any KML operation. |

## P2 — Maintainability and efficiency

| ID | Exact file path | Defect | Concise fix |
|---|---|---|---|
| P2-1 | `flashcua_rua/action_dsl.py` | `compile_ril_or_python()` contains extensive intertwined lexical processing, control-flow tracking, temporary allocation and guard emission. | Separate parsing, control-flow analysis and emission into independently tested components. |
| P2-2 | `flashcua_rua/stream_pipeline.py` · `flashcua_rua/config.py` | Duplicate JSON validation, error patterns and fallback contracts increase semantic drift. | Import the canonical implementation directly and remove obsolete standalone fallbacks. |
| P2-3 | `flashcua_rua/eval_runner.py` · `scripts/serve_fast_vllm.sh` | GPU inventory parsing, process-tree traversal, resource monitoring and SHM detection are implemented repeatedly with different semantics. | Consolidate policy and monitoring in a shared Python module. |
| P2-4 | `flashcua_rua/adapters/hexashell_hook.py` | `preencoded_packets` stores image/packet references that the attachment implementation never consumes. | Remove the redundant storage and retain `PreEncodeCache` as the sole packet cache. |
| P2-5 | `flashcua_rua/motion_transport.py` · `flashcua_rua/adapters/hexashell_hook.py` | Batch transport drops trailing views while the adapter retains the latest eight. The picture limit and token estimation are duplicated. | Centralize the retention policy, picture budget and token estimator. |
| P2-6 | `flashcua_rua/stream_pipeline.py` | Cumulative compilation repeatedly reparses prior statements, while statement-boundary detection repeatedly scans growing buffers. | Maintain incremental lexical and guard state to reduce repeated parsing. |
| P2-7 | `scripts/run_prelaunch_review.sh` | Review preparation modifies Git configuration, creates an empty commit and stages workspace changes. | Generate review snapshots without modifying repository history or the user's index. |
| P2-8 | `pyproject.toml` | The supplied pytest run reports an unset asyncio fixture-loop scope. | Explicitly configure the fixture-loop scope when using pytest-asyncio. |

## Hard-constraint observations

- **Training:** No SFT, RL, LoRA, FSQ, optimizer, backward-pass or drafter-training implementation was identified.
- **Legacy execution:** No active v3_async, Decision2, CAG, Best-of-K, MC, S1 or JEV implementation was identified. References in rejection rules and documentation are acceptable.
- **Speculative decoding:** The configured five n-gram speculative tokens represent inference-time prompt lookup. They do not constitute five-candidate Best-of-K execution.
- **DFlash2:** The compatibility probe reads configuration metadata only. It performs no training.
- **Shared memory:** No intentional direct production write to `/dev/shm` was identified. The current enforcement and verification gaps prevent certification of zero writes.
- **GPU usage:** The allowlist is directionally correct, but remote provenance and worker verification remain insufficient for a strict guarantee.

## Required release gate

1. Resolve all P0 defects.
2. Restore a completely green pytest run, including both Landlock failures.
3. Add regression tests for live GPU provenance, stale worker verification, guard loss, streaming side effects and cache invalidation.
4. Resolve P1 defects affecting execution safety and benchmark validity.
5. Repeat the strict pre-launch review before GPU deployment.

**Final verdict: NO-GO — 8 P0, 16 P1, 8 P2 findings.**

This review used the supplied production source and pytest transcript. Tests were not independently rerun. No KML server, GPU, model, dataset or external review agent was accessed.
