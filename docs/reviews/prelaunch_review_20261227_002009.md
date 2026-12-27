# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261227_002009`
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

**Verdict: NO-GO.** The supplied source contains **4 P0, 10 P1, and 6 P2 defects**. The reported passing pytest output does not establish compliance with the hard constraints.

This is a static review of the supplied repository source. I did not execute tests, launch experiments, access KML, or use GPUs.

## 1. Hard-constraint assessment

| Constraint | Verdict | Finding |
|---|---|---|
| Zero model training | **PASS — static** | No training implementation, optimizer, backward pass, or weight-update path found. |
| Zero forbidden legacy paths | **PASS — static** | No executable v3_async, Decision2, CAG, Best-of-K, MC, S1, or JEV implementation found. |
| Zero `/dev/shm` writes | **FAIL** | Kernel isolation and launcher coverage have enforceability gaps. |
| Strict no A800 | **FAIL** | GPU provenance verification does not conclusively bind endpoints to their actual serving devices. |
| Conciseness and correctness | **FAIL** | Streaming execution, RIL guards, evaluation integrity, and duplicated logic require fixes. |

The `ngram` configuration with `num_speculative_tokens=5` is inference-time prompt lookup. It does not implement K=5 Best-of-K. The DFlash2 compatibility probe only compares configuration metadata.

---

## 2. P0 — Launch blockers

| ID | Exact file and location | Defect | Required fix |
|---|---|---|---|
| P0-1 | `flashcua_rua/shm_isolation.py` — `_LANDLOCK_C_SOURCE` | Accepts Landlock ABI 1 and 2, which cannot enforce `LANDLOCK_ACCESS_FS_TRUNCATE`. Existing shared-memory files are insufficiently protected against truncation. | Require ABI ≥3 or a verified read-only mount. Fail closed otherwise. |
| P0-2 | `flashcua_rua/eval_runner.py` — `_verify_sandbox_attestation`, `run_single_hexashell_episode` | A matching nonce/hash, environment marker and `NoNewPrivs` do not establish that the intended Landlock rules were installed. The `_sandbox_verified` boolean also permits callers to skip independent verification. | Remove caller-controlled verification overrides. Establish isolation through a trusted launcher with independently verifiable enforcement. |
| P0-3 | `flashcua_rua/eval_runner.py` — `probe_serving_endpoint`, `probe_sam3_endpoint`, `_verify_local_vllm_pid_ownership`; `scripts/serve_fast_vllm.sh` — `_live_check` | Verification establishes GPU existence and process liveness separately. It never establishes which GPU the serving process actually uses. SAM3 has even weaker process binding. An endpoint can pass verification while its actual serving backend uses forbidden hardware. | Bind the serving process tree to actual GPU UUIDs through live process/device accounting. Require trusted remote provenance and equivalent SAM3 verification. Reject unverifiable bindings. |
| P0-4 | `scripts/run_prelaunch_review.sh`; `flashcua_rua/eval_runner.py` — `main`; `scripts/serve_fast_vllm.sh` | Zero-SHM enforcement only covers selected child processes. The review script, evaluation parent, dry-run process, and serving sidecar operate outside the enforced sandbox. Inherited Python cache settings and other process writes remain possible before isolation. | Apply kernel isolation at the outermost entry point, before Python imports or subprocess creation. Sanitize inherited cache variables before interpreter startup. |

The Landlock limitation is documented in the [Linux kernel Landlock documentation](https://docs.kernel.org/userspace-api/landlock.html).

**Additional P0 concern:** The Landlock helper reuses a pre-existing executable based on its filename and executable bit without establishing its integrity or ownership. Rebuild it inside a private, owner-validated directory or use a trusted, immutable helper.

---

## 3. P1 — Correctness and evaluation integrity

| ID | Exact file and location | Defect | Concise fix |
|---|---|---|---|
| P1-1 | `flashcua_rua/action_dsl.py` — `compile_ril_or_python` | Guards are only registered for bare macros and simple assignments. Embedded motion expressions can execute without checking their results. | Apply expression-level guards to every guarded macro occurrence, preserving evaluation order. |
| P1-2 | `flashcua_rua/action_dsl.py` — `_guard_cond_and_msg`, `_extract_gripper_opening_expr` | Static and dynamic gripper classification disagree. Dynamic numeric strings and `close=True` can bypass holding verification. | Normalize gripper semantics through one shared classifier covering positional, keyword, boolean and numeric-string inputs. |
| P1-3 | `flashcua_rua/stream_pipeline.py` — `_drain_contiguous` | Queued statements execute before complete strict JSON validation. A later duplicate key, invalid suffix, or malformed argument can be detected after motion has already occurred. | Buffer side-effecting statements until the complete canonical argument object passes validation. |
| P1-4 | `flashcua_rua/stream_pipeline.py` — `_feed_raw_text`, `_select_needed_python_stmts` | Raw assistant Python preceding a non-Python tool can execute through the dependency selector even when RIL is disabled. | Restrict raw execution to explicitly recognized RIL or canonical Python tool payloads. Never execute unrelated assistant prose as Python. |
| P1-5 | `flashcua_rua/adapters/hexashell_hook.py` — `_make_episode_answer_wrapper`, `_run_nonstream_loop` | Invalid arguments return `"Invalid python tool arguments: ..."`, which `_TOOL_ERROR_RE` does not recognize. Subsequent calls may execute after a rejected call. | Return structured execution status and halt on validation failure. |
| P1-6 | `flashcua_rua/adapters/hexashell_hook.py` — `_sync_idle_compaction`; `flashcua_rua/context_compressor.py` | Appending conversation messages increments `_flashcua_conv_rev`. A snapshot with an unchanged prefix and newly appended messages is consequently discarded, while its compression savings are still recorded. | Distinguish append-only changes from prefix mutation. Record applied and discarded compactions separately. |
| P1-7 | `flashcua_rua/motion_transport.py` — `_compute_motion_diff`, `encode_observation` | Successful homography alignment excludes newly visible out-of-bounds regions from residual detection. Significant camera movement can produce `skip`, leaving the model with stale pixel coordinates. | Include newly exposed regions in change detection and force keyframes when viewpoint displacement or uncovered area exceeds a threshold. |
| P1-8 | `flashcua_rua/eval_runner.py` — `probe_serving_endpoints`; `flashcua_rua/serving_profile.py` | Strict verification accepts an effective profile different from the requested ablation profile without checking whether it is an authorized fallback. It can also accept inventory-provided profile names without live confirmation of the effective serving parameters. | Require the effective profile to belong to the requested fallback ladder and verify live serving parameters against the resolved profile. |
| P1-9 | `scripts/serve_fast_vllm.sh` — profile JSON emission; `flashcua_rua/eval_runner.py` — `_profile_file_matches_endpoint` | The launcher writes `host=node_host`, while the default evaluation endpoint is `127.0.0.1`. The matching function rejects the ordinary local hostname against loopback. A default local launch can fail strict verification. | Store and validate bind address, reachable endpoint and physical hostname separately. Support verified local aliases. |
| P1-10 | `scripts/run_prelaunch_review.sh` — `build_review_bundle` | All three pytest branches capture `$?` after `! command`, producing zero when pytest fails. Failed tests can be advertised as successful. | Capture the original command status directly and propagate failure to the review gate. |

### Concrete RIL guard regression

In `flashcua_rua/action_dsl.py`, consider this single-arm input.

```python
results = [@g(x)]
@g(y)
```

The first macro is embedded in a list expression. It is expanded without registering a pending motion guard. Consequently, the second movement can execute even if the first movement failed.

A second example demonstrates the dynamic gripper inconsistency.

```python
opening = "0.01"
r = @gr(opening)
@g(target)
```

The static classifier recognizes `"0.01"` as a closing grasp. The generated dynamic predicate does not.

### Correct pytest exit-code capture

In `scripts/run_prelaunch_review.sh`, replace the negated-command status pattern with the following equivalent for each pytest backend.

```bash
pytest_rc=0
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  "${PYTEST_BIN}" -q tests/ --tb=short \
  > "${PYTEST_LOG}" 2>&1 || pytest_rc=$?
```

The review may still collect diagnostics after failure, but its final exit status must reflect the test failure.

---

## 4. P2 — Maintainability, robustness and metrics

| ID | Exact file and location | Defect | Concise fix |
|---|---|---|---|
| P2-1 | `flashcua_rua/vision_cache.py` — `_clone_packet` | `views=list(packet.views)` copies the container while retaining mutable `EncodedView` instances shared with cache entries. | Freeze `EncodedView` or clone each view individually. |
| P2-2 | `flashcua_rua/adapters/hexashell_hook.py` — `_flush_turn_r2_commits`; `flashcua_rua/summarize.py` — `_extract_episode_record` | `wire_bytes` generally measures JPEG payload bytes. Base64 expansion, data-URI overhead and retransmitted history are excluded. | Rename to `jpeg_payload_bytes` or measure actual serialized request bytes. |
| P2-3 | `flashcua_rua/adapters/hexashell_hook.py` — `_make_episode_setup_wrapper` | Baseline settings are modified before `_is_upstream_baseline()` returns. The advertised unmodified upstream baseline is therefore potentially different from upstream defaults. | Perform the baseline check before changing episode settings. Document intentional shared benchmark settings. |
| P2-4 | `flashcua_rua/config.py`; `flashcua_rua/serving_profile.py` | Serving-profile names and aliases are maintained independently. All three ngram profiles also share one mutable `_NGRAM_SPEC` dictionary despite the frozen dataclass. | Establish a single profile registry and immutable speculative configurations. |
| P2-5 | `flashcua_rua/action_dsl.py`; `flashcua_rua/stream_pipeline.py`; `flashcua_rua/adapters/hexashell_hook.py` | Multiple independent lexical scanners, macro detectors, JSON validators, error regexes and execution rules create semantic drift. | Consolidate lexical analysis and tool validation into shared modules with one structured error contract. |
| P2-6 | `flashcua_rua/eval_runner.py` — `find_existing_result`, `_quarantine_invalid_results`; `flashcua_rua/summarize.py` | Result scanning repeatedly traverses all episode directories. Malformed seed/layout fields can raise outside guarded parsing. Completely malformed JSON is skipped by quarantine. | Build a validated result index once, handle invalid identities consistently, and quarantine corrupt artifacts safely. |

---

## 5. Module-level assessment

| Module | Verdict | Primary concern |
|---|---|---|
| `config.py` | Conditional | GPU provenance trust and duplicated profile definitions |
| `action_dsl.py` | FAIL | Incomplete guard coverage and excessive compiler complexity |
| `context_compressor.py` | Conditional | Snapshot integration and accounting |
| `stream_pipeline.py` | FAIL | Premature execution and raw-text ambiguity |
| `motion_transport.py` | FAIL | Stale observations after viewpoint changes |
| `vision_cache.py` | Conditional | Mutable cached views |
| `serving_profile.py` | Conditional | Mutable profile data and policy consistency |
| `adapters/hexashell_hook.py` | FAIL | Execution error propagation, compaction and baseline fidelity |
| `eval_runner.py` | FAIL | Hardware binding and sandbox verification |
| `summarize.py` | Conditional | Metric semantics and corrupt-result handling |
| `shm_isolation.py` | FAIL | Incomplete kernel enforcement |

## 6. Required regression tests before launch

- [ ] Landlock ABI 1/2 rejection and independently verified isolation.
- [ ] Parent, child, sidecar and review-process zero-SHM enforcement.
- [ ] Rejection of serving processes whose actual GPU UUIDs conflict with declared provenance.
- [ ] SAM3 process/device provenance verification.
- [ ] Embedded RIL motion failures and dynamic grasp holding checks.
- [ ] Split SSE arguments containing late duplicate keys with zero premature motion.
- [ ] Rejected Python arguments preventing subsequent tool execution.
- [ ] Append-only conversation updates preserving valid idle compaction.
- [ ] Camera translations exposing previously unseen image regions.
- [ ] Cache mutation isolation.
- [ ] Localhost serving-profile round-trip verification.
- [ ] Deliberately failing pytest returning a nonzero review status.

## Final decision

**FAIL — DO NOT LAUNCH.**

The pure-harness architecture and inference-only ngram approach satisfy the intended algorithmic restrictions in the supplied implementation. The mandatory hardware and shared-memory guarantees remain insufficiently enforced, and several execution defects can invalidate benchmark results.

Resolve all P0 and P1 findings before GPU launch, then rerun the regression suite with corrected exit-code reporting.
