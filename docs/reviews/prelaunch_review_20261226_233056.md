# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_233056`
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

**Launch decision: NO-GO.** I found three P0 blockers, four P1 defects, and three P2 issues across the requested modules and supporting launch infrastructure.

Local verification completed with **207 tests passed and one intentionally excluded**. No GPU workloads were launched, no KML servers were accessed, and no repository files were modified.

## 1. Hard-constraint verdict

| Constraint | Verdict | Finding |
|---|---|---|
| Zero model training | PASS | No executable SFT, RL, LoRA training, FSQ training, optimizer, backward pass, or drafter-training implementation found. |
| Zero forbidden legacy paths | **FAIL** | Strict endpoint verification accepts a forbidden serving profile. |
| Zero `/dev/shm` writes | **FAIL** | Isolation can be incorrectly recognized as active. One test explicitly attempts shared-memory writes. |
| RTX PRO 5000 / Yinhe H200 only | **FAIL** | SAM3 hardware verification accepts H200 outside Yinhe. |
| Conciseness, uniqueness, correctness | **FAIL** | Streaming argument inconsistencies, cache ownership problems, and duplicated validation logic remain. |

The existing n-gram speculative decoding configuration with five speculative tokens is distinct from K=5 Best-of-K. The DFlash compatibility probe performs no training. Both are acceptable under the stated constraints.

## 2. P0 — Launch blockers

### P0-1. Forbidden serving profiles pass strict verification

**Files**

- `flashcua_rua/eval_runner.py:926–950,967–970,1076–1078,1243–1248`
- `flashcua_rua/config.py:17–26,276–283`

`HarnessConfig` validates serving profiles against an allowlist, but endpoint verification accepts arbitrary nonempty profile names from inventory, profile files, and live `/models` responses.

**Reproduced locally:** A mocked endpoint reporting `effective_profile="v3_async"` passed `probe_serving_endpoints(..., strict=True)` and returned `v3_async` as its verified profile.

**Fix:** Canonicalize and validate every externally supplied profile against the same allowlist before accepting provenance. Reject forbidden names, unknown profiles, and conflicting declarations.

### P0-2. `/dev/shm` isolation can falsely report success

**File:** `flashcua_rua/shm_isolation.py:297–314,427–429`

The Landlock verification branch trusts an environment marker combined with `NoNewPrivs`. The latter does not establish that a Landlock filesystem restriction has been installed.

When this check succeeds incorrectly, `build_kernel_shm_wrapped_cmd()` returns the original command without applying isolation.

**Reproduced locally:** Mocking the two conditions produced `(True, 'landlock')` and an unwrapped command.

**Fix:** Always install the Landlock rules for workloads unless an independently verified read-only mount is active. Never use the environment marker as sufficient evidence of filesystem isolation.

### P0-3. SAM3 accepts H200 outside Yinhe

**Files**

- `flashcua_rua/eval_runner.py:1092–1145`
- `flashcua_rua/eval_runner.py:1855–1860`
- `flashcua_rua/eval_runner.py:295–310`
- `scripts/serve_fast_vllm.sh:225–245`

SAM3 validates GPU type and cluster membership separately. It only validates the Yinhe hostname when the reported cluster already equals `yinhe_dlc`.

**Reproduced locally:** The following mocked provenance was accepted.

```json
{
  "gpu_type": "H200",
  "gpu_uuids": ["GPU-123"],
  "cluster": "kml_5kpro",
  "node_host": "kml-1"
}
```

Additionally, generic PAI environment variables are accepted as evidence of Yinhe membership, and the default SAM3 URL can escape the explicit live-probe branch.

**Fix:** Centralize and enforce the hardware/cluster pairing for every endpoint and launcher.

| GPU | Required cluster |
|---|---|
| RTX PRO 5000 | `kml_5kpro` |
| H200 | Verified `yinhe_dlc` |
| A800 or unknown | Reject |

Require live verification of every effective SAM3 endpoint, including automatically generated URLs.

## 3. P1 — High-priority correctness defects

| ID | Exact location | Defect | Concise fix |
|---|---|---|---|
| P1-1 | `flashcua_rua/stream_pipeline.py:607–638,1886–1896` and `flashcua_rua/adapters/hexashell_hook.py:56–74` | Streaming accepts empty argument keys and duplicate `code` fields. The incremental parser executes the first value, while standard JSON decoding retains the last. | Enforce one canonical string-valued `code` field. Reject empty and duplicate keys consistently before dispatch. |
| P1-2 | `flashcua_rua/shm_isolation.py:344–380` | The helper compiler validates its cache root but does not validate the nested `bin` directory before writing source and executable files. A pre-existing symlink can redirect writes outside the validated directory. | Validate every destination component and use symlink-safe file creation before isolation is installed. |
| P1-3 | `flashcua_rua/serving_profile.py:41–61,236,307–312,337–338` | Custom `ServingProfile` instances accept unrestricted `extra_args`, speculative configurations, and cache types. The command builder forwards them directly. | Allowlist serving arguments, restrict speculative decoding to approved n-gram settings, and reject shared-memory cache backends. |
| P1-4 | `tests/test_serving_and_summarize.py:2799–2834` | The isolation test explicitly attempts file creation, directory creation, symlink creation, and `mkstemp` against real `/dev/shm`. A broken isolation implementation could allow those writes. | Exercise mutation-denial tests against a disposable filesystem fixture. Keep production `/dev/shm` checks read-only. |

### Confirmed streaming discrepancy

The following inputs were tested with a mock executor.

| Tool arguments | Actual streamed execution | Expected |
|---|---|---|
| `{"code":"a()","code":"b()"}` | `a()` | Reject ambiguous arguments |
| `{"":"a()"}` | `a()` | Reject missing canonical key |

Both completed without an early abort. This undermines the consistency of streamed execution and recorded tool-call history.

## 4. P2 — Maintainability and robustness

| ID | Exact location | Defect | Concise fix |
|---|---|---|---|
| P2-1 | `flashcua_rua/vision_cache.py:260–267,352–354` | Cached packets and previous-frame arrays are returned by reference. Callers can mutate shared cache state after the lock is released. | Return immutable snapshots or defensive copies. |
| P2-2 | `flashcua_rua/context_compressor.py:413,424` | Tool-output byte savings use Python character counts. UTF-8 text produces inaccurate telemetry. | Measure encoded byte lengths consistently. |
| P2-3 | `flashcua_rua/config.py:29–164`, `flashcua_rua/eval_runner.py:313–525,907–1148`, `scripts/serve_fast_vllm.sh:153–263` | Hardware and forbidden-mode policies are implemented independently across several paths. Their behavior has already diverged. | Establish one shared Python policy module and invoke it from the launcher, evaluator, and serving-profile builder. |

## 5. Module-by-module assessment

| Module | Assessment |
|---|---|
| `flashcua_rua/config.py` | Presets and configuration validation are generally sound. Reuse validation at external boundaries. |
| `flashcua_rua/action_dsl.py` | No additional blocking defect confirmed. The 2,375-line implementation and large compiler function warrant simplification. |
| `flashcua_rua/context_compressor.py` | Core eviction and reasoning-preservation behavior passed local tests. P2 telemetry defect. |
| `flashcua_rua/stream_pipeline.py` | **P1.** Canonical argument parsing is inconsistent. |
| `flashcua_rua/motion_transport.py` | No additional blocking defect confirmed in the reviewed transport and fallback paths. |
| `flashcua_rua/vision_cache.py` | **P2.** Mutable cache state escapes ownership boundaries. |
| `flashcua_rua/serving_profile.py` | **P1.** Custom profiles bypass serving restrictions. |
| `flashcua_rua/adapters/hexashell_hook.py` | **P1.** Streaming and non-streaming argument interpretation diverge. |
| `flashcua_rua/eval_runner.py` | **P0.** Forbidden profile acceptance and incomplete hardware provenance enforcement. |
| `flashcua_rua/summarize.py` | No additional blocking defect confirmed. Existing fingerprint, cohort, and result-validation tests passed. |
| `flashcua_rua/shm_isolation.py` | **P0.** Isolation verification is insufficient. |

## 6. Verification and release gate

- **207 tests passed** across the local CPU-only test runs.
- **One test excluded** because it explicitly attempts mutations on the real `/dev/shm` mount.
- Independently reproduced forbidden profile acceptance, invalid H200 provenance acceptance, false isolation recognition, and malformed streaming dispatch.
- Real GPU behavior, external HexaShell dependencies, and production vLLM serving remain unverified.

**Final verdict: FAIL — 3 P0 / 4 P1 / 3 P2.**

Resolve all P0 and P1 findings and add regression tests before launching any evaluation. The repository contains a pure-harness implementation, but its current enforcement boundaries cannot guarantee the requested hard invariants.
