# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261227_014136`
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

## Pre-launch review — NO-GO

**Launch blocked.** The supplied pytest run passes, but passing tests do not establish compliance with all five hard constraints.

### P0 — Launch blockers

| File | Defect | Required fix |
|---|---|---|
| `flashcua_rua/action_dsl.py` | Reassigning a pending motion result clears its guard. A failed grasp can be followed by motion without checking `.holding`. | Preserve pending motion results independently of user-variable rebinding. |
| `flashcua_rua/stream_pipeline.py` | Early execution of supposedly safe Python expressions can permit indirect actuator calls through rebound names. | Defer arbitrary Python execution until complete argument validation. Restrict speculative execution to isolated, read-only perception operations. |
| `flashcua_rua/eval_runner.py` | Serving and SAM3 provenance verification can accept reported GPU metadata without establishing sufficiently strong binding to the actual serving process. | Require endpoint-bound GPU evidence, verified process ownership and active UUID matching. Reject unverifiable endpoints. |
| `flashcua_rua/shm_isolation.py` | Process-wide isolation state can overstate the protection provided by thread-local Landlock enforcement. | Establish isolation before creating threads or launching subprocesses. |
| `scripts/serve_fast_vllm.sh` | An inner-isolation marker combined with `NoNewPrivs` cannot independently establish filesystem write restrictions. | Require verified read-only mounts or independently enforced isolation for every execution path. |
| `scripts/run_prelaunch_review.sh` | Python bootstrap can occur before inherited bytecode-cache destinations are sanitized. | Set `PYTHONDONTWRITEBYTECODE=1`, clear unsafe cache variables and use `python -B` from the first interpreter invocation. |

A concrete regression case for the first defect is visible directly in the supplied compiler.

```python
r = @gr(0)
r = None
@g([0.1, 0.2, 0.3])
```

When the grasp returns `ok=True, holding=False`, the subsequent `goto` must never execute. The same-scope reassignment currently removes the pending guard.

Landlock and `NoNewPrivs` have distinct guarantees. See the [Linux Landlock documentation](https://docs.kernel.org/userspace-api/landlock.html) and [Linux no_new_privs documentation](https://docs.kernel.org/userspace-api/no_new_privs.html).

### P1 — Correctness defects

| File | Defect | Concise fix |
|---|---|---|
| `flashcua_rua/action_dsl.py` | Conflicting gripper arguments such as `@gr(opening=1, close=True)` pass structural validation. | Require exactly one opening/close argument across all aliases. |
| `flashcua_rua/adapters/hexashell_hook.py` | Independently compiled non-streaming Python calls can lose cross-call grasp guards. | Share cumulative guard state across calls within each turn. |
| `flashcua_rua/context_compressor.py` | Scalar picture references can lose pinned-image metadata during compaction. | Resolve picture IDs against the original metadata before eviction. |
| `flashcua_rua/motion_transport.py` | Homography validation can accept reflections or projective singularities crossing the frame. | Validate orientation and consistent denominator signs across the image. |
| `flashcua_rua/vision_cache.py` | Invalidated in-flight encodings can still return stale packets for subsequent delivery. | Carry generation checks through encoding, delivery and history commit. |
| `flashcua_rua/serving_profile.py` | Incomplete live serving parameters can leave speculative-decoding configuration insufficiently verified. | Require every profile-defining parameter and reject missing or conflicting values. |
| `flashcua_rua/summarize.py` | Permissive integer conversion can collapse distinct episode identifiers. | Reject boolean and fractional seed/layout values before canonicalization. |
| `tests/test_serving_and_summarize.py` | The `0555` fixture can demonstrate ordinary filesystem permission denial without proving sandbox enforcement. | Compare writable disposable fixtures before and after applying the actual isolation policy. |
| `scripts/run_prelaunch_review.sh` | CLI-based agent invocation conflicts with the supplied AGENTS.md delegation rules. | Remove CLI agent dispatch and use the authorized T3 Code mechanism. |

### P2 — Conciseness and maintainability

- **`flashcua_rua/action_dsl.py`** — Consolidate duplicated macro scanning, argument reconstruction and gripper classification. The current compiler has excessive interacting state.
- **`flashcua_rua/adapters/hexashell_hook.py`** — Remove obsolete optional-import fallbacks for internal modules. Fail explicitly when required components are unavailable.
- **`flashcua_rua/config.py` and `flashcua_rua/serving_profile.py`** — Maintain one authoritative serving-profile registry and validation implementation.
- **`tests/test_serving_and_summarize.py`** — Split large round-numbered regression tests into focused, independently diagnosable tests.

### Hard-constraint assessment

| Constraint | Assessment |
|---|---|
| Pure harness, zero training | No training implementation identified in reviewed material |
| Zero prohibited algorithm paths | No prohibited algorithm implementation identified |
| Zero `/dev/shm` writes | **BLOCKED** |
| Strict RTX PRO 5000 / Yinhe H200 only | **BLOCKED** |
| Correctness, uniqueness and conciseness | **FAIL** |

Five-token n-gram speculative decoding is distinct from Best-of-K generation and does not itself violate the training or algorithm restrictions.

**Verification limitation:** The supplied repository text contains a substantial truncation, and I could not independently retrieve the complete workspace or rerun pytest. Findings involving omitted implementation sections require confirmation against the complete source. The visible DSL guard defect alone is sufficient to withhold approval.

No KML connection, GPU operation, training job or experiment was performed.

**Final verdict — NO-GO.** Resolve the P0 defects and demonstrate their regression tests before launch.
