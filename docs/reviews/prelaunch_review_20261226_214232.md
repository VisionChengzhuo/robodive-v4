# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_214232`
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

**Launch recommendation: BLOCKED.** All 163 local tests passed, but additional CPU-only checks exposed violations of the hard constraints.

## Constraint assessment

| Constraint | Verdict | Finding |
|---|---|---|
| Zero model training | PASS | No training implementation found. DFlash2 only probes compatibility. |
| Zero forbidden execution paths | FAIL | Environment filtering permits legacy feature flags. |
| Zero `/dev/shm` writes | FAIL | Script validation and filesystem safeguards are incomplete. |
| RTX PRO 5000 / Yinhe H200 only | FAIL | Remote hardware provenance and GPU binding are insufficient. |
| Conciseness, uniqueness, correctness | FAIL | Reproducible compiler, cache, and validation defects. |

## P0 — Launch blockers

| File and lines | Defect | Concise fix |
|---|---|---|
| `flashcua_rua/eval_runner.py:115–121,907–937` | Confirmed that `HEXASHELL_K=5`, `HEXASHELL_BOK=1`, `HEXASHELL_MC=1`, `HEXASHELL_S1=1`, `HEXASHELL_JEV=1` and `FLASHCUA_CAG=1` survive environment sanitization. | Replace broad prefix inheritance with an explicit allowlist of required environment variables. |
| `flashcua_rua/eval_runner.py:972–990,1450–1461` | External episode scripts can bypass shared-memory validation through variable indirection. A synthetic script containing an indirect `/dev/shm` write passed validation. | Restrict execution to audited scripts and enforce read-only `/dev/shm` at the process or container boundary. |
| `flashcua_rua/eval_runner.py:297–328,675–709` | Remote GPU verification trusts supplied metadata. Any H200 host can qualify, and unreachable endpoints can proceed unverified. | Require trusted, live endpoint-to-device verification, enforce Yinhe provenance for H200, and reject unverifiable endpoints. |
| `scripts/serve_fast_vllm.sh:170–211,237,447–454` | GPU UUIDs are collected but never assigned back to `CUDA_VISIBLE_DEVICES`. Numeric device selection can diverge from the verified physical devices. | Export the verified UUID list before launching vLLM and validate tensor-parallel size against it. |
| `scripts/serve_fast_vllm.sh:236–268,447–454` | Redirecting caches and disabling NCCL shared memory does not guarantee zero shared-memory writes from vLLM or its workers. | Enforce read-only `/dev/shm` for the entire process tree and verify startup under that restriction. |

## P1 — Correctness defects

| File and lines | Defect | Concise fix |
|---|---|---|
| `flashcua_rua/action_dsl.py:221–236,279–319` | Malformed actions such as `@g(,xyz)` and `@gr(,0)` compile into executable robot commands. Dual-arm `@g(arm="left")` also passes without a target. | Reject empty arguments and validate required parameters before expansion. |
| `flashcua_rua/vision_cache.py:129–133` and `flashcua_rua/motion_transport.py:679–681` | Rounded TCP cache keys collide across motion thresholds. Reproduced a cached `skip` where fresh encoding returned `keyframe`. | Preserve exact TCP values or include the motion-gating decision in the cache key. |
| `flashcua_rua/context_compressor.py:558–562,586–600` | A failed background worker clears its future before the consumer can inspect it, potentially losing exceptions. | Retain failed futures until consumed and propagate errors deterministically. |
| `flashcua_rua/adapters/hexashell_hook.py:745–755,1054–1064` | Compaction failures are silently swallowed, and snapshot restoration assumes the conversation prefix remained unchanged. | Record failures and verify snapshot identity or conversation revision before replacing messages. |
| `flashcua_rua/summarize.py:74–81,153–174` | `bool("false")` evaluates to true. Missing durations become zero, and duplicate episodes silently overwrite earlier results. | Validate result schemas, require valid durations, and explicitly reject or resolve duplicates. |
| `scripts/run_prelaunch_review.sh:43–59` | Creates review directories before validating their resolved destination. Its temporary-directory fallback also uses `/tmp` without revalidation. | Validate every destination before creation and use a verified `/var/tmp` directory. |

## P2 — Maintainability and conciseness

| File and lines | Defect | Concise fix |
|---|---|---|
| `flashcua_rua/config.py:18–93` and `flashcua_rua/eval_runner.py:44–130` | Multiple inconsistent forbidden-token policies. | Centralize normalization and validation for configuration, environment and CLI inputs. |
| `flashcua_rua/action_dsl.py:63–524` | Repeated implementations of quote, delimiter, comment and macro scanning. | Consolidate into one shared lexical scanner. |
| `flashcua_rua/stream_pipeline.py:1418–1455` | Recompiles the complete statement history for every incremental statement, producing quadratic cumulative work. | Maintain incremental compiler state and guard dependencies. |
| `flashcua_rua/serving_profile.py:216` and `scripts/serve_fast_vllm.sh:18` | Inconsistent default multimodal image limits of 16 and 96. | Define one shared default and validate it against the selected harness preset. |
| `flashcua_rua/eval_runner.py:872–880,898–903` | Redundant compatibility branches for an in-repository method that already exists. | Call `HarnessConfig.merge_overrides()` directly. |

## Verification

- **163/163 existing tests passed** locally.
- Confirmed forbidden environment leakage, indirect shared-memory write acceptance, malformed DSL acceptance and incorrect motion-cache reuse.
- Encountered a local OpenCV/NumPy binary incompatibility. The NumPy fallback remained operational.
- Five-token n-gram speculative decoding is inference-only and does not constitute K=5 Best-of-K or drafter training.
- No KML connections, GPU workloads, model training or actual shared-memory write probes were performed.
- No source files were modified.

**Final verdict: FAIL — 5 P0, 6 P1, 5 P2.** Resolve all P0 and P1 findings and add regression coverage before launching experiments.
