# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_200649`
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

# Pre-launch review — FAIL ⛔

**3 P0, 6 P1, 4 P2 findings.** Do not launch until the P0 and P1 defects are resolved.

Reviewed all ten requested modules, both shell scripts, and the test suite. **138 tests passed** locally in 7.63 seconds. Additional targeted checks exposed defects outside existing test coverage.

## Hard constraints

| Constraint | Verdict | Finding |
|---|---|---|
| Zero model training | ✅ PASS | No training implementation found. DFlash compatibility probing is read-only. |
| Zero forbidden legacy paths | ⚠️ FAIL | No native legacy implementation found, but external execution and environment inheritance remain insufficiently restricted. |
| Zero `/dev/shm` writes | ❌ FAIL | Unchecked temporary output paths and inherited cache variables. |
| Strict no A800 | ❌ FAIL | Endpoint provenance and device selection are insufficiently enforced. |
| Conciseness, uniqueness, correctness | ❌ FAIL | Compiler, configuration, cache, and evaluation defects. |

## P0 — Launch blockers

| ID | Location | Defect and concise fix |
|---|---|---|
| P0-01 | `flashcua_rua/eval_runner.py:87–154, 636–650, 808–815` | **GPU provenance bypass.** `--verified-non-a800` accepts unverified remote endpoints. Local endpoints and SAM3 services can use GPUs independently of the checked simulator device. Require trusted per-endpoint hardware inventory, validate SAM3, and bind physical GPU UUIDs consistently. |
| P0-02 | `flashcua_rua/eval_runner.py:55–64, 579–607` · `scripts/serve_fast_vllm.sh:470–473` | **Shared-memory write escape.** Inherited `PYTHONPYCACHEPREFIX` and `XDG_CACHE_HOME` can still point into `/dev/shm`. The serving-profile `.tmp` output can follow an unchecked symlink outside the cache root. Enforce safe environment defaults before interpreter startup and use securely created temporary files in validated directories. |
| P0-03 | `flashcua_rua/eval_runner.py:43–54, 580–584, 1006–1018` | **Unrestricted external execution.** The RoboDojo episode script bypasses the internal harness execution path. `K=5` and `BOK=1` also survive environment sanitization. Remove unrestricted script execution or require an audited entrypoint with an explicit environment allowlist. |

## P1 — Correctness defects

| ID | Location | Defect and concise fix |
|---|---|---|
| P1-01 | `flashcua_rua/action_dsl.py:55–67, 82–120` | **Malformed motion accepted.** `@g(x]` compiles into `robot.goto(x)`. Valid Python matrix multiplication `A @g(x)` is also misclassified. Use matching delimiter stacks and token-aware macro recognition. |
| P1-02 | `flashcua_rua/config.py:165–172` · `flashcua_rua/eval_runner.py:539–545` | **Ablation contamination.** `--bench robodojo --ablation A1 --config-json '{}'` resolves to LIBERO-Pro defaults with streaming and motion transport enabled. Merge overrides onto the selected preset and reject conflicting benchmark identities. |
| P1-03 | `flashcua_rua/vision_cache.py:257–318` · `flashcua_rua/motion_transport.py:746–762` | **Undelivered frames advance history.** Default `get_or_encode()` commits skipped frames. Repeated small changes can accumulate indefinitely without transmission. Commit only explicitly delivered, nonempty packets. The adapter already uses a safer deferred-commit path. |
| P1-04 | `flashcua_rua/adapters/hexashell_hook.py:780–797, 842–889` | **Orphaned delta frames.** A delta can depend on a provisional keyframe subsequently discarded by latest-eight retention. Preserve dependency chains or regenerate retained deltas as keyframes when their references disappear. |
| P1-05 | `flashcua_rua/context_compressor.py:548–586` | **Lost compaction request race.** A request queued after the worker checks `_queued_request` but before its future becomes done can remain unprocessed. Make worker retirement and pending-request ownership atomic under the scheduler lock. |
| P1-06 | `flashcua_rua/summarize.py:133–165, 213–247` | **Invalid benchmark comparisons.** Missing episodes disappear from the denominator, and comparisons accept different episode cohorts. Report manifest coverage and reject unmatched or incomplete cohorts before calculating speedup and success-rate differences. |

## P2 — Maintainability and precision

| ID | Location | Concise fix |
|---|---|---|
| P2-01 | `flashcua_rua/config.py:197–312` | Replace repeated ablation dictionaries with incremental preset overrides. Preserve resolved configurations in regression tests. |
| P2-02 | `flashcua_rua/stream_pipeline.py:1381–1401` · `flashcua_rua/adapters/hexashell_hook.py:1280–1308` | Consolidate duplicated cumulative RIL compilation. The adapter currently bypasses the pipeline's per-call history isolation. |
| P2-03 | `flashcua_rua/vision_cache.py:198–318` | Extract shared cache lookup, key construction, encoding, and insertion logic from `preencode()` and `get_or_encode()`. |
| P2-04 | `flashcua_rua/serving_profile.py:264–265` · `scripts/serve_fast_vllm.sh:449–461` | Normalize GPU memory utilization once. The command rounds to two decimals while provenance records four, producing inaccurate experiment metadata. |

## Important distinctions

- `serving_profile.py:43–47` uses five speculative **ngram tokens**. This is compatible with the prohibition on K=5 Best-of-K candidate selection.
- `serving_profile.py:151–195` performs drafter configuration compatibility checks. No drafter training was found.
- `eval_runner.py:195` reads `/dev/shm` utilization through `statvfs`, which is permitted.

## Verification scope

- **138/138 existing tests passed.**
- Reproduced malformed RIL compilation, configuration contamination, unsafe environment inheritance, and skipped-frame history drift.
- No repository source modifications, KML connections, GPU workloads, or training were performed.
- Actual vLLM, HexaShell, and external simulator runtime behavior remains unverified. The review therefore cannot certify zero shared-memory writes across those dependencies.

**Final verdict: NO-GO.** Resolve P0-01 through P0-03 and P1-01 through P1-06, add regression tests, and repeat the pre-launch review.
