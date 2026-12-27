# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_182720`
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

**Verdict: NO-GO.** Found 3 P0, 7 P1, and 5 P2 defects across the requested modules and launch scripts.

Local CPU-only test results were **70 passed, 1 failed**. Additional mock-stream probes confirmed execution-order and duplicate-execution risks. No GPU, KML server, model weights, or training jobs were accessed.

## 1. Hard-constraint compliance

| Constraint | Verdict | Finding |
|---|---|---|
| Zero model training | ✅ PASS | No SFT, RL, LoRA, FSQ, or drafter-training implementation found. |
| Zero forbidden execution paths | ⚠️ PARTIAL | No native forbidden implementation found. Validation and external-wrapper enforcement remain incomplete. |
| Zero `/dev/shm` writes | ❌ FAIL | Output and cache path protections are incomplete. |
| Strict NO A800 | ❌ FAIL | The serving launcher lacks hardware enforcement, and remote endpoints are unverified. |
| Conciseness, uniqueness, correctness | ❌ FAIL | Streaming correctness defects, duplicated logic, and unreliable ablation isolation. |

The five speculative tokens in `serving_profile.py:43–47` are n-gram prompt lookup. They do not constitute K=5 Best-of-K or drafter training.

## 2. P0 — Launch blockers

| ID | Exact location | Defect and concise fix |
|---|---|---|
| P0-01 | `scripts/serve_fast_vllm.sh:118–139,222–228` | **No GPU allowlist before vLLM launch.** An A800 host can execute the serving command. Validate every selected physical GPU against the RTX PRO 5000 / authorized Yinhe H200 allowlist, enforce device visibility, and abort on unavailable verification. |
| P0-02 | `flashcua_rua/eval_runner.py:48–96,457–464,503–521,633–644` | **Hardware enforcement is incomplete.** Endpoint validation only checks textual A800 references. An IP-address endpoint can serve from an A800, and direct single-episode execution bypasses the worker environment configuration. Require verified endpoint inventory, enforce GPU binding in every entry point, and restrict external wrappers. |
| P0-03 | `flashcua_rua/eval_runner.py:292–307,494–495,684–691,726–728,767`; `scripts/serve_fast_vllm.sh:101–144`; `scripts/run_prelaunch_review.sh:34–38` | **Zero-SHM guarantee is bypassable.** Validating a parent directory does not protect existing symlinked output files or cache subdirectories. The review script checks `TMPDIR` lexically. Validate every effective write destination, reject symlink escapes, sanitize inherited cache variables, and restrict runtime writes to approved persistent storage. |

**Additional SHM concern:** `NCCL_SHM_DISABLE=1` and an LRU multimodal cache alone cannot establish zero shared-memory writes across the entire vLLM process tree. Runtime filesystem enforcement or write auditing is required before certification.

## 3. P1 — Correctness defects

| ID | Exact location | Defect and concise fix |
|---|---|---|
| P1-01 | `flashcua_rua/stream_pipeline.py:967–976,1028–1030`; `flashcua_rua/adapters/hexashell_hook.py:1203–1210,1252–1281` | **Duplicate execution with late tool-call IDs.** A statement can execute under `call_0`, then receive a real ID and be executed again through `_answer()`. Track execution by immutable tool index and reconcile final IDs exactly once. |
| P1-02 | `flashcua_rua/stream_pipeline.py:884–922`; `flashcua_rua/adapters/hexashell_hook.py:1105–1140` | **Out-of-order motion execution.** Index 1 can execute before index 0 arrives. Maintain a contiguous next-executable index and defer unresolved calls. |
| P1-03 | `flashcua_rua/stream_pipeline.py:884–908`; `flashcua_rua/adapters/hexashell_hook.py:1069–1085`; `tests/test_stream_pipeline.py:302–319` | **Mixed-tool execution contract is inconsistent.** The existing test fails because `finish` blocks subsequent streamed Python, while the adapter may subsequently execute it before checking termination. Define terminal-call semantics, stop execution after `finish`, and align integration tests. |
| P1-04 | `flashcua_rua/action_dsl.py:418–424` | **Fail-fast guards can disappear.** Any conditional referencing a pending result clears its guard, including `if r is not None`. Consume guards only when a recognized success predicate actually controls the dependent motion. |
| P1-05 | `flashcua_rua/config.py:161–188`; `flashcua_rua/adapters/hexashell_hook.py:812–845`; `flashcua_rua/eval_runner.py:369–370` | **A0_serial and A1 are operationally indistinguishable.** Their presets are identical and both replace the original episode loop. Preserve the genuine serial baseline or explicitly consolidate the duplicate ablation. |
| P1-06 | `flashcua_rua/eval_runner.py:150–168,341–355,711–730`; `flashcua_rua/summarize.py:131–149,289–295` | **Evaluation provenance is unreliable.** The fingerprint records the requested serving profile without verifying the actual server or fallback profile. Standalone summarization also ignores run fingerprints by default. Record verified effective serving configuration and reject incompatible or unverified results. |
| P1-07 | `flashcua_rua/config.py:18–66,113–118`; `flashcua_rua/eval_runner.py:276–312,633–644` | **Forbidden-mode validation is incomplete.** Standalone `MC`, `S1`, and `--k=5` evade the denylist. Workers inherit arbitrary upstream environment flags, and the external episode wrapper bypasses hook guarantees. Use explicit allowed profiles, sanitized environments, and validated launch entry points. |

### Reproduced streaming failures

| Mock input | Observed behavior |
|---|---|
| Python arguments arrive before the real call ID | Consumed ID is `call_0`, final ID is `late`. |
| Tool index 1 arrives before index 0 | Execution order is `second()`, `first()`. |
| Truncated JSON containing a complete newline-terminated statement | `move()` executes before `truncated_tool_call` is reported. |
| Raw `@g(pos)` with `enable_ril_dsl=False` | Pipeline still dispatches `robot.goto(pos)`. |

The truncated-call case also requires an explicit policy for irreversible partial execution. Already executed actions must remain recorded and must never be replayed during recovery.

## 4. P2 — Maintainability and secondary correctness

| ID | Exact location | Defect and concise fix |
|---|---|---|
| P2-01 | `flashcua_rua/stream_pipeline.py:816–822,949–959`; `flashcua_rua/adapters/hexashell_hook.py:1087–1216` | Raw DSL execution ignores its feature flag, and the adapter duplicates the streaming parser. Gate raw DSL explicitly and expose call identity directly from one parser. |
| P2-02 | `flashcua_rua/context_compressor.py:327–346,382–402,435–446` | Image enumeration is duplicated. Scheduling also blocks on prior work and overwrites completed compaction statistics. Extract a shared iterator and coalesce pending work while retaining statistics. |
| P2-03 | `flashcua_rua/vision_cache.py:153–176,236–241,299–315` | The secondary step-index lookup repeats an already failed lookup using the same key. Repeated identical frames can accumulate step mappings indefinitely. Remove the redundant index or bound and use it independently. |
| P2-04 | `flashcua_rua/motion_transport.py:734–760,810–831`; `flashcua_rua/adapters/hexashell_hook.py:675–699` | Homography logic is duplicated. A partially delivered multi-view packet can advance full-frame history. Extract shared alignment logic and commit history according to delivered views. |
| P2-05 | `flashcua_rua/adapters/hexashell_hook.py:358–362,494–519,1380–1400`; `flashcua_rua/serving_profile.py:290–295` | Session-level dispatch patches are never restored, and the command builder's DFlash compatibility branch has no effect. Restore session methods during teardown and remove the redundant probe branch. |

## 5. Verification summary

```text
pytest
70 passed, 1 failed

FAILED tests/test_stream_pipeline.py::
test_stream_pipeline_skips_non_python_tool_call_with_code_arg
```

`git diff --cached --check` passed.

The review covered all ten requested modules and both shell scripts. External HexaShell behavior, actual vLLM filesystem activity, and physical GPU identity remain unverified because this was a local pre-launch review.

**Release gate:** Resolve all P0 and P1 findings, restore a green test suite, and demonstrate zero-SHM enforcement and verified GPU selection before launching.

No source files were modified.
