# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_223923`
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

**3 P0, 4 P1, 3 P2 findings. Do not launch until the P0 defects are resolved.**

Reviewed all ten requested modules and both shell scripts. All **184 existing tests passed**, but additional CPU-only checks reproduced defects outside the current test coverage.

## Hard constraints

| Constraint | Verdict |
|---|---|
| Pure harness, zero training | PASS for built-in code |
| Zero forbidden execution paths | FAIL — external script bypass |
| Zero `/dev/shm` writes | FAIL — prevention incomplete |
| RTX 5000 Pro / Yinhe H200 exclusively | FAIL — provenance bypass |
| Conciseness, uniqueness and correctness | FAIL |

## P0 — Launch blockers

### P0-1. H200 provenance is self-certified

**Files:** `scripts/serve_fast_vllm.sh:218–241,732–742`, `flashcua_rua/eval_runner.py:381–451,863–903`

The serving script automatically assigns `yinhe_dlc` to every detected H200. The runner subsequently accepts that generated metadata as evidence of Yinhe provenance. Remote endpoints can also pass verification without live GPU UUID confirmation.

**Fix:** Require independently verified cluster identity and GPU UUIDs. Reject missing, stale or conflicting hardware provenance before launching or sending inference requests.

### P0-2. External episode scripts bypass hard constraints

**File:** `flashcua_rua/eval_runner.py:1218–1247,1753–1764`

The lexical validator accepts the following script, confirmed locally:

```bash
export CUDA_VISIBLE_DEVICES=1
bash other.sh
```

This permits overriding the verified GPU selection and delegating execution to unchecked code containing training, forbidden legacy modes or shared-memory writes.

**Fix:** Remove arbitrary `--episode-script` execution from strict mode. Use the built-in runner or an immutable, audited allowlist of entry points with device isolation.

### P0-3. Shared-memory monitoring cannot guarantee zero writes

**Files:** `scripts/serve_fast_vllm.sh:266–309,391–435`, `flashcua_rua/eval_runner.py:520–565,1541–1571,1651–1684`

The implementation redirects caches and periodically checks `/dev/shm`. Short-lived writes can disappear between snapshots. The shell monitor additionally exempts every new filename containing `res`. Standalone single-episode execution bypasses the continuous monitor.

**Fix:** Enforce read-only or inaccessible `/dev/shm` for the complete serving and evaluation process trees. Fail closed when isolation is unavailable. Retain monitoring as secondary diagnostics.

## P1 — Correctness defects

| ID | File and lines | Defect and concise fix |
|---|---|---|
| P1-1 | `flashcua_rua/stream_pipeline.py:1407–1425,1727–1857` | `[DONE]` is ignored and `finish_reason` is unchecked. Reproduced execution of a gripper command after `[DONE]` and raw RIL with `finish_reason="length"`. Stop at `[DONE]` and reject execution of incomplete buffered output. |
| P1-2 | `flashcua_rua/adapters/hexashell_hook.py:747–755,1067–1079,1953–1961` | Snapshot comparison checks only role and lengths. Equal-length content changes can be overwritten by stale asynchronous compression. Use a conversation revision counter or content-sensitive comparison. |
| P1-3 | `flashcua_rua/motion_transport.py:697–707,804–819` | The gripper mask suppresses observation changes as well as homography features. A synthetic frame with substantial wrist-region changes produced `skip`. Restrict masking to motion estimation or independently detect foreground changes and force delivery. |
| P1-4 | `flashcua_rua/summarize.py:361–390` | Mixed-fingerprint summaries silently overwrite matching episodes across runs. Two opposite outcomes produced one episode with 100% success in a local reproduction. Include the fingerprint in aggregation keys or reject ambiguous duplicates. |

## P2 — Maintainability and validation

| ID | File and lines | Defect and concise fix |
|---|---|---|
| P2-1 | `flashcua_rua/config.py:199–229` | Numeric range checks accept fractional image limits and boolean token budgets. Require positive integers with explicit boolean rejection. |
| P2-2 | `flashcua_rua/adapters/hexashell_hook.py:250,313–327,1577–1582` | An episode-level `StreamPipeline` is allocated and stored but never consumed. Remove the unused instance or reuse it with explicit per-turn state reset. |
| P2-3 | `scripts/run_prelaunch_review.sh:187–194,217–223` | The primary uncommitted review omits the requested constraint prompt, while the fallback truncates each source file to 4,000 characters. Ensure every review receives the complete constraints and full relevant source. |

## Clean findings

- `flashcua_rua/action_dsl.py` — no confirmed blocking defect in the reviewed macro and guard paths.
- `flashcua_rua/context_compressor.py` — no direct shared-memory writes identified.
- `flashcua_rua/vision_cache.py` — in-process frame caching, with no training path identified.
- `flashcua_rua/serving_profile.py` — five-token n-gram speculative decoding is distinct from K=5 Best-of-K. The DFlash compatibility probe does not train a drafter.
- No built-in SFT, RL, LoRA, FSQ, drafter training, v3_async, Decision2, CAG, MC, S1 or JEV execution implementation was identified.

## Verification

- **Existing tests:** 184 passed.
- **Additional checks:** Reproduced the script-validation bypass, streaming termination defect, wrist-frame suppression, mixed-fingerprint overwrite and numeric validation weakness.
- **GPU/KML operations:** None.
- **Source modifications:** None. Review only.

**Release decision: NO-GO.** Resolve all P0 findings and the P1 correctness defects before collecting benchmark results. Runtime GPU provenance and zero-shared-memory compliance remain unverified on actual serving infrastructure.
