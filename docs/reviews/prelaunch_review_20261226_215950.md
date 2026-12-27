# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_215950`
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

**Verdict: NO-GO.** Found **3 P0, 4 P1, and 3 P2 defects**. All 170 existing tests passed, but additional targeted checks exposed gaps in the hard constraints.

Reviewed all ten requested modules, both launch scripts, and the test suite. Validation was local and CPU-only. No KML access, GPU usage, model loading, or training was performed.

## Hard-constraint audit

| Constraint | Verdict | Finding |
|---|---|---|
| Zero model training | Conditional PASS | No native training implementation. External episode scripts remain unrestricted. |
| Zero forbidden execution paths | FAIL | Native implementations are absent, but external script validation accepts forbidden flag variants. |
| Zero `/dev/shm` writes | FAIL | Startup monitoring detects some writes after they occur and cannot guarantee prevention. |
| No A800, only RTX 5000 Pro / Yinhe H200 | FAIL | GPU provenance checks are incomplete and do not enforce Yinhe-only H200 usage. |
| Conciseness, uniqueness, correctness | FAIL | Runtime correctness defects, duplicate accounting, and dead state remain. |

## P0 — Launch blockers

### P0-1. External episode scripts bypass pure-harness restrictions

**Files:** `flashcua_rua/eval_runner.py:983–1003,1463–1474`, `flashcua_rua/config.py:37–44`

The validator accepts scripts containing both of these commands, confirmed through local validation without executing them.

```bash
python train.py --sft
python runner.py --v3-async --best-of-k 5
```

The regex rejects underscore spellings but misses equivalent hyphenated variants, and arbitrary external scripts can invoke training or other unreviewed programs.

**Fix:** Remove arbitrary script execution from the strict launch path or restrict it to audited, immutable entry points with an explicit argument allowlist. Normalize flag spellings before validation.

### P0-2. GPU allowlist does not enforce hardware provenance

**Files:** `flashcua_rua/eval_runner.py:158–160,270–299,313–353,701–727,952–954`, `scripts/serve_fast_vllm.sh:193–220`

- Any H200 is accepted regardless of whether it belongs to Yinhe.
- Remote endpoint metadata can satisfy validation with an arbitrary hostname.
- The local UUID verification is skipped when `nvidia-smi` falls back to index/name-only output.
- Evaluation workers receive numeric CUDA indices instead of verified UUIDs.
- Live endpoint UUIDs can replace previously validated metadata without identity matching.

**Reproduced:** A mocked non-Yinhe remote H200 endpoint passed validation.

**Fix:** Require trusted cluster-to-GPU mappings, reject missing UUIDs, match live UUIDs against verified inventory, and pin CUDA workers to verified UUIDs. Require `yinhe_dlc` provenance for H200.

### P0-3. Zero shared-memory writes are not guaranteed

**Files:** `scripts/serve_fast_vllm.sh:245–278,457–469,513–542,612`, `flashcua_rua/eval_runner.py:944–980,1463–1474`

The serving launcher redirects caches and compares `/dev/shm` snapshots around startup. This cannot prevent or reliably detect:

- Transient files created and deleted between snapshots.
- Writes occurring after readiness.
- Changes excluded by filename filters.
- Writes by external episode scripts or simulator subprocesses.

**Fix:** Enforce read-only `/dev/shm` access for the entire server and evaluation process trees, fail closed when enforcement is unavailable, and retain snapshot monitoring as supplementary diagnostics.

## P1 — Correctness defects

| ID | Exact location | Defect and concise fix |
|---|---|---|
| P1-1 | `scripts/serve_fast_vllm.sh:9,575–583` · `flashcua_rua/eval_runner.py:319–340,607–610` | The default launcher records `host=0.0.0.0`. Profile matching accepts this for loopback, but hardware validation subsequently rejects it as an invalid node hostname. **Reproduced.** Separate bind address from verified node identity. |
| P1-2 | `flashcua_rua/action_dsl.py:598–642` · `flashcua_rua/stream_pipeline.py:1593–1604` | Generated motion and grasp guards use Python `assert`, which disappears under optimized execution. **Reproduced with `compile(..., optimize=1)`.** Emit explicit conditional exceptions that survive optimization. |
| P1-3 | `flashcua_rua/motion_transport.py:758–774,793–814` · `flashcua_rua/vision_cache.py:203–220,255–285` · `flashcua_rua/adapters/hexashell_hook.py:1035–1049` | An ROI hint replaces the detected change region even when the two are disjoint. The cache then commits the entire frame, permanently hiding unsent changes. **Reproduced for both `naive_diff` and `homography_delta`.** Union the hint with detected changes or transmit a keyframe, and advance only faithfully delivered history. |
| P1-4 | `flashcua_rua/summarize.py:185–223,316–329` | RoboDojo layouts `None` and `0` match the same manifest entry but remain distinct deduplication keys. **Reproduced:** two episodes counted against one manifest entry with 100% coverage. Normalize layout before matching and deduplication, then reject duplicate canonical keys. |

## P2 — Maintainability and validation

| ID | Exact location | Defect and concise fix |
|---|---|---|
| P2-1 | `flashcua_rua/config.py:193–208` · `flashcua_rua/serving_profile.py:115–124,201–203` | Configuration accepts unknown serving profile names, and GPU memory utilization normalization lacks range validation. Resolve profiles through the shared registry and validate finite numeric bounds before launch. |
| P2-2 | `flashcua_rua/context_compressor.py:439–445` · `flashcua_rua/stream_pipeline.py:1448,1500–1501,1521` | `latest_pos_by_cam` and `_has_ril_history` are populated without being consumed. `_maybe_compile` duplicates unused compilation logic. Remove dead state and consolidate compilation. |
| P2-3 | `flashcua_rua/eval_runner.py:151–155,499–505` · `flashcua_rua/summarize.py:23–27,134–151` | Path safety and manifest interpretation are implemented separately, increasing inconsistency risk. Extract shared path validation, manifest loading, and canonical episode identity helpers. |

## Verification

| Check | Result |
|---|---|
| Existing regression suite | **170 passed in 23.09s** |
| Native training implementation scan | None found |
| Native forbidden legacy execution paths | None found |
| External script restriction probes | Failed |
| Mocked GPU provenance probes | Failed |
| Default serving-profile interoperability | Failed |
| Optimized DSL guard preservation | Failed |
| ROI delivery-history consistency | Failed |
| Manifest duplicate accounting | Failed |

The five speculative tokens in `flashcua_rua/serving_profile.py:47–51` represent n-gram prompt lookup, not K=5 Best-of-K. The DFlash compatibility probe performs metadata inspection only. Neither constitutes a training violation.

**Release recommendation:** Block launch until all P0 and P1 findings are resolved and covered by regression tests. Actual GPU execution and end-to-end shared-memory behavior remain unverified.

No repository source files were modified.
