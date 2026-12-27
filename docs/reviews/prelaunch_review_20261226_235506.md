# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_235506`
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

**Launch blocked.** The local test suite passed, but additional checks exposed three P0 defects affecting hard constraints.

## P0 — Launch blockers

| File | Defect | Concise fix |
|---|---|---|
| `flashcua_rua/shm_isolation.py:429–434` | GCC inherits the parent `TMPDIR` before Landlock is active. If it points to `/dev/shm`, compilation can write temporary files there. | Explicitly set `TMPDIR`, `TEMP`, and `TMP` to a validated persistent directory for compilation. |
| `flashcua_rua/eval_runner.py:971–995,1162–1169,1276–1280` | Serving provenance is accepted without matching the sidecar's model and port to the inference endpoint. A mismatched sidecar could certify an A800-backed endpoint. Reproduced with mocked responses under `strict=True`. | Require matching endpoint identity, model, port, GPU UUIDs and live serving-process ownership before inference. |
| `flashcua_rua/config.py:35–41,185–191,205–235` | Hardware allowlisting uses substring matching and weak provenance. `NVIDIA GH200` is accepted as H200, and `dlc-123-other` independently qualifies as Yinhe. Both reproduced. | Use anchored GPU model patterns and verified Yinhe-specific runtime identity. Reject ambiguous hardware. |

## P1 — Correctness defects

| File | Defect | Concise fix |
|---|---|---|
| `flashcua_rua/stream_pipeline.py:1918–1928,2020–2028` and `flashcua_rua/adapters/hexashell_hook.py:1626–1629` | Duplicate tool-call IDs execute multiple statements but overwrite reconciliation records. Reproduced with two calls sharing one ID. | Enforce unique, stable call IDs before dispatch and retain index-based reconciliation. |
| `flashcua_rua/eval_runner.py:1716–1759,2089–2102` | Direct `run_single_hexashell_episode()` invocation skips the live serving and SAM3 probes performed by the CLI. | Centralize mandatory live verification inside the shared execution entry point. |
| `flashcua_rua/vision_cache.py:136–173,271–278` and `flashcua_rua/motion_transport.py:568–593` | Cache identity omits mutable transport parameters. Changing `diff_threshold` returned a cached keyframe when fresh encoding returned `skip`. | Freeze transport configuration or include all encoding parameters in the cache key. |
| `flashcua_rua/summarize.py:294–307,319–341,412–428` | Missing run directories or unmatched fingerprints can silently produce zero-episode summaries without a manifest. | Reject nonexistent directories and empty result cohorts by default. |

## P2 — Maintainability and conciseness

| File | Defect | Concise fix |
|---|---|---|
| `flashcua_rua/eval_runner.py:1373–1377` | Both branches perform identical profile validation. | Collapse into one conditional. |
| `flashcua_rua/summarize.py:251–277,348–372` | Unused `_load_manifest_keys()` duplicates manifest normalization logic. | Remove it or consolidate the implementations. |
| `scripts/serve_fast_vllm.sh:374–387,812–824` | Newline-based argument serialization can split individual arguments and duplicates parsing logic. | Preserve JSON argument arrays or use NUL-delimited serialization. |
| `scripts/run_prelaunch_review.sh:154–163,195–201` | CLI agent dispatch and automatic sandbox bypass conflict with the supplied T3 Code instructions. | Remove CLI delegation and sandbox bypass. Use the official delegation mechanism. |

## Hard-constraint audit

| Constraint | Verdict |
|---|---|
| Zero model training | **PASS** — no training implementation identified. |
| Zero prohibited legacy paths | **PASS** — references are rejection rules or documentation. |
| Zero `/dev/shm` writes | **FAIL** — compiler environment inheritance. |
| RTX PRO 5000 / Yinhe H200 exclusively | **FAIL** — hardware and provenance validation gaps. |
| Code correctness and uniqueness | **FAIL** — findings above. |

No additional confirmed defects were identified in `action_dsl.py`, `context_compressor.py`, or `serving_profile.py`.

**Verification:** 214 local tests passed. Additional CPU-only regression probes confirmed the hardware classification, provenance, duplicate-call reconciliation and cache defects. No KML connection, GPU workload, model training, or source modification was performed.

**Recommendation:** Resolve all P0 and P1 findings and add regression tests before launch.
