# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_183852`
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

All 90 local tests pass, but the streaming and DSL paths still contain reproducible execution and guard failures that can cause unintended robot actions or inaccurate execution records. Serving provenance and result aggregation also permit incompatible evaluation results to be treated as equivalent.

Full review comments:

- [P1] Preserve streamed execution records when tool arguments are truncated — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:1164-1170
  If a Python call executes a newline-terminated motion before the SSE connection ends with incomplete JSON, the pipeline correctly records that execution and aborts. However, reconciliation requires `json.loads()` to succeed, discards the executed records on failure, and replaces `res.consumed_call_ids` with an empty set. The episode consequently reports that the call was not executed even though the robot moved. Use the pipeline's execution-index and reconciliation callbacks rather than reconstructing call ownership from the final argument text.

- [P1] Preserve raw RIL lexical state across SSE chunks — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:543-547
  The raw-text parser removes complete lines from `_raw_buf` and starts a fresh lexical accumulator for every extraction. For example, feeding `s = """\n`, `@g(x)\n`, and `"""\n` as separate deltas dispatches `@g(x)` even though it is inside a Python string. The same input in one chunk is handled differently. Preserve open string, bracket, and continuation state across chunks so non-executable text cannot trigger robot actions.

- [P1] Retain motion guards across conditional RIL reassignments — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:587-588
  A macro assignment inside an optional branch overwrites the outer pending guard with the deeper indentation level, which is then discarded on dedent. For example, compiling `r = @g(x)\nif retry:\n    r = @g(y)\n@g(z)` leaves the final motion unguarded. If `retry` is false and the first motion failed, the robot still proceeds to `z`. Preserve or merge the outer guard when a branch reassigns a pending result.

- [P1] Handle RIL compilation failures as aborted streaming turns — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:872-875
  `_maybe_compile()` runs outside the exception handler surrounding execution. A malformed macro, such as a dual-arm `@g` without an arm argument, raises `ValueError` before the pipeline can record an abort. The adapter re-raises exceptions without a gateway `kind`, terminating the episode instead of returning a tool error and allowing retry escalation. Catch compilation errors and preserve any statements already executed in the turn.

- [P1] Verify effective serving profiles before fingerprinting runs — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:287-292
  The probe initializes `verified_serving_profile` from the requested profile and retains it even when the endpoint is unreachable or no profile metadata exists. The supplied serving launcher can fall back to another profile but only logs the selected rung, and the runner probes only `endpoints[0]` while distributing episodes across all endpoints. Consequently, different effective serving configurations can share a fingerprint and be resumed or compared as identical ablations. Record the actual selected profile for every endpoint and reject incompatible or unverified provenance before reusing results.

- [P2] Apply the sanitized environment to direct single-episode runs — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:653-657
  The direct `--single-episode` path validates the requested GPU but never calls `_configure_episode_env()`. Unlike manifest workers, it therefore imports HexaShell with inherited CUDA visibility, legacy execution flags, and potentially shared-memory cache paths. Passing `egl_device` to `make_session()` does not configure those environment variables. Apply the same environment setup before importing the external runtime in both entry paths.

- [P2] Reject untagged results when summarizing fingerprinted runs — /home/linuxuser/flashcua_rua/flashcua_rua/summarize.py:135-142
  The mixed-fingerprint check ignores missing metadata and only rejects multiple distinct nonempty fingerprints. If a directory contains one fingerprinted run and stale untagged results, standalone summarization includes both, and an untagged duplicate can even replace a tagged episode during deduplication. When a fingerprint is discovered, restrict aggregation to matching records or require explicit opt-in to include untagged results.

- [P2] Check the episode deadline before every statement dispatch — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:938-946
  The deadline is checked only when reading a new SSE item. A single delta containing multiple complete motion statements can therefore continue executing all remaining statements after the first one exhausts the episode budget. The EOF flush has the same issue. Check the deadline within `_dispatch_statement()` before invoking the executor so queued actions respect the same time limit as newly received chunks.
