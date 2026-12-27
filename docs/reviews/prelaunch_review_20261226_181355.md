# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_181355`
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

All 65 existing tests pass, but the launcher fails on a fresh cache root, and independently reproduced streaming defects can execute unintended or reordered actions. The visual cache and evaluation bookkeeping also contain correctness issues that can invalidate observations and benchmark results.

Full review comments:

- [P1] Create the XDG runtime directory before setting permissions — /home/linuxuser/flashcua_rua/scripts/serve_fast_vllm.sh:116-118
  On a fresh cache root, `mkdir -p` creates the cache and RPC directories but not `${XDG_RUNTIME_DIR}`. The subsequent `chmod` fails under `set -e`, terminating every non-dry-run launch before vLLM starts or the fallback ladder is attempted. Include the runtime directory in the creation step.

- [P1] Exclude reasoning blocks from executable tool-call parsing — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:418-421
  The raw-text parser searches for XML and JSON tool calls before removing `<think>` sections. I reproduced execution of `example()` from `<think><tool_call>{"name":"python","arguments":{"code":"example()"}}</tool_call></think>`. This allows reasoning examples to trigger robot actions. Track reasoning boundaries across chunks and exclude their contents from every executable extraction path.

- [P1] Preserve tool-call execution order across parser flushes — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:838-843
  A statement ending in a newline executes immediately, whereas a preceding call without a trailing newline remains buffered until the entire stream ends. I reproduced two Python calls containing `first()` and `second()\n` executing in reverse order. This can reverse robot motions or use variables before initialization. Finish each preceding call before dispatching statements from a later call, keeping the adapter's call-ID tracking synchronized.

- [P1] Restrict incremental Python execution to the Python tool — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:835-843
  Every structured tool call receives an executable argument parser regardless of its function name. I confirmed that a non-Python tool with a `code` argument invokes the Python executor and is marked consumed, bypassing its normal `_answer` handler. Gate execution on the resolved Python function name and apply the same restriction to raw XML and JSON tool calls.

- [P1] Separate speculative frame encoding from delivered history — /home/linuxuser/flashcua_rua/flashcua_rua/vision_cache.py:120-123
  `_store_locked` advances `_prev_frames` during every `preencode()` call, even when the observation is never attached to the conversation. Because `_on_post_dispatch` pre-encodes intermediate camera frames, multiple motions between observations can make the next transmitted delta relative to a frame the model never saw. A small final change can then produce `skip` despite substantial changes since the last delivered image. Commit reference frames only when the corresponding observation is delivered.

- [P1] Include motion context in cached transport packet identity — /home/linuxuser/flashcua_rua/flashcua_rua/vision_cache.py:204-213
  The cache key contains only the camera and current frame hash, but `MotionTransport.encode_observation` also depends on the previous frame, TCP motion, camera kind, and ROI hint. Revisiting an earlier image after the scene changes can return an old `skip` or ROI packet computed against a different reference, hiding changes from the agent. Cache context-independent encodings separately or include the relevant transport inputs in the packet identity.

- [P1] Avoid assigning current fingerprints to stale episode results — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:706-714
  The pre-launch lookup correctly rejects results with missing or incompatible fingerprints, but the post-launch lookup omits `run_fingerprint` and selects the first matching result directory. If an old result exists and the new subprocess fails, this code still writes the current fingerprint onto the old result. A subsequent run then skips that episode as verified. Associate metadata only with a result created or updated by the successful subprocess.

- [P2] Filter evaluation summaries by the current run fingerprint — /home/linuxuser/flashcua_rua/flashcua_rua/summarize.py:123-133
  `summarize_run` recursively collects every matching manifest result without checking episode metadata, then overwrites duplicates according to directory sort order. When a directory contains an older incompatible result alongside a newly generated result, the summary can report the old episode's success and timing even though the worker correctly reran it. Pass the expected fingerprint from `eval_runner` and filter records before deduplication.

- [P2] Resolve ablation serving profiles to supported ladder names — /home/linuxuser/flashcua_rua/flashcua_rua/config.py:87-87
  The presets use `baseline_bf16`, `clean_bf16`, and `fast_fp8_ngram`, none of which is accepted by `get_serving_profile` or `ladder_from`. Passing a resolved configuration's serving profile to the launcher therefore fails, while the evaluation runner never applies or verifies that profile. Use canonical ladder names or an explicit mapping so the serving ablation can be selected reproducibly.

- [P2] Resolve cache and log paths before rejecting shared memory — /home/linuxuser/flashcua_rua/scripts/serve_fast_vllm.sh:83-90
  The launcher checks only the literal cache-root prefix and never validates `LOG_FILE`. A symlink resolving into `/dev/shm`, a path containing parent-directory traversal, or an explicit `--log-file /dev/shm/server.log` bypasses the stated zero-shared-memory-write invariant. Resolve both destinations before creating directories or opening logs and reject paths inside `/dev/shm`.

- [P2] Exit the serving launcher after receiving termination signals — /home/linuxuser/flashcua_rua/scripts/serve_fast_vllm.sh:190-197
  The `INT` and `TERM` traps call `cleanup` but do not exit. If a termination signal arrives during startup, cleanup kills the active server, the readiness loop finishes, and the fallback loop launches another server. Use a signal handler that terminates the launcher after cleanup so an explicit shutdown cannot restart GPU workloads.

- [P2] Return streamed compilation failures to the agent — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:757-765
  When cumulative DSL compilation or `ep.kernel.run` raises, `StreamPipeline` records an abort reason, but `_execute_streamed_statement` has already created a call buffer without recording the exception. `_finalize_streamed_call` consequently uses that buffer instead of its error fallback and can return `(no output)` to the agent. Record the exception in the call buffer so the next turn receives actionable failure feedback rather than an apparently successful empty result.
