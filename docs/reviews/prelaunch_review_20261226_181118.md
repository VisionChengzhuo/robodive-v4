# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_181118`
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

The serving launcher fails on a fresh cache root, and the streaming pipeline can execute reasoning examples and reverse tool-call order. The visual cache and evaluation bookkeeping also contain correctness defects that can invalidate observations and benchmark comparisons.

Full review comments:

- [P1] Create the XDG runtime directory before setting permissions — /home/linuxuser/flashcua_rua/scripts/serve_fast_vllm.sh:116-118
  On a fresh cache root, `mkdir -p` creates the cache and RPC directories but not `${XDG_RUNTIME_DIR}`. The following `chmod` therefore fails under `set -e`, terminating every non-dry-run launch before vLLM starts or the fallback ladder is attempted. Include the runtime directory in the creation step.

- [P1] Exclude reasoning blocks before extracting executable tool calls — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:418-421
  The raw-text parser searches for XML and JSON tool calls before removing `<think>` sections. A reasoning block containing `<think><tool_call>{"name":"python","arguments":{"code":"example()"}}</tool_call></think>` dispatches `example()` even though the model has not issued an action. Track reasoning boundaries across chunks and exclude their contents from all executable extraction paths.

- [P1] Preserve tool-call order when flushing streamed statements — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:839-843
  Statements ending in a newline execute immediately, while a preceding call's statement without a trailing newline remains buffered until the entire stream ends. For two Python calls containing `first()` and `second()\n`, respectively, the executor receives `second()` before `first()`. This can reverse robot actions or use variables before their initialization. Finish the preceding call before dispatching a subsequent call's statements.

- [P1] Dispatch streamed code only for the Python tool — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:835-843
  Every structured tool call receives an executable argument parser regardless of its function name. A non-Python tool carrying a `code`, `command`, `source`, or `script` field consequently runs that field in the Python kernel and is marked consumed, bypassing its normal `_answer` handler. Gate incremental execution on the resolved Python function name and leave other tools to their registered handlers.

- [P1] Keep speculative frame encoding separate from delivered history — /home/linuxuser/flashcua_rua/flashcua_rua/vision_cache.py:120-123
  `_store_locked` advances `_prev_frames` whenever `preencode()` runs, even if that observation is never attached to the conversation. The dispatch hook pre-encodes every returned camera frame, so after multiple motions between observations, the next transmitted delta can be relative to an intermediate frame the model never saw. This can omit changes entirely through a `skip` decision. Commit the reference frame only when the corresponding observation is actually delivered.

- [P1] Include motion context in cached transport packet identity — /home/linuxuser/flashcua_rua/flashcua_rua/vision_cache.py:204-213
  The cache key contains only the camera and current frame hash, but `MotionTransport.encode_observation` also depends on the previous frame, TCP motion, camera kind, and ROI hint. If a camera revisits an earlier image after the scene changes, the cache can return an old `skip` or ROI packet computed against a different reference, hiding the current change from the agent. Cache context-independent encodings separately or include the relevant reference and motion inputs in the packet key.

- [P1] Fail closed when GPU hardware cannot be verified — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:60-70
  With hardware checking enabled, a missing `nvidia-smi`, a failed query, or an empty response silently bypasses the GPU allowlist. A real evaluation can therefore proceed on unverified hardware, including the A800 devices explicitly excluded by the project's compute policy. Keep the dry-run exemption, but reject real launches when the requested devices cannot be identified.

- [P2] Use consistent call IDs for raw multi-statement execution — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:1150-1154
  The pipeline creates a distinct `raw_ril_N` consumed ID for every raw statement, but the adapter executes all of them into one `default_call_id` buffer and remaps that buffer only to the first ID. With two raw macros, the streaming loop synthesizes a second empty Python call, and `_finalize_streamed_call` attributes the aggregate output to it again. Use a single synthetic call ID for the accumulated buffer or allocate a matching buffer per emitted ID.

- [P2] Require matching fingerprints when resuming episode results — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:207-216
  When `run_fingerprint` is supplied but the episode's `run_meta.json` is absent, `find_existing_result` still returns the result. Pointing a new run at an existing HexaShell output directory without metadata therefore silently skips episodes produced by an unknown configuration and includes them in the new ablation's metrics. Treat missing fingerprint metadata as an unverified result rather than a match.

- [P2] Restrict run summaries to the selected episode subset — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:733-734
  `--episodes-limit` truncates the worker queue, but the final summarizer reloads the complete manifest. If the output directory already contains results for later manifest entries, a limited run reports those episodes as well, so its success rate and timing metrics do not describe the selected evaluation. Pass the selected episode keys or apply the same limit when summarizing.

- [P2] Resolve ablation serving profiles to supported ladder names — /home/linuxuser/flashcua_rua/flashcua_rua/config.py:87-87
  The presets use `baseline_bf16`, `clean_bf16`, and `fast_fp8_ngram`, none of which is accepted by `get_serving_profile` or `ladder_from`. Passing the resolved configuration's serving profile to the supplied launcher fails, while the evaluation runner itself never applies or verifies that profile. Use canonical ladder names or an explicit mapping so the advertised serving ablation can be selected reproducibly.

- [P2] Resolve cache and log paths before rejecting shared-memory writes — /home/linuxuser/flashcua_rua/scripts/serve_fast_vllm.sh:83-90
  The launcher checks only the literal cache-root prefix and never checks `LOG_FILE`. A symlink resolving into `/dev/shm`, a path such as `/var/tmp/../../dev/shm/cache`, or an explicit `--log-file /dev/shm/server.log` bypasses the stated zero-shared-memory-write invariant. Resolve both paths before creating directories or opening logs and reject destinations inside `/dev/shm`.
