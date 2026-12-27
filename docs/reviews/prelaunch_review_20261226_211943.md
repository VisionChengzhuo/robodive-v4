# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_211943`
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

The existing test suite passes, but a targeted R2 configuration change reproduces loss of recorded frames. The patch also permits post-finish robot actions and has hardware-provenance and evaluation-integrity gaps that should be corrected before benchmark use.

Full review comments:

- [P1] Preserve recorder frames consumed by R2 pre-encoding — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:696-700
  When `session.frames()` drains step-scoped frames, the post-dispatch pre-encoding hook consumes them before `exec_stmt()` can capture them for the recorder. Non-mapping frames are discarded immediately. I reproduced this by running `test_multi_statement_streamed_cell_captures_intermediate_frames_in_order` with `r2_mode="homography_delta"`: the expected two frames became an empty recording. Preserve drained frames for reconciliation or use a non-consuming camera accessor.

- [P1] Stop non-streaming tool execution after finish — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:1168-1173
  If an A1–A4 reply contains `finish` followed by a Python tool call, this loop passes both calls to `ep._answer()` before checking `ep.finish`. The second call can therefore move the robot after the episode has been declared finished. Mirror the streaming loop's finish check and return a not-run tool response for subsequent calls instead of executing them.

- [P1] Reject disallowed hardware reported by the serving endpoint — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:662-669
  Hardware validation runs against the inventory and profile file before probing, but this merge subsequently allows `/models` to replace their `gpu_type` and `gpu_uuids` without revalidation. An endpoint whose inventory says H200 but whose live response reports A800 is consequently marked verified when the model and profile match, and the runner proceeds despite the explicit hardware restriction. Reject conflicting or disallowed live hardware metadata before marking provenance verified.

- [P2] Include simulator environment contents in run fingerprints — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:430-433
  The fingerprint hashes the episode script's contents but records only the path of `sim_env_file`. Editing that file in place leaves the fingerprint unchanged, so a verified rerun can skip previously completed episodes and combine them with episodes executed under different simulator settings. Include a content digest of the environment file in the execution-backend fingerprint.

- [P2] Distinguish unavailable baseline TTFT from zero latency — /home/linuxuser/flashcua_rua/flashcua_rua/summarize.py:56-60
  A0 delegates to `orig_loop()` and its gateway wrapper does not collect TTFT, but the adapter still writes telemetry with an empty `ttft_s` and `mean_ttft_s=0`. The summarizer treats this as a measured zero and includes it in the reported mean, making baseline latency comparisons misleading. Collect baseline TTFT without changing execution behavior, or represent missing measurements separately and exclude them from the average.
