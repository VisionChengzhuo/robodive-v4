# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_193817`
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

The patch contains execution and evaluation correctness issues involving interpreter selection, streaming failures, visual-reference eviction, and serving provenance. The startup fallback can also hang indefinitely, preventing reliable unattended operation.

Full review comments:

- [P1] Preserve virtual environment interpreter paths for simulation — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:725-729
  When `--sim-python` points to a virtual environment's `bin/python`, `_resolve_opt_path()` follows the interpreter symlink through `os.path.realpath()`. On standard Linux virtual environments this resolves to the base Python executable, so `make_session()` launches without the simulation environment's installed packages. Validate the resolved target against `/dev/shm` but preserve the original absolute interpreter path for execution.

- [P1] Handle in-band SSE errors before accepting a completed turn — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:1490-1492
  An OpenAI-compatible server can return HTTP 200 and subsequently emit an SSE event containing an `error` object instead of `choices`. This branch silently ignores that event, allowing the turn to finish as a normal reply or a no-tool-call nudge. In particular, an error after a robot statement has executed is not recorded as an early abort. Detect error envelopes explicitly, preserve already-executed call reconciliation, and propagate the gateway failure when nothing has executed.

- [P1] Retain the visual references needed by R2 delta packets — /home/linuxuser/flashcua_rua/flashcua_rua/context_compressor.py:385-390
  In A7, eviction treats every non-pinned image independently and never uses `effective_r2` to protect reference frames. Once a camera's last full keyframe is evicted, the adapter still compares subsequent observations against its cached delivered frame and can send only a cropped delta or skip the observation entirely. The model then lacks the full scene needed to interpret that camera's updates. Preserve a usable reference per camera or invalidate its transport history and force a keyframe when compaction removes the reference.

- [P1] Bound server shutdown when falling back after startup timeout — /home/linuxuser/flashcua_rua/scripts/serve_fast_vllm.sh:393-397
  If a vLLM process hangs during initialization and does not exit on SIGTERM, the unconditional `wait` blocks indefinitely despite `STARTUP_TIMEOUT`. This prevents the fallback ladder from trying the next profile and can leave GPU-consuming descendants running. Use a bounded termination grace period followed by SIGKILL for the server process group, including in the cleanup trap.

- [P2] Keep the latest observations when enforcing the R2 picture cap — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:705-707
  The R2 attachment path stops accepting pictures after the first eight views, whereas `_append_turn_pictures()` explicitly retains the last eight in the full-image path. A turn containing several `robot.look()` calls, especially with multiple foveated views per camera, therefore discards the newest observations and can show the model only pre-motion images. Apply a consistent latest-view policy and commit transport references only for packets actually retained.

- [P2] Include effective serving settings in reusable run fingerprints — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:218-224
  The fingerprint records only the effective profile name, even though the launcher permits changing tensor parallelism, model path, maximum sequences, and other serving settings independently of that name. For example, restarting the same served model and profile with TP=2 instead of TP=1 produces the same fingerprint, so the runner can skip existing episodes and mix their latency measurements with the new deployment. Include the verified performance-relevant serving configuration in the fingerprint, or disable reuse when that provenance is unavailable.

- [P2] Validate all boolean harness configuration fields — /home/linuxuser/flashcua_rua/flashcua_rua/config.py:123-128
  `HarnessConfig.from_dict()` accepts JSON values such as `"stream_exec": "false"` and `"enable_ril_dsl": "false"` because only `dual_arm` and `use_upstream_baseline` receive boolean type checks. These nonempty strings evaluate as true in the adapter, silently enabling streaming execution or DSL expansion in a run configured to disable them. Validate the remaining boolean fields before constructing an evaluation plan.
