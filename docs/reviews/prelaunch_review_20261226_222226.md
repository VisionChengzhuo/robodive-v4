# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_222226`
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

The patch has reproducible fail-fast and execution-order gaps that can allow robot motions after failed or missing prerequisites. Benchmark normalization and result reuse also have inconsistencies that can invalidate evaluation coverage or prevent recovery from incomplete episodes.

Full review comments:

- [P1] Guard nested perception macros before executing dependent motions — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:257-259
  Nested macros are expanded directly into their enclosing call without registering a pending perception guard. For example, `@g(@f('cam', 'cup').xyz)` compiles to `robot.goto(robot.find('cam', 'cup').xyz)` with no success check. A failed detection that exposes placeholder coordinates therefore still triggers motion. Hoist nested perception results into guarded temporaries before evaluating the enclosing motion.

- [P1] Treat missing tool-call indices at EOF as execution barriers — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:1632-1635
  When a stream ends with indices 0 and 2 but no index 1, `_drain_contiguous(at_eof=True)` stops at the missing index without marking the turn aborted. The result still contains call 2, so `_run_streaming_loop` subsequently executes it through `_answer`. This allows a later motion to run despite a potentially missing prerequisite. Reject unresolved index gaps at EOF before returning deferred calls.

- [P1] Stop deferred tool execution after a failed prerequisite — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:1442-1450
  After a non-Python tool causes streaming execution to defer subsequent calls, errors from `_answer` only set `state.turn_had_error`; the next deferred call still executes because the loop checks only `stream_res.aborted_early`. For example, a deferred Python call raising a RIL guard error can be followed by an executed motion. Make a deferred execution error block remaining unconsumed calls while still recording their skipped responses.

- [P1] Stop serial tool execution after a RIL guard failure — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:1292-1297
  The non-streaming loop continues dispatching calls after detecting a tool error. In A3 or A4, a reply containing a Python call that raises a RIL guard failure followed by another Python motion will still execute that motion. Treat the first execution failure as a barrier for the rest of the reply, rather than using it solely for retry escalation.

- [P2] Reject manifest benchmarks that conflict with the selected benchmark — /home/linuxuser/flashcua_rua/flashcua_rua/summarize.py:86-91
  An explicit manifest benchmark overrides the requested benchmark during canonicalization, but workers always execute `cfg.bench`. For example, a RoboDojo manifest passed to `--bench liberopro2` is accepted and scheduled as LIBERO-Pro, while its manifest keys are normalized as RoboDojo. This can run the wrong workload and produce inconsistent coverage. Validate both top-level and per-entry benchmark declarations against the selected benchmark before dispatch.

- [P2] Preserve the benchmark when summarizing metadata-light results — /home/linuxuser/flashcua_rua/flashcua_rua/summarize.py:169-177
  The record extractor defaults to `robodojo` when the result and telemetry omit the benchmark, but the worker's per-episode `run_meta.json` also omits it. Consequently, a LIBERO-Pro result without benchmark or layout is accepted by the worker as layout `None` and then summarized as RoboDojo layout 0, excluding it from the manifest coverage. Persist `cfg.bench` in episode metadata or pass the run-level benchmark into extraction before normalizing layouts.

- [P2] Validate result completeness before marking episodes reusable — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:1789-1795
  The worker stamps a matching result with the run fingerprint without checking the required `success` and `seconds` fields. If an episode exits successfully but leaves a partial result containing its identity, `summarize_run` raises during strict extraction, and subsequent runs skip that same invalid result through `find_existing_result`. Apply the summary's result validation before stamping or resuming an episode so incomplete records can be rerun.
