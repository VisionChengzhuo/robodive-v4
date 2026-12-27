# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_190212`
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

All 105 local tests pass, but additional checks reproduce incorrect action ordering, missing grasp guards, execution of truncated reasoning, and acceptance of incomplete tool arguments. These defects undermine the harness's fail-fast execution guarantees.

Full review comments:

- [P1] Preserve assignment order across raw RIL statements — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:722-726
  Deferring constant assignments can overwrite newer values in the persistent kernel. For example, `y = 42\ny = @w(cam, uv)\n@g(y)` emits `y = @w(cam, uv)`, then `y = 42`, then `@g(y)`. The motion consequently receives the stale constant rather than the newly computed world coordinate. Preserve executable assignments in source order or invalidate deferred assignments when a later statement rebinds their targets.

- [P1] Reject actions inside unterminated thinking blocks — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:352-353
  The non-streaming raw-action fallback can execute reasoning when generation is truncated before `</think>`. For example, compiling `<think>Maybe try this:\n@g(x)` produces a commented first line followed by executable `robot.goto(x)`, which `_run_nonstream_loop` submits as a Python call. Discard unterminated thinking content or reject the reply before compiling raw actions.

- [P1] Guard unassigned grasp results before subsequent motions — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:813-816
  The compiler only tracks results assigned to named variables. The advertised standalone syntax `@gr(0)\n@g(x)` therefore compiles to two unconditional robot calls, with no `.ok` or `.holding` check. A failed grasp that returns a result rather than raising an exception will still permit the subsequent motion. Capture standalone motion and grasp results in temporary bindings or reject sequences that cannot be guarded.

- [P1] Preserve fail-fast guards in the default streaming compiler — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:1009-1012
  When `StreamPipeline(enable_ril_dsl=True)` is used without the adapter's custom `compile_fn`, each statement is compiled independently. A Python tool call containing `r = @gr(0)\n@g(x)` dispatches both operations without the holding assertion that compiling the whole program would inject. Retain compiler state across statements within a turn so the default pipeline enforces the same guards as the HexaShell adapter.

- [P1] Require the JSON object to close before finalizing a tool call — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:259-271
  Closing the code string is currently treated as completing the entire argument object. An SSE stream ending with `{"code":"move()"` executes `move()` and reports a successful turn despite the missing closing brace. This also advances the execution frontier to later calls prematurely. Keep incremental execution of complete newline-delimited statements, but require the enclosing JSON object to finish before flushing trailing code or declaring the call complete.

- [P2] Abort streaming execution on malformed SSE data events — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:984-988
  A JSON decoding failure is silently treated like an empty SSE line. If a malformed data event occurs between valid argument deltas, the parser concatenates the surrounding fragments and may execute different code from what the gateway generated. Distinguish ignorable SSE metadata from malformed data events and abort the turn while retaining records of statements already executed.
