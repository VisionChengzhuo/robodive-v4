# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_223110`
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

The patch has reproducible execution-order and fail-fast defects that can trigger unintended robot actions or bypass prerequisite checks. Benchmark matching and resume validation also allow incorrect evaluation coverage or prevent recovery from incomplete results.

Full review comments:

- [P1] Preserve lazy evaluation inside nested RIL macro arguments — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1091-1096
  `_can_hoist_nested_macros` masks the entire outer macro before inspecting its AST, hiding conditional expressions inside its arguments. For example, `@g(default if ready else @f('cam', 'cup').xyz)` unconditionally executes and guards `robot.find` even when `ready` is true. This can abort a valid motion or execute an unintended nested action. Analyze the argument expressions before hoisting and preserve their evaluation order.

- [P1] Guard nested perception calls in short-circuit expressions — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1638-1638
  When hoisting is disabled, nested macros are expanded without any success check. For example, `ready and @g(@f('cam', 'cup').xyz)` compiles directly to `ready and robot.goto(robot.find('cam', 'cup').xyz)`. If detection fails but returns placeholder coordinates, the motion still executes. Generate a guard within the conditional execution path or reject expressions that cannot be safely guarded.

- [P1] Preserve pending RIL guards across sequential Python tool calls — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:1563-1568
  The per-index compiler discards pending guards at each tool-call boundary despite executing all calls in the same persistent kernel. A reply containing `r = @gr(0)` in call 0 and `@g([1,2,3])` in call 1 executes both without checking `r.holding`, whereas the equivalent single call correctly injects the guard. Preserve prerequisite checks across sequential calls within a turn so splitting the generated code cannot bypass fail-fast behavior.

- [P1] Reject empty raw Python tool calls before later actions — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:831-840
  A raw JSON `<tool_call>` with `name='python'` and an empty arguments object silently falls through the key loop. A subsequent Python tool call is then executed without an abort, unlike the structured SSE path's `empty_python_tool_args` barrier. The XML branch similarly ignores missing or blank code. Treat both raw formats as execution barriers when no usable code is present.

- [P2] Check tool-call index gaps after streaming execution is deferred — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:1631-1635
  The EOF gap check runs only while `streaming_halted_at_non_python` is false. A non-Python call at index 0 followed by a Python call at index 2 therefore returns a non-aborted result despite missing index 1. The adapter subsequently processes the deferred calls in sequence and can execute index 2 if the first tool succeeds without finishing the episode. Validate index continuity independently of the streaming execution frontier.

- [P2] Reject results from a different benchmark before counting coverage — /home/linuxuser/flashcua_rua/flashcua_rua/summarize.py:346-354
  Manifest matching uses only `(task, seed, layout)`, even when the extracted record explicitly declares a different benchmark from `caller_bench`. A LIBERO-Pro result with layout 0 can therefore satisfy a RoboDojo manifest entry with the same identity and inflate coverage. The worker also accepts such a result before stamping its fingerprint. Check explicit result benchmarks against the selected benchmark during both ingestion and summarization.

- [P2] Validate persisted episode payloads before skipping resumed work — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:1041-1046
  `find_existing_result` returns a matching fingerprint and identity without checking `success` or `seconds`. If a previously stamped result is subsequently truncated to valid JSON containing only its identity, the worker skips it on every resume and `summarize_run` fails during strict extraction. Apply `validate_result_payload` before accepting reusable results and ensure invalid persisted records are replaced or excluded when rerunning.
