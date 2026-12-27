# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_185606`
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

All 103 local tests pass, but additional parser and compiler checks reproduce duplicate robot operations, discarded dependencies, and missing safety guards. The memory guard also fails to guarantee termination of surviving worker descendants.

Full review comments:

- [P1] Prevent cumulative RIL compilation from replaying motions — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:1099-1102
  The incremental compiler assumes previously compiled lines remain an identical prefix after adding another statement. For `x=1; robot.goto(y)\n@g(z)`, the first statement is executed unchanged, but adding the macro causes `compile_ril_or_python()` to split the earlier semicolon-separated line. Slicing by the old line count then executes `robot.goto(y)` a second time before moving to `z`. Track compilation boundaries by source statement rather than cumulative output line count to preserve single execution.

- [P1] Emit each raw Python statement only once — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:638-644
  The backward slicer extracts entire physical lines for each selected AST node. When multiple statements share a line, such as `robot.goto(x); robot.gripper(0)\n@g(y)`, both nodes select the same source line, so the raw parser emits both robot operations twice. Use AST column boundaries or deduplicate overlapping source ranges before dispatch.

- [P1] Preserve raw RIL dependencies needed by later macros — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:671-674
  The parser selects assignments needed by only the immediately following macro and then clears all pending Python. For `y = 42\n@g(x)\n@g(y)`, the parser emits only the two macros, discarding `y = 42`. The second motion consequently uses a stale value from the persistent kernel or raises `NameError`. Retain assignments potentially needed by subsequent macros or preserve executable assignments in source order.

- [P1] Reject raw RIL when preceding safety guards cannot be parsed — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:583-596
  Searching for a parseable suffix silently discards executable guards when prose follows them. For example, `assert safe\nNow move:\n@g(x)` emits only `@g(x)`, allowing the motion even when `safe` is false. Distinguish leading prose from intervening invalid input and fail closed when a preceding executable guard cannot be preserved.

- [P1] Track RIL assignments inside single-line conditional suites — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:791-795
  Guard tracking only recognizes assignments at the beginning of a physical line. Compiling `if close: r = @gr(0)\n@g(z)` therefore produces a conditional gripper operation followed by an unconditional motion without checking `r.ok` or `r.holding`. Normalize inline suites into indented statements before tracking assignments, or reject unsupported inline RIL so a failed grasp cannot silently permit the next motion.

- [P1] Kill surviving worker descendants on memory guard abort — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:637-645
  The escalation to `SIGKILL` depends on whether the process-group leader is still running. If the episode launcher exits on `SIGTERM` while a simulator child ignores it, `proc.poll()` or `proc.wait()` reports completion and the surviving child never receives `SIGKILL`. This can leave memory-consuming processes running after the 95% emergency abort. Check and terminate the process group independently of the leader's exit status after the grace period.
