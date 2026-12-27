# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_192727`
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

All 116 existing tests pass, but additional compiler and streaming checks reproduce skipped grasp and motion guards, invalid generated Python, and incorrect tool dispatch. These defects undermine the harness's fail-fast execution and episode-completion guarantees.

Full review comments:

- [P1] Preserve the previous gripper opening until its guard runs — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1141-1148
  For `if cond:\n    r = @gr(a)\n    r = @gr(b)`, both assignments reuse `_ril_open_0`, and the compiler writes `b` into it before checking the result of the first grasp. With `a = 0`, `b = 1`, and a first result having `ok=True` but `holding=False`, the second gripper operation executes despite the failed grasp. Emit the pending guard before overwriting its opening temporary, or use distinct temporaries for sequential assignments.

- [P1] Preserve outer guard state across optional dynamic grasps — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:742-747
  Compiling `r = @g(x)\nif cond:\n    r = @gr(a)\n@g(y)` promotes the conditional gripper guard over the unconditional motion guard. When `cond` is false and the first motion succeeds, the generated assertion references `_ril_open_0`, which was never assigned on that path. This raises `NameError` in a fresh kernel or uses an unrelated opening from a previous turn in a persistent kernel. Merge the guard according to which assignment actually executed.

- [P1] Match actual loop exits instead of identifier prefixes — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1317-1318
  The `startswith` check classifies ordinary statements such as `returned = True` or `breakpoint()` as unconditional exits. For `for x in xs:\n    @g(x)\n    returned = True`, the compiler emits no back-edge assertion, so a failed motion can be silently overwritten by the next iteration. Detect actual `return`, `break`, and `raise` statements using token boundaries or AST nodes.

- [P1] Forward raw terminal tool calls to the episode handler — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:654-660
  When the model emits a raw XML or JSON `finish` call in assistant content rather than structured `delta.tool_calls`, the parser halts execution but discards the terminal call. `run_streaming_turn` consequently returns no `finish` entry, and `_run_streaming_loop` nudges the model or ends with `no_tool_call` instead of invoking `ep._answer` to finish the episode. Preserve the parsed non-Python call and its arguments for ordered reconciliation while continuing to block subsequent execution.

- [P2] Keep injected assertions out of elif boundaries — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1202-1204
  For `@g(x)\nif cond:\n    pass\nelif @gr(a).ok:\n    pass`, the pending motion assertion is emitted immediately before `elif`, separating it from its `if` and producing invalid Python. This still occurs even though dynamic opening hoisting is disabled for inline expressions. Place the guard at a syntactically valid point that preserves conditional evaluation of the `elif` expression.

- [P2] Do not concatenate independent tool argument fields as code — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:500-504
  Every recognized code-like key appends to the same character buffer without a boundary or precedence rule. For example, a Python tool call with `{"code":"x=1","source":"2"}` dispatches `x=12`, which is not the code supplied in either field. Select one executable argument consistently with the raw JSON fallback, or reject ambiguous calls before executing additional fields.

- [P2] Complete bare Python argument fallback at stream EOF — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:1383-1389
  The bare Python fallback switches the parser to `RAW`, but `is_complete` only accepts `DONE`, and `RAW` never transitions to that state. A tool argument containing `x = 1\nprint(x)` therefore executes the assignment, drops the final print, and reports `truncated_tool_call`. Handle EOF separately for the explicitly supported bare-code fallback so complete trailing statements are flushed without weakening truncated JSON handling.
