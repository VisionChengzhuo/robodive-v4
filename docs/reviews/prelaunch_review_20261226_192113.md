# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_192113`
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

All 114 existing tests pass, but additional compiler and streaming checks reproduce skipped motion guards, execution after a terminal tool call, and invalid generated Python. These defects undermine the harness's fail-fast and single-execution guarantees.

Full review comments:

- [P1] Keep loop guards before streaming statement boundaries — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:966-973
  When streaming `for x in xs:\n    @g(x)\n@g(y)`, the compiler emits the loop guard at EOF for the first dispatch, then emits it again after the boundary marker when compiling the second dispatch. The second kernel submission consequently starts with an indented `assert`, causing `IndentationError` even when every motion succeeded. Flush loop guards before emitting statement-boundary markers so cumulative compilation preserves the previously dispatched prefix.

- [P1] Preserve pending guards across conditional continue paths — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1022-1026
  For `for x in xs:\n    @g(x)\n    if skip:\n        continue\n    @gr(0)`, `_flush_loop_guards` emits the motion assertion inside the conditional and removes its pending metadata unconditionally. When `skip` is false, the gripper therefore executes without checking whether `goto` succeeded. Retain pending guards on the fall-through path when flushing a conditional `continue`.

- [P1] Distinguish conditional exits from unconditional loop exits — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1255-1256
  The loop's `last_is_exit` flag is set from the last textual statement regardless of its nesting. For `for x in xs:\n    @g(x)\n    if done:\n        break`, the compiler suppresses the back-edge assertion even when `done` is false, allowing a failed motion to be overwritten by the next iteration. Only suppress the back-edge guard when the loop body cannot fall through.

- [P1] Check the dynamic gripper opening from the executed branch — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:744-747
  For `if ok:\n    r = @gr(a)\nelse:\n    r = @gr(b)\n@g(x)`, the merged guard uses `_ril_open_1` from the second branch even when the first branch executed. In that case `_ril_open_1` remains `None`, so a closing grasp with `a = 0` and `r.holding = False` passes the guard if `r.ok` is true. Track the effective opening or closing requirement for whichever assignment actually ran.

- [P1] Stop raw XML execution at tools with non-code parameters — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:36-39
  The XML matcher recognizes only calls whose parameter is `code`, `script`, or `command`. Consequently, a raw `<function=finish>` call with `<parameter=success>true</parameter>` followed by a Python XML call is skipped by the matcher, and the parser executes the later Python code. Recognize the enclosing tool call independently of its parameter names and halt at non-Python calls before searching for subsequent executable code.

- [P2] Preserve lazy evaluation of dynamic gripper expressions — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1054-1058
  Hoisting every dynamic opening into a standalone assignment changes Python evaluation order. For example, `if safe and @gr(next(it)).ok:` consumes an iterator item even when `safe` is false, and a dynamic macro in an `elif` header inserts an assignment between `if` and `elif`, producing invalid Python. Preserve the expression's original evaluation context rather than unconditionally evaluating it before its containing statement.

- [P2] Initialize promoted loop temporaries for empty iterables — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1188-1191
  Compiling `for x in xs:\n    @g(x)\n    break\n@g(y)` promotes the loop temporary into an `if _ril_tmp_0 is not None` guard without initializing it before the loop. If `xs` is empty, this raises `NameError` in a fresh kernel or checks an unrelated value in a persistent kernel. Initialize temporaries that escape potentially zero-iteration loops or track whether their assignments executed.
