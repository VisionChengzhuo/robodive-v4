# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_191437`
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

All 112 existing local tests pass, but additional parser and compiler checks reproduce skipped motion guards, discarded initializations, and altered expression semantics. These defects can cause incorrect robot actions despite successful compilation, so the patch is not ready for evaluation.

Full review comments:

- [P1] Track successful assignments in every conditional branch — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1034-1036
  When both branches assign the same RIL result, only the first branch sets the execution flag. For example, `if ok:\n    r = @gr(1)\nelse:\n    r = @gr(0)\n@g(x)` leaves `_ril_set_0` false when the closing grasp executes, so the subsequent motion bypasses both `.ok` and `.holding` checks. Set the execution flag whenever the corresponding binding executes, including assignments in sibling branches, and apply the guard appropriate to the executed branch.

- [P1] Enforce fail-fast guards between loop iterations — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:913-919
  The compiler only inserts guards before subsequent motion statements encountered in source order. Compiling `for target in targets:\n    @g(target)` produces a loop that overwrites the temporary result on every iteration without checking it. A failed first motion therefore does not prevent later motions, and a later success can conceal the failure. Account for loop back-edges when generating guards so each dependent iteration checks the preceding result.

- [P1] Stop raw action execution at non-Python tool calls — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:630-633
  The raw JSON fallback clears pending Python preconditions and continues scanning after a non-Python call. For example, `assert safe` followed by a raw `finish` tool call and then `@g(x)` emits only `@g(x)`, executing a motion after termination without evaluating the assertion. Preserve tool ordering by stopping raw execution at an unsupported or terminal call, rather than discarding it and continuing; the XML branch has the same issue.

- [P1] Preserve implicit reads in raw tool-call dependencies — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:795-801
  The target-code analysis treats an augmented assignment as a write only, even though the preceding-statement analysis correctly recognizes its implicit read. With `x = 1` followed by a raw JSON Python tool call containing `x += 1` and then `@g(x)`, the parser emits only `x += 1` and `@g(x)`. This can use a stale coordinate from the persistent kernel. Apply the same read/write analysis to extracted tool code, including conditional writes, before eliminating preceding assignments.

- [P1] Preserve expressions surrounding dynamic gripper macros — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:987-993
  For a dynamic opening, the compiler replaces the entire assignment with a reconstructed gripper call rather than replacing just the macro expression. For example, `r = @gr(opening).ok` becomes `r = robot.gripper(_ril_open_0)`, changing `r` from a boolean to a result object. This also discards surrounding function calls or other expression logic, potentially changing subsequent control flow. Preserve the original expression while evaluating the opening exactly once.

- [P2] Keep function-local RIL guards inside their lexical scope — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:846-853
  Dedenting from a function promotes its local temporary into an outer conditional guard. For example, `def act():\n    @gr(0)\nact()\n@g(x)` generates an outer `if _ril_tmp_0 is not None` check even though that name is local to `act`. This raises `NameError` in a fresh kernel or checks an unrelated result in a persistent one. Track function scopes separately from conditional blocks and avoid promoting local bindings into the enclosing scope.

- [P2] Retain live targets of chained constant assignments — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:852-853
  The dependency slice drops an entire constant assignment if any of its targets is superseded. Parsing `x = y = 1\nx = @g(z)\n@g(y)` consequently emits only the two macros, losing the initialization of `y`. Retain the assignment in source order when any target remains live, or split it into equivalent bindings before eliminating superseded targets.

- [P2] Propagate serving command construction failures — /home/linuxuser/flashcua_rua/scripts/serve_fast_vllm.sh:303-310
  Both command-building loops read from process substitution, so Bash does not propagate a failing `build_cmd_for_profile` exit status to the parent loop. An invalid numeric override such as `--max-model-len invalid` can therefore produce an empty command while `--dry-run` still exits successfully. Capture and validate the builder's exit status and reject an empty command before reporting success or attempting a launch.
