# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_184408`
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

The patch contains reproducible duplicate robot-action execution and missing fail-fast guards, as well as a streaming failure path that loses execution records. Serving-profile verification and worker configuration also permit invalid or misleading evaluation results.

Full review comments:

- [P1] Prevent duplicate execution of raw RIL and structured tool calls — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:1015-1019
  When an SSE response contains both a raw `@g(x)` content line and a structured Python tool call containing `@g(x)`, the content is dispatched before the structured calls are inspected. I reproduced two `robot.goto(x)` executions from a single delta. The adapter also omits the raw execution from conversation history whenever structured calls exist. Defer raw fallback execution until structured calls have been ruled out, or otherwise enforce a mutually exclusive execution path.

- [P1] Preserve execution records when the SSE connection fails — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:1088-1097
  If the stream iterator raises a transport exception after a complete motion statement has executed, the `finally` block closes the stream but the exception bypasses all subsequent call reconciliation. The adapter then re-raises ordinary HTTP transport exceptions because they have no gateway `kind`. This loses the execution record for an action that already moved the robot and terminates the episode instead of returning an aborted turn. Handle iterator failures through the same reconciliation path as truncated EOF.

- [P1] Detect gripper closure after normalizing arm arguments — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:271-274
  `_is_closing_gripper()` examines the original macro arguments rather than the normalized opening argument. For example, single-arm `r = @gr('left', 0)` correctly expands to `r = robot.gripper(0)`, but the closure detector examines `'left'`, so a following `@g(x)` receives no holding guard. The same problem occurs with an `arm=` keyword preceding the opening value. Resolve the opening argument using the same arm normalization as macro expansion before deciding whether a grasp guard is required.

- [P1] Retain guards for motions introduced inside optional branches — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:506-511
  The unconditional stack pop on dedent removes a motion result first assigned inside a branch. Compiling `if go:\n    r = @g(x)\n@g(z)` produces two motions without any assertion. When `go` is true and the first motion fails, the second motion still runs. Preserve the conditional guard obligation, for example by checking the result before leaving the executed branch, without referencing an undefined variable when the branch is skipped.

- [P1] Verify effective serving profiles before reusing episode results — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:357-363
  Endpoints that omit profile metadata all receive the same `unverified:<default_profile>` value, which passes the consistency check and becomes part of the resumable run fingerprint. The supplied serving launcher can fall back to a different profile but only logs the selected rung. Consequently, two runs using different effective profiles can silently reuse each other's episodes, and heterogeneous endpoints can be aggregated as one ablation. Require verified effective profiles for result reuse and have the launcher publish the selected profile.

- [P2] Forward custom SAM3 endpoints to single-episode workers — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:891-895
  Manifest workers put the requested SAM3 URL into the child environment, but the generated `--single-episode` command forwards neither `--sam3-url` nor `--sam3-port-base`. The child constructs its default localhost URL at line 733 and overwrites `HEXASHELL_SAM3_URL` during environment sanitization. Runs using a remote SAM3 service or nondefault port therefore contact the wrong endpoint. Pass the resolved `sam3_url` explicitly to the child.

- [P2] Handle malformed raw RIL in non-streaming episodes — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:861-863
  For A3/A4 responses containing raw RIL without structured calls, compilation happens outside the gateway exception handler. A malformed macro such as a dual-arm `@g(x)` raises `ValueError` and escapes the episode loop rather than becoming a tool error that can trigger retry escalation. Catch compilation failures and feed them back through the normal failed-turn path, consistent with streaming execution.

- [P2] Preserve multiline string literals during RIL expansion — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:521-524
  Macro detection and expansion start with fresh quote state on every physical line. I verified that ordinary Python containing `s = """\n@g(x)\n"""` is rewritten so the string contains `robot.goto(x)` instead. This violates the compiler's unchanged-Python contract and can corrupt embedded examples or prompts. Track multiline lexical state across lines in both detection and expansion, rather than scanning each line independently.
