# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_190848`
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

All 110 local tests pass, but additional parser checks reproduce dropped initializations, skipped safety assertions, and missing compound actions. The remaining guard, concurrency, provenance, and shutdown defects also undermine reliable evaluation.

Full review comments:

- [P1] Preserve initial values across conditional and augmented assignments — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:702-709
  The backward dependency analysis treats every `ast.Store` as an unconditional overwrite and misses the implicit read in `AugAssign`. For example, parsing `x = 1\nx += 1\n@g(x)` emits only `x += 1` and `@g(x)`. Likewise, `x = 1\nif False:\n    x = 2\n@g(x)` drops the initialization. In a persistent kernel this can silently move the robot using a stale coordinate. Only eliminate assignments proven to be overwritten on every execution path, and account for augmented-assignment reads.

- [P1] Preserve pending guards before raw XML or JSON tool calls — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:574-577
  When a raw tool-call block follows a Python precondition, `_extract_raw_ril_lines` buffers the precondition and this unconditional clear discards it. For example, `assert safe` followed by `<tool_call>{"name":"python","arguments":{"code":"@g(x)"}}</tool_call>` dispatches the motion without evaluating the assertion. Resolve pending guards and dependencies against the extracted tool code before dispatching it, or reject the mixed input when that cannot be done safely.

- [P1] Enforce holding checks for dynamically specified grasp openings — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:309-312
  A nonliteral opening expression is classified as a non-closing gripper operation. Consequently, `opening = 0\nr = @gr(opening)\n@g(x)` generates only an `.ok` assertion, allowing the next motion when the gripper command succeeded but `r.holding` is false. Preserve the runtime distinction between opening and closing when the expression cannot be classified statically, without evaluating the opening expression twice.

- [P1] Avoid checking stale temporary results from earlier kernel turns — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:333-334
  Conditional guards use namespace membership to decide whether a branch executed, but generated temporary names restart at `_ril_tmp_0` on every compilation. If a previous turn executed a standalone macro, then a later turn runs `if False:\n    @gr(0)\n@g(x)`, the generated guard checks the previous turn's `_ril_tmp_0` as though the grasp had just occurred. This can incorrectly block a valid motion or accept an unrelated result. Track whether the assignment executed in the current program rather than whether the name already exists in the persistent kernel.

- [P2] Retain trailing compound RIL actions when flushing raw text — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:616-621
  Raw RIL extraction only drains pending Python when a subsequent top-level macro appears. A complete reply such as `if safe:\n    @g(target)` or `for target in targets:\n    @g(target)` therefore produces no executable statements, while adding another top-level macro causes the same block to execute. At EOF, validate and emit pending compound statements containing RIL actions instead of silently clearing them.

- [P2] Require endpoint identity before trusting serving profile files — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:299-304
  `_profile_file_matches_endpoint` accepts a file containing only `effective_profile` because the host, port, and model checks are all optional. If `/models` lists the expected model, that unbound profile is then considered verified for every endpoint, enabling result reuse across different serving configurations. Require matching endpoint identity and model for standalone profile records, or an explicit endpoint mapping, before marking provenance as verified.

- [P2] Compact a stable snapshot of conversation messages — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:560-564
  The background compressor receives the live `ep.conv.messages` list while the episode loop continues appending assistant, tool, and user messages. If a tool message is appended after `_infer_message_turns` builds its list but before the pruning loop reaches it, `inferred_turns[idx]` raises `IndexError`, which propagates through `await_if_running()` on the next turn. Schedule compaction against a stable list snapshot or synchronize conversation mutations with the compressor.

- [P2] Stop active episode processes when the runner is interrupted — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:1068-1074
  Each episode is launched with `start_new_session=True`, so terminating the parent runner or pressing Ctrl-C does not deliver the same signal to its workers. The main thread has no interruption cleanup around the joins, and `_terminate_active_procs` is only invoked by the resource monitor or worker error paths. An interrupted evaluation can consequently leave simulations running after the monitor exits. Handle termination signals and ensure active process groups are stopped during runner shutdown.
