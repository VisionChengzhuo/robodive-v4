# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_193243`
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

The compiler can skip required motion and grasp guards or reject valid release operations, and the streaming parser can silently discard commands depending on SSE chunk boundaries. These defects undermine the harness's fail-fast and single-execution guarantees.

Full review comments:

- [P1] Preserve the outer dynamic grasp opening across optional branches — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1268-1273
  For `r = @gr(a)\nif cond:\n    r = @gr(b)\n@g(y)`, the shared opening is initialized to `None` rather than the opening used by the outer grasp. When `cond` is false and `a` is zero, the final guard skips the holding check, allowing the motion to execute despite a failed grasp. Initialize the shared opening from the outer dynamic guard when one exists.

- [P1] Retain branch-local motion guards when compiling elif conditions — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1202-1211
  For `if cond:\n    @g(x)\nelif @gr(a).ok:\n    pass\n@g(z)`, the compiler hoists the guard for `@g(x)` above the entire conditional, where its temporary is still `None`, and then consumes it. If `cond` is true, a failed first motion therefore does not prevent `@g(z)` from executing. Only hoist guards whose bindings precede the conditional, retaining branch-local guards for subsequent dependent motions.

- [P1] Wait for EOF before finalizing bare Python tool arguments — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:338-340
  The bare-argument fallback treats lexical balance as completion of the entire tool call. With argument deltas `x = 1` and `2\nprint(x)`, the pipeline executes `x = 1`, advances `next_exec_idx`, and silently ignores the remaining delta instead of executing `x = 12` and `print(x)`. The same problem drops subsequent robot commands. Continue dispatching newline-terminated statements incrementally, but finalize bare arguments only at an actual call boundary or EOF.

- [P1] Track whether the last executed gripper assignment was a close — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:742-743
  The unconditional precedence of `gripper_close` makes the guard depend on possible assignments rather than the assignment that actually executed. For `r = @gr(0)\nif cond:\n    r = @gr(1)\n@g(y)`, a successful close followed by an intentional open still requires `r.holding` when `cond` is true, incorrectly aborting the next motion. Use a path-specific holding requirement for outer bindings that are conditionally overwritten.

- [P2] Preserve reasoning history when streaming is enabled — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:1029-1034
  The streaming loop always passes `None` as assistant reasoning, and `StreamPipeline` only accumulates `delta.content`. Consequently, specifying `--history-reasoning` with A5–A7 silently discards reasoning returned by the gateway, unlike the non-streaming loop. Collect the gateway's reasoning deltas and forward them to `ep.conv.assistant` when history reasoning is enabled so the configured ablation is actually evaluated.

- [P2] Avoid committing staged changes when creating the review baseline — /home/linuxuser/flashcua_rua/scripts/run_prelaunch_review.sh:72-74
  On a repository without a HEAD commit, `git commit --allow-empty` still commits everything already staged in the index. Running this script after staging the initial implementation therefore puts that implementation into the baseline, leaving it out of the subsequent uncommitted review and unexpectedly modifying repository history. Create the empty baseline using an isolated empty index or otherwise preserve the existing staged changes.
