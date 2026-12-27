# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_205757`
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

The RIL compiler has reproducible cases that bypass fail-fast grasp checks or generate invalid Python. Streaming also loses actionable compilation feedback and records incorrect intermediate frames, while incomplete serving metadata can undermine benchmark reproducibility.

Full review comments:

- [P1] Preserve guards for RIL results rebound in conditional branches — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1848-1854
  When an existing RIL variable is assigned another motion result in one branch and a non-RIL value in the other, the non-RIL assignment can remove the pending guard for both paths. For example, `r = @g(x)\nif pick:\n    r = @gr(0)\nelse:\n    r = None\n@g(y)` compiles without checking the grasp result before the final motion. Preserve branch-specific guard state so a failed grasp cannot proceed to `robot.goto(y)`.

- [P1] Insert guards before complete multiline Python expressions — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:459-463
  The multiline join only retains a logical line when it contains a macro. Consequently, `r = @gr(0)\nresults = [\n    robot.goto(y)\n]` expands with an `assert` inside the list literal, producing invalid Python. Track logical statement boundaries for ordinary Python expressions containing dependent robot calls as well, so the guard is emitted before the enclosing assignment.

- [P2] Record streamed frames at the corresponding execution step — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:1627-1628
  When a reply contains multiple Python tool calls that move the robot, the pipeline executes all of them before `_finalize_streamed_call` runs. Calling `session.frames()` here therefore records the final robot state for every moved cell, even though each cell has a distinct `step_after`. Capture the frames at execution time and retain them in the per-call buffer so recorded trajectories reflect the actual intermediate states.

- [P2] Return raw RIL compilation failures to the model — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:1458-1466
  If the first raw RIL statement fails compilation, such as `@g()` without a target, `_dispatch_statement` records the error but never adds a raw statement or consumed call ID. The adapter consequently treats the reply as having no tool call and sends a generic nudge, or ends the episode when nudges are exhausted. Preserve a synthetic failed call with the compiler diagnostic so the model can correct its action, as it can for structured Python calls.

- [P2] Reject incomplete serving metadata across verified endpoints — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:750-754
  The aggregation ignores endpoints missing a serving parameter and promotes the remaining value to the entire pool. For example, two endpoints with matching verified model/profile names, but only one reporting `tp_size=1`, receive the same aggregate fingerprint as a pool where both explicitly report `tp_size=1`. This permits reuse of benchmark measurements despite unknown execution parameters on one endpoint. Require consistent parameter coverage or mark such provenance non-reusable.
