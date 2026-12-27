# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_205153`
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

The RIL compiler has reproducible cases that omit fail-fast guards or generate invalid Python. The benchmark runner can also reuse results across different serving hardware, and the A2 prompt requests actions that its execution configuration cannot process.

Full review comments:

- [P1] Preserve fail-fast guards for annotated and chained RIL assignments — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1383-1387
  The binding detector only recognizes a single unannotated variable assignment. Both `r: object = @gr(0)` and `r = s = @gr(0)` followed by `@g(y)` compile successfully but omit the `.ok` and `.holding` assertions that a simple `r = @gr(0)` receives. A failed grasp can therefore proceed to the next motion. Recognize these assignment forms when tracking pending guards, or reject them explicitly rather than silently dropping the guard.

- [P1] Preserve logical statement boundaries when expanding multiline RIL — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1396-1400
  Bare-macro detection operates on physical lines without checking whether the line is inside an enclosing Python expression. For example, `r = (\n    @gr(0)\n)` produces an assignment to `_ril_tmp_0` inside the parentheses, which is invalid Python. Similarly, a pending guard can be emitted directly inside a multiline list expression. Track enclosing delimiters across lines and inject assignments and guards only at valid statement boundaries.

- [P2] Expand nested macros before hoisting dynamic gripper openings — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1441-1445
  The dynamic opening is hoisted using its original, unexpanded source. Consequently, `@gr(@m(target).width)` generates `_ril_open_0 = @m(target).width`, which fails Python parsing even though nested macros are supported by `_expand_macro`. Expand the opening expression recursively before storing it in `pending_open_expr`, while retaining its single-evaluation behavior.

- [P2] Strip single-arm selectors for dynamic keyword openings — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:469-476
  The `opening=` branch returns before applying `_strip_arm_arg`. In single-arm mode, `@gr(arm='left', opening=width)` therefore generates `robot.gripper(arm='left', opening=_ril_open_0)`, whereas the same macro with a literal opening correctly removes `arm`. This sends an unsupported argument to the single-arm API whenever the opening is dynamic. Normalize the arm arguments before rebuilding the keyword call.

- [P2] Accept positional arms with keyword motion targets — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:279-287
  The dual-arm validator requires two positional arguments whenever `arm=` is absent, rejecting valid mixed calls such as `@g('left', xyz=target)` and `@gr('left', opening=0)`. Both already supply an arm and the required target, but compilation raises `ValueError`. Validate the arm and target parameters independently, including their keyword forms, for both macros.

- [P2] Include serving hardware in resumable benchmark fingerprints — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:438-446
  The serving inventory and launcher record `gpu_type`, but `probe_serving_endpoints` does not aggregate it and `compute_run_fingerprint` does not include it. Two verified runs with identical model and serving parameters on H200 versus RTX PRO 5000 therefore receive the same fingerprint, allowing `find_existing_result` to reuse latency measurements from different hardware. Include normalized serving hardware provenance in the fingerprint and handle heterogeneous endpoint pools explicitly so wall-clock comparisons remain meaningful.

- [P2] Do not advertise RIL in the DSL-disabled A2 prompt — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1844-1847
  A2 enables `compact_prompt` while leaving `enable_ril_dsl=False`, but the compact prompt unconditionally tells the model to emit RIL actions. In this configuration the adapter neither compiles Python-tool RIL nor converts raw RIL into tool calls, so following the prompt can produce syntax errors or no-tool-call nudges. Make the role instruction conditional on `enable_ril_dsl`, just like the macro legend.
