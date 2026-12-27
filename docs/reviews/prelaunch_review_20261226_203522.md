# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_203522`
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

The RIL compiler can bypass failed-grasp checks or reject valid motions, and the built-in evaluation runner does not actually select requested simulator layouts. Serving provenance and TTFT accounting also have reproducible gaps that can invalidate benchmark comparisons.

Full review comments:

- [P1] Preserve gripper-close guards across independent conditionals — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1574-1580
  For `if a: r = @gr(0)` followed by a separate `if b: r = @gr(1)` and then `@g(y)`, the compiler initializes `_ril_hold_0 = False` immediately before the second conditional, overwriting the flag set by the first. When `a=True` and `b=False`, a failed grasp with `ok=True, holding=False` therefore permits the next motion. Scope sibling-branch reconciliation to a single conditional chain or preserve the actual last executed gripper operation across chains.

- [P1] Apply the requested layout when constructing the simulator session — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:1005-1014
  The built-in episode runner never passes `layout` to `make_session()` or another simulator configuration operation. It only changes `session.info` after session creation, so manifest entries with identical tasks and seeds but different layouts can run the same simulation while being recorded and resumed as distinct layouts. Configure the simulator with the requested layout before initialization, or reject layouts the backend cannot select.

- [P2] Retain serving parameters supplied by later endpoints — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:732-736
  The consistency check collects non-null values from every endpoint but copies a parameter into the aggregate only when the first endpoint supplies it. If the first inventory entry contains only a profile and the second also specifies `tp_size` or `quantization`, the run is considered verified while those parameters disappear from its fingerprint. Reordering the same inventory also changes the fingerprint. Reject incomplete parameter coverage or aggregate the validated values independently of endpoint order.

- [P2] Measure TTFT from the first generated token rather than SSE metadata — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:1573-1574
  OpenAI-compatible streams commonly begin with an assistant-role delta containing no generated content. This assignment records TTFT before checking whether the chunk contains any reasoning, content, or tool-call tokens, so a role-only or usage-only chunk can substantially understate generation latency in the benchmark summaries. Start the measurement on the first nonempty generated delta instead.

- [P2] Avoid checking a shadowed result after a conditional rebind — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1614-1623
  A non-RIL assignment inside a conditional only suppresses the outer guard while inside that indentation level. For example, `r = @g(x)` followed by `if cond: r = None` and `@g(y)` emits an unconditional assertion on `r` after the branch. When the branch executes, this rejects a successful first motion because it checks `None` instead of the motion result; conversely, a truthy replacement can conceal a failed motion. Preserve the original result or track whether the rebind executed when merging the branch.
