# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_221506`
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

The patch contains reproducible gaps in motion guard enforcement, streaming execution ordering, hardware provenance, and evaluation bookkeeping. The serving launcher also lacks continuous resource-limit enforcement, making the current implementation unsuitable for unattended experiments.

Full review comments:

- [P1] Verify local H200 provenance independently of remote endpoints — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:414-419
  A local H200 on a non-Yinhe host passes validation whenever any configured serving endpoint supplies Yinhe provenance. The endpoint can be remote, so its cluster does not establish where the local simulator GPU is running. Require independent local provenance before allowing local H200 execution, otherwise the README's Yinhe-only hardware restriction is not enforced.

- [P1] Preserve perception guards through intermediate assignments — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1596-1598
  The compiler only guards a named find/measure result when the motion statement directly references that name. For example, `t = @f('cam', 'cup')`, followed by `p = t.xyz` and `@g(p)`, compiles without any success guard. If a failed detection exposes placeholder coordinates, the robot proceeds to those coordinates. Track derived values or guard the first dependent access before allowing the motion.

- [P1] Keep fail-fast checks when Python assertions are optimized out — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1567-1575
  A user-provided success assertion permanently consumes the pending guard. For example, compiling `r = @gr('close')`, `assert r.ok and r.holding`, then `@g(p)` leaves only the assertion before the motion. Under `python -O` or `PYTHONOPTIMIZE`, that assertion disappears and a failed grasp no longer blocks the motion. Preserve an explicit runtime check or rewrite recognized assertions into non-removable checks.

- [P1] Stop deferred execution at truncated Python tool calls — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:2132-2135
  Once a non-Python tool reaches the streaming frontier, `_drain_contiguous` defers subsequent calls to `_answer`. If that sequence contains a truncated Python call followed by a valid Python motion, the sanitizer silently drops the truncated call and retains the later motion. For a non-terminal first tool, the later motion can therefore execute without its prerequisite. Treat an unconsumed invalid Python call as an execution barrier as well.

- [P1] Monitor serving resource limits throughout the server lifetime — /home/linuxuser/flashcua_rua/scripts/serve_fast_vllm.sh:659-666
  After readiness the launcher blocks in `wait` and checks shared-memory changes only after the server exits. A long-running vLLM process can therefore exceed RAM or shared-memory limits without a warning or termination, and runtime shared-memory writes can persist throughout evaluation. Add a continuous resource monitor covering startup and steady-state serving, with the required 85% warning and 95% termination thresholds.

- [P2] Reject malformed and duplicate manifest entries before dispatch — /home/linuxuser/flashcua_rua/flashcua_rua/summarize.py:73-80
  `load_manifest_entries` silently skips non-object entries and does not reject duplicate canonical episode identities. Consequently, malformed episodes disappear from both scheduling and coverage calculations, while duplicate episodes can be dispatched concurrently and later cause `summarize_run` to raise. Validate required fields and uniqueness using the selected benchmark's canonical episode key before creating workers.

- [P2] Use the requested benchmark when resuming layout-less results — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:987-990
  For a RoboDojo result that omits both `bench` and `layout`, the worker's post-episode matching uses `cfg.bench` and accepts it as layout 0. On resume, `find_existing_result` instead normalizes the missing layout with `bench=None`, so it fails to match the same requested layout 0. This reruns an already completed episode and can produce duplicate records under the same fingerprint. Pass the configured benchmark into the resume lookup and use the same normalization as post-episode matching.

- [P2] Preserve local cluster evidence in worker environments — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:1082-1085
  `_has_yinhe_host_or_env` recognizes `FLASHCUA_CLUSTER`, `CLUSTER_NAME`, `DLC_CLUSTER`, and `DLC_JOB_ID`, but `_configure_episode_env` removes all four from child environments. On a Yinhe H200 node whose hostname does not identify the cluster and whose serving endpoint is on 5000P, the parent can pass hardware validation while every single-episode child fails the repeated check. Preserve validated local cluster evidence across the worker boundary.
