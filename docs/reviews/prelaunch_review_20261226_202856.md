# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_202856`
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

The patch contains reproducible RIL compilation defects that can prevent valid robot motions, along with serving provenance and episode-resume issues that can invalidate benchmark comparisons. The forbidden-mode validation also misses valid multi-digit Best-of-K configurations.

Full review comments:

- [P1] Preserve conditional gripper-close guards across branch merges — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1425-1435
  When `r = @gr(1)` is followed by `if cond: r = @gr(0)` and then `@g(y)`, the compiler unconditionally requires `r.holding` after the branch. If `cond` is false, `r` still represents a successful opening operation, for which `holding=False` is expected, so the generated assertion incorrectly prevents the next motion. Track whether the closing assignment actually executed, including when the outer binding is a non-closing gripper operation.

- [P1] Include endpoint inventory parameters in serving verification — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:1208-1214
  When `--endpoints-file` supplies effective profiles and serving parameters, only the profile names reach `probe_serving_endpoints()`. A standard vLLM `/models` response does not supply the missing parameters, so two endpoints advertising the same profile but different `tp_size`, `quantization`, or `max_model_len` are accepted as verified and produce a fingerprint that omits those differences. Pass the per-endpoint inventory parameters through the same consistency checks and fingerprinting used for serving-profile files.

- [P2] Compile multiline RIL calls as complete logical statements — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1213-1214
  The compiler scans each physical line independently, so a call such as `r = @g(\n    [1, 2, 3]\n)` remains unexpanded and reaches the Python kernel as invalid syntax. This also affects streamed calls because the incremental parser waits for balanced parentheses but ultimately passes the multiline statement to this same compiler. Accumulate balanced macro expressions before expansion and guard generation.

- [P2] Distinguish omitted layouts when resuming episodes — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:747-749
  For LIBERO-Pro manifests containing the same task and seed with both an omitted layout and an explicit layout, `layout=None` acts as a wildcard here. A previously completed explicit-layout episode can therefore cause the omitted-layout episode to be skipped, even though `summarize_run()` treats those as distinct manifest keys. The worker's post-execution result matching has the same wildcard behavior. Use consistent normalized layout equality for both lookup paths.

- [P2] Reject all multi-digit Best-of-K values greater than one — /home/linuxuser/flashcua_rua/flashcua_rua/config.py:40-41
  The forbidden-value regex requires the first digit to be between 2 and 9, so `K=10`, `K=16`, and `K=100` pass validation. This matters for external episode scripts because `validate_episode_script()` supplies the entire script as a string, bypassing the separate numeric key/value check, and its additional regex only checks `K=5`. Match all integers greater than one consistently across string and mapping inputs.
