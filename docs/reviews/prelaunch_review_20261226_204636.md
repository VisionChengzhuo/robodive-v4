# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_204636`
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

The patch has reproducible execution-order and fail-fast guard defects that can change robot actions. Simulator layout handling and incomplete provenance checks can also invalidate benchmark comparisons and result reuse.

Full review comments:

- [P1] Preserve fail-fast guards for parenthesized RIL assignments — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1378-1384
  The binding detector requires the macro to occupy the entire RHS without surrounding parentheses. Consequently, `r = (@gr(0))` followed by `@g(y)` compiles to a gripper call and a motion with no intervening assertion, whereas removing the parentheses correctly checks both `r.ok` and `r.holding`. A failed grasp can therefore proceed to the next motion. Recognize redundant enclosing parentheses when identifying RIL bindings.

- [P1] Reject simulator layouts that cannot be applied — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:1029-1034
  When `make_session` accepts neither `layout` nor `layout_id`, or signature inspection fails, the runner silently constructs the default session and subsequently overwrites `session.info["layout"]` with the requested value. Distinct nondefault layouts can therefore execute the same simulation while being recorded and resumed as different episodes. Reject unsupported layouts rather than manufacturing their metadata, and prefer an explicit `layout_id` parameter over a generic `**kwargs` fallback.

- [P1] Do not finalize bare Python arguments on another call's arrival — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:1516-1520
  Interleaved tool-call deltas can still extend an earlier bare Python argument after a higher index arrives. For example, index 0 sending `x=1`, index 1 sending a complete `print(x)` call, and index 0 subsequently sending `2` executes `x=1` and `print(x)` even though the reconstructed first argument is `x=12`. The parser advances the execution frontier prematurely and never processes the remaining statement. Defer finalizing bare arguments until an actual completion boundary.

- [P2] Distinguish disabled serving features from missing metadata — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:592-593
  The server profile writer explicitly emits `null` for disabled quantization, KV-cache overrides and speculative decoding, but `_extract_serving_params` discards those values. As a result, an endpoint explicitly reporting `quantization: null` and another reporting `quantization: "fp8"` can pass the consistency check under the same profile, and the aggregate fingerprint incorrectly describes both as FP8. Preserve explicitly supplied nulls and compare them against concrete values separately from absent keys.

- [P2] Include the SAM3 backend in resumable run fingerprints — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:426-432
  The fingerprint includes simulator and serving configuration but omits the effective SAM3 backend selected through `--sam3-url`, `HEXASHELL_SAM3_URL`, or `--sam3-port-base`. Changing the segmentation service while retaining a verified language-model endpoint therefore reuses previous results through `find_existing_result`, even though perception outputs can change. Include the resolved SAM3 backend identity in the execution fingerprint so these runs cannot silently share results.
