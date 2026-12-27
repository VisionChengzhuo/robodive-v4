# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_212836`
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

The patch permits robot actions after malformed finish calls and leaves a gap in hardware enforcement. Serving provenance and telemetry issues can also invalidate benchmark comparisons and result reuse.

Full review comments:

- [P1] Prevent trailing actions after a malformed streamed finish call — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:2086-2087
  When a streamed `finish` call has incomplete JSON arguments, `_sanitize_stream_tool_calls()` drops it but retains subsequent well-formed Python calls. The pipeline has already deferred those calls to preserve ordering, so the adapter then executes them without seeing the finish barrier. I reproduced this with the existing mock gateway using a truncated `finish` followed by `robot.goto(x)`: the motion appeared in `kernel.run_history`. Abort or suppress subsequent calls when an earlier finish call cannot be reconciled.

- [P1] Validate live GPU metadata even without a verified profile — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:674-679
  The merged hardware checks only run when `explicit_profile` is populated and the expected model is present. An inventory declaring H200 with valid UUIDs but no profile can therefore pass preflight even when `/models` reports an A800 and the expected model. The runner treats this as unverified provenance but still launches episodes. Validate disallowed live hardware independently of whether profile verification succeeds.

- [P2] Invalidate stale serving profiles across server lifetimes — /home/linuxuser/flashcua_rua/scripts/serve_fast_vllm.sh:373-375
  The launcher publishes a verified profile after readiness but never invalidates it when the server exits or before another startup attempt. If another server subsequently serves the same model on that host and port, `probe_serving_endpoint()` accepts the old file even when the live endpoint exposes no profile metadata. This can incorrectly verify a different serving configuration and reuse incompatible episode results. Tie the published profile to the active server lifetime and remove it on shutdown or failed restart.

- [P2] Include cache settings in serving provenance comparisons — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:601-605
  The launcher records `mamba_cache_mode` and `enable_prefix_caching`, but `_extract_serving_params()` discards both. Consequently, endpoints with the same profile name but different cache settings pass the consistency checks, and changing either setting does not change the reusable run fingerprint. These settings directly affect the acceleration being measured; carry them through extraction, endpoint aggregation, and fingerprinting.

- [P2] Do not substitute full request latency for missing TTFT — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:1187-1188
  For non-streaming gateways whose reply omits `first_s` or sets it to zero, this records the entire request duration as time to first token. The summarizer then counts it as a measured TTFT, making comparisons with actual streaming TTFT misleading, particularly for long generations. Leave the measurement unavailable unless the gateway provides a valid first-token timestamp.

- [P2] Preserve the benchmark identity when results omit bench — /home/linuxuser/flashcua_rua/flashcua_rua/summarize.py:75-75
  A LIBERO-Pro result without a top-level `bench` field is classified as `robodojo` even when its accompanying telemetry contains `config.bench = "liberopro2"`. This produces incorrect episode cohort keys and can apply RoboDojo-specific layout matching to LIBERO-Pro results. Use the recorded harness configuration as a fallback before defaulting the benchmark.
