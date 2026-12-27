# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_213427`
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

The streaming pipeline can execute unintended robot motions after malformed or quoted tool calls, undermining the fail-fast execution guarantee. Endpoint validation and serving provenance also have gaps that can invalidate benchmark results.

Full review comments:

- [P1] Reject malformed raw tool calls before executing later actions — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:716-719
  When a raw assistant response contains `<tool_call>{"name":"finish","arguments":oops}</tool_call>` followed by `@g(p)`, the JSON decoding failure is silently ignored and parsing continues. I reproduced `robot.goto(p)` being dispatched with `aborted_early=False`. Treat malformed raw tool envelopes as execution barriers rather than skipping them, so a corrupted finish or prerequisite cannot permit subsequent robot motion.

- [P1] Ignore raw tool-call tags inside Python string literals — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:655-657
  The regex searches the entire raw buffer without checking its lexical context. I reproduced a response containing `print('<tool_call>{"name":"python","arguments":{"code":"robot.goto(p)"}}</tool_call>')` executing `robot.goto(p)` instead of treating the envelope as quoted text. Restrict envelope recognition to positions outside strings and comments before dispatching extracted code.

- [P1] Validate Python tool arguments before advancing call order — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:1521-1530
  A structured Python call with arguments `{}` reaches `DONE` without producing a statement, so the execution frontier advances and runs the next Python call before the adapter processes the invalid first call. I reproduced this with an empty call at index 0 and `robot.goto(p)` at index 1. Require a recognized, nonempty code argument before advancing, or abort the remaining calls to preserve fail-fast ordering.

- [P1] Apply live endpoint validation to single-episode runs — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:1275-1279
  The `--single-episode` branch returns before `probe_serving_endpoints()` is called. A direct invocation with stale inventory metadata identifying an allowed GPU can therefore launch an episode even when the live endpoint reports a forbidden GPU or a different model. Run the same live endpoint checks for direct single-episode execution that manifest execution performs.

- [P2] Resolve the default cache root after parsing the serving port — /home/linuxuser/flashcua_rua/scripts/serve_fast_vllm.sh:21-21
  `CACHE_ROOT` expands the initial `PORT` before command-line arguments are parsed. Two launchers started with `--port 8001` and `--port 8002` therefore both default to `/var/tmp/flashcua_vllm_8000`, sharing the log and verified profile path. Either launcher can overwrite or invalidate the other server's provenance file. Derive the default cache root after parsing `--port`, while preserving explicit cache-root overrides.

- [P2] Include custom all-reduce configuration in serving provenance — /home/linuxuser/flashcua_rua/scripts/serve_fast_vllm.sh:534-538
  For tensor-parallel serving, `--disable-custom-all-reduce` changes the generated vLLM command but is absent from the published profile. Consequently, two servers using different collective implementations can pass the serving consistency checks and receive the same reusable run fingerprint despite potentially different latency. Record the effective setting and propagate it through serving-parameter extraction, aggregation, and fingerprinting.
