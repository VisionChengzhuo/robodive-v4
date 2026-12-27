# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_202112`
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

All 142 existing tests passed locally, but the patch contains uncovered defects in endpoint distribution, streaming execution isolation, and benchmark provenance that can invalidate evaluation results. Additional configuration and parsing defects also require correction before launch.

Full review comments:

- [P1] Preserve the worker-selected endpoint in single-episode mode — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:1149-1149
  When `--endpoints-file` contains multiple servers, each worker passes its assigned `ep_api` together with the inventory file to the child. However, `load_endpoint_inventory()` prioritizes the file over `--api-base`, and this branch always selects `endpoints[0]`. Consequently, every internal episode uses the first server, leaving the other servers idle and invalidating parallel throughput measurements. Preserve the assigned URL while using the inventory for metadata validation.

- [P1] Keep streaming RIL compiler history isolated per tool call — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:1343-1350
  The adapter creates one `shared_compiler` for the entire turn and supplies it through `compile_fn`, bypassing the pipeline's `compilers_by_key` isolation. For example, if one Python call ends with `r = @g(x)` and a separate call starts with `@g(y)`, the second call inherits an assertion against `r` from the first. This changes independent tool-call semantics and can suppress an otherwise valid action. Maintain compiler state per call index, including a separate raw-text context.

- [P1] Include execution backend identity in the resume fingerprint — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:402-409
  The fingerprint excludes the RoboDojo episode script, HexaShell implementation, simulator executable, and simulator environment. Switching from the internal runner to `--episode-script`, or changing the external script's contents, can therefore produce the same fingerprint with verified serving metadata. The resume logic will silently skip matching episodes and reuse results from a different execution backend. Include stable backend and implementation identifiers in the fingerprint.

- [P1] Verify nested endpoint profiles instead of stringifying metadata — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:508-512
  For a serving profile file containing `endpoints` mapped to metadata objects, `_load_profile_file_endpoint_meta()` supports those objects, but this function returns the string representation of the entire object. `probe_serving_endpoint()` then treats that nonempty string as a verified profile even if the entry lacks an effective profile, and two otherwise identical servers with different GPU UUIDs appear to have inconsistent profiles. Extract and validate the nested profile and model fields, and obtain serving parameters from that same entry.

- [P2] Honor the configured SAM3 environment URL in workers — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:1278-1278
  The parent resolves and validates `HEXASHELL_SAM3_URL` when `--sam3-url` is absent, but workers discard that value and construct a localhost URL instead. An environment-configured remote SAM3 service will therefore pass validation yet never receive episode requests. Use the same URL precedence in worker construction as in the parent, retaining the per-GPU default only when neither explicit source is set.

- [P2] Preserve literal think and tool-call tags in Python strings — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:471-473
  Whenever a Python cell contains a RIL macro, preprocessing removes XML-like blocks without checking whether they occur inside string literals. For example, compiling `r = @g(x)` followed by `print("<think>hey</think>")` produces `print("")`. An unterminated literal tag can also remove subsequent statements. Restrict assistant-text cleanup to actual wrapper content outside Python strings and comments.

- [P2] Handle optional seed and layout values when sorting episode keys — /home/linuxuser/flashcua_rua/flashcua_rua/summarize.py:181-183
  The episode records allow `None` for both seed and layout, but `sorted()` compares these values directly against integers. A directory containing the same task and seed with one omitted layout and another explicit layout raises `TypeError` instead of producing a summary. This also affects mixed legacy result formats. Supply a sort key that handles missing values explicitly, as the missing-episode sorting already does.
