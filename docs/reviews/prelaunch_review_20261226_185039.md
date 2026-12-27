# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_185039`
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

All 100 local tests pass, but reproducible guard bypasses can cause unintended robot motions. Truncated streaming history and insufficiently verified serving provenance also compromise episode recovery and evaluation reliability.

Full review comments:

- [P1] Preserve explicit safety checks in raw streamed RIL — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:586-591
  The raw-text fallback extracts only macro lines and silently discards preceding Python assertions and assignments. For example, `assert safe\n@g(x)` dispatches `robot.goto(x)` even when `safe` is false, and `x = new_target\n@g(x)` can move to a stale kernel variable. Preserve executable dependencies and guards when compiling raw RIL, or reject mixed input rather than executing a subset of it.

- [P1] Retain branch-specific grasp guards after variable reassignment — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:558-562
  When a branch reuses an outer motion-result variable for a grasp, dedenting discards the new guard whenever the outer stack is nonempty. Compiling `r = @g(x)\nif close:\n    r = @gr(0)\n@g(z)` produces only an `.ok` check before the final motion. If the gripper closes successfully but holds nothing, the next motion still executes. Preserve the guard corresponding to the assignment that actually ran.

- [P1] Inject fail-fast guards between same-line RIL statements — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:595-598
  Guard injection operates once per physical line, so valid Python containing `r = @g(x); @g(y)` expands to two consecutive robot motions without checking the first result. A failed first motion therefore cannot prevent the second one. Process individual statements rather than whole lines, or reject multiple motion statements on one line.

- [P1] Rebuild truncated tool arguments before recording history — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:1002-1004
  After an early abort, `stream_res.tool_calls` still contains the original partial JSON arguments. The adapter passes those calls into `ep.conv.assistant()` unchanged, even when complete statements were already executed and reconciled. On the next turn, a gateway or chat template that parses tool arguments can reject the malformed history, preventing recovery. Reconstruct valid arguments from the reconciled statements and represent unexecuted partial calls without invalid JSON.

- [P2] Require a verified model before marking provenance reusable — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:329-337
  An unreachable endpoint is marked `provenance_verified=True` whenever a profile hint or profile file exists. A successful `/models` response with an empty model list also passes verification. Since `main()` uses this flag to enable result reuse, an unavailable or unverified deployment can reuse previous episodes without establishing that it serves the requested model. Require both a matching model response and effective profile before allowing reuse.

- [P2] Bind serving-profile metadata to its originating endpoint — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:307-311
  The launcher writes `host`, `port`, and `model` alongside `effective_profile`, but the probe ignores those fields and applies a single profile file to every endpoint lacking an explicit mapping. With two servers on different fallback rungs, supplying the first server's file makes both appear to use the same verified profile when `/models` omits profile metadata. Validate the file's endpoint identity or require per-endpoint metadata for multi-server runs.

- [P2] Verify that readiness belongs to the newly launched server — /home/linuxuser/flashcua_rua/scripts/serve_fast_vllm.sh:336-339
  The readiness check accepts any HTTP 200 responses on the requested localhost port. If another vLLM instance already occupies that port, it can satisfy both probes while the new process is still starting, causing the launcher to publish the new profile as verified even though that process subsequently fails to bind. Check for an occupied port before launch and verify the responding server's identity before writing its profile.
