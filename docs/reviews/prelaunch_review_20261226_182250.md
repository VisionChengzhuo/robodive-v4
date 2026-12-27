# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_182250`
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

All 71 existing tests pass, but the streaming and DSL paths can execute unintended or incorrectly guarded robot actions. Serving-limit incompatibilities and evaluation bookkeeping defects also compromise the reliability of the proposed benchmark comparisons.

Full review comments:

- [P1] Preserve conditional execution when extracting raw RIL actions — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:551-556
  `_extract_raw_ril_lines` strips indentation and discards every non-macro line. I reproduced `if False:\n    @g(x)\n` emitting `@g(x)` as an unconditional action. This can execute robot motions that the generated program explicitly guarded against. Preserve the surrounding control flow or reject indented macros in the raw-text fallback.

- [P1] Keep incomplete compound statements intact during streaming — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:608-621
  The top-level boundary check runs before checking whether the accumulated statement still has an open bracket or an unparseable RIL body. For example, `if False:\n    pass\n    go(\nxyz)\n` is split into `if False:\n    pass` and an orphaned indented call. Likewise, a macro following a valid statement inside an `if` block is detached from the block. Only emit a compound boundary when the complete preceding suite is valid, accounting for RIL expansion and lexical continuation.

- [P1] Do not consume motion guards inside optional branches — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:410-412
  The compiler deletes a pending guard as soon as it emits the assertion, even if that assertion is inside a conditional branch. For `r=@g(x)`, followed by `if False:` containing `@g(y)`, then an unconditional `@g(z)`, the only assertion checking `r` is inside the unreachable branch. The final motion therefore executes even when the first motion failed. Retain outer-scope guards until they have been checked on every path reaching the dependent motion.

- [P1] Prevent executing truncated tool arguments at end of stream — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:966-969
  An ordinary iterator exhaustion forces every parser to flush, regardless of whether its JSON code string was closed. If generation stops at the token limit or the connection ends after `{"code":"robot.goto(x)` but before a continuation such as ` if allowed else None`, the buffered prefix is dispatched as an unconditional motion. Treat incomplete structured arguments as an aborted call rather than executing their remaining buffer.

- [P1] Preserve ordering between Python and non-Python tool calls — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:942-946
  Only Python calls enter `parsers_by_idx`, so an earlier non-Python call does not block a later Python call. For example, a `finish` call at index 0 followed by a Python motion at index 1 executes the motion immediately, before `_run_streaming_loop` processes `finish` through `_answer`. Include non-Python calls in the ordering barrier or defer subsequent Python execution until those earlier calls have been handled.

- [P1] Align the serving image limit with the ablation history budget — /home/linuxuser/flashcua_rua/scripts/serve_fast_vllm.sh:18-18
  The launcher defaults to 16 images per prompt, while A0 through A5 retain up to 90 images and only trim back to 60. Consequently, a normally configured baseline or A5 episode can exceed vLLM's multimodal input limit well before the harness starts trimming, causing otherwise valid requests to be refused. Derive the server limit from the selected harness budget or validate compatibility before evaluation.

- [P1] Remove unrestricted CLI agent execution from prelaunch review — /home/linuxuser/flashcua_rua/scripts/run_prelaunch_review.sh:123-123
  The review script launches Codex with `--dangerously-bypass-approvals-and-sandbox`, giving a reviewer processing repository-controlled content unrestricted access to the host. It also launches a separate `agy` session in the fallback path. This conflicts with the supplied T3 Code instruction requiring official subagent delegation and prohibiting CLI-based subtask launches. Remove these execution paths and fail explicitly when the approved delegation mechanism is unavailable.

- [P2] Snapshot delivered frames instead of retaining mutable arrays — /home/linuxuser/flashcua_rua/flashcua_rua/vision_cache.py:199-203
  `commit_delivered` stores the prepared array by reference. For an already aligned, contiguous RGB uint8 frame, `canonicalize_frame` returns an array sharing the caller's storage. If a simulator reuses that buffer for its next observation, the previous frame changes too, and motion transport can classify a changed observation as unchanged. Store an independent snapshot in every history-commit path.

- [P2] Clear stale RIL guard metadata on ordinary reassignment — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:416-420
  Pending variables are only updated for assignments containing macro spans. For `r=@g(x)`, `r=1`, `@g(y)`, the generated assertion checks the integer `1` rather than the previous motion result, silently bypassing the failure check. Other ordinary reassignments can produce spurious assertion failures. Invalidate or preserve the original result separately whenever a pending variable is rebound.

- [P2] Normalize omitted layouts consistently across evaluation and summary — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:609-613
  For a RoboDojo manifest without `layout`, the external episode command passes layout `0`, and the worker accepts results with any layout because `layout_int` is `None`. However, `_load_manifest_keys` records `(task, seed, None)`, so `summarize_run` excludes the resulting `(task, seed, 0)` record. Evaluation can therefore report a successful worker run with zero summarized episodes. Use the same effective layout for launching, resuming, and summarizing.

- [P2] Fail evaluation when episode fingerprint persistence fails — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:726-733
  The worker suppresses every exception while writing `run_meta.json` and still counts the episode as successful. Since `summarize_run` requires that metadata when a fingerprint is supplied, an unwritable episode directory or failed metadata write silently removes the episode from the reported metrics and prevents reliable resume. Treat metadata persistence failure as a worker error and verify the final summary accounts for the expected episodes.

- [P2] Downscale every occurrence of duplicate intermediate frames — /home/linuxuser/flashcua_rua/flashcua_rua/context_compressor.py:254-256
  Recording both the original and resized image digests as already downscaled means that after the first occurrence of a repeated frame is resized, every other occurrence of its original bytes is skipped. Repeated static-camera observations therefore remain at full resolution and consume unnecessary visual tokens. Track resized outputs separately or cache the resized representation and reuse it for matching source images.
