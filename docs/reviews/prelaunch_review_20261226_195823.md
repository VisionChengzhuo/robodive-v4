# Pre-Launch Review Transcript

- **Timestamp (UTC)**: `20261226_195823`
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

The patch can execute motions without required guards, lose Python dependencies, and present stale camera observations. Serving provenance and baseline transport accounting also compromise the reliability of ablation comparisons.

Full review comments:

- [P1] Preserve same-turn camera changes when encoding consecutive deltas — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:771-778
  Every attachment uses `commit_history=False`, and the reference advances only in `_flush_turn_r2_commits()`. If a camera's previously delivered frame is A and a single turn produces B followed by A, the second observation compares against A and is skipped. The model consequently sees B as the latest observation even though the scene returned to A. Maintain a provisional per-turn reference or encode only the final observation for each camera, while still committing only retained pictures.

- [P1] Invalidate camera history when intermediate deltas are evicted — /home/linuxuser/flashcua_rua/flashcua_rua/context_compressor.py:459-467
  The first eviction pass invalidates a camera only for a keyframe or its latest observation. Consider a retained keyframe followed by two delta crops covering different regions: evicting the first crop leaves the second crop and keyframe visible, but loses the first region's update. The transport still compares against the fully updated frame, so an unchanged subsequent observation can be skipped indefinitely. Invalidate the reference when an evicted delta contributes to the current frame, or track the dependency chain explicitly.

- [P1] Preserve independent assignments on superseded Python lines — /home/linuxuser/flashcua_rua/flashcua_rua/stream_pipeline.py:988-995
  The raw-RIL dependency slicer removes entire physical lines for superseded AST nodes. I reproduced this with `x=1; y=2`, followed by `x=3`, `@g(x)` and `@g(y)`: the pipeline emits the assignment to `x` and both motions but never assigns `y`. In a persistent kernel this can move to a stale target rather than raising an error. Preserve sibling statements using AST column spans or split semicolon-separated statements before slicing.

- [P1] Reject collisions with allocated RIL guard temporaries — /home/linuxuser/flashcua_rua/flashcua_rua/action_dsl.py:1098-1101
  Restricting name reservation to identifiers already encountered stabilizes generated names, but a later user assignment can now overwrite an allocated temporary and remove its pending guard. I reproduced `@g(a)` followed by `_ril_tmp_0 = 3` and `@g(b)` compiling to two motions with no intervening assertion. Track generated identifiers separately and reject conflicting user bindings before execution, so a failed first motion cannot silently permit the second.

- [P2] Include effective serving overrides in reusable run fingerprints — /home/linuxuser/flashcua_rua/flashcua_rua/eval_runner.py:228-237
  The launcher writes `max_num_seqs`, `gpu_memory_utilization`, and `limit_mm_images` to the effective profile, but `_extract_serving_params()`, `probe_serving_endpoints()`, and `compute_run_fingerprint()` all discard them. Restarting the same model/profile with different concurrency or memory limits therefore produces the same fingerprint and allows `find_existing_result()` to skip episodes measured under incompatible serving conditions. Propagate these fields through all three stages and check them for consistency across endpoints.

- [P2] Apply picture retention before recording baseline transport costs — /home/linuxuser/flashcua_rua/flashcua_rua/adapters/hexashell_hook.py:738-745
  The A0 baseline records JPEG bytes and visual tokens immediately for every attachment, whereas the other full-image and R2 paths defer accounting until the latest-eight retention decision. When a baseline turn produces more than eight pictures, discarded pictures inflate its reported transport cost and overstate the savings of later ablations. Defer baseline telemetry until the retained pictures are known without changing upstream execution behavior.
