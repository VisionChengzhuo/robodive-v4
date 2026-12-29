"""Unit tests for Stage-2 motion-level short-reflection builder & <reflect> DSL stripping."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from flashcua_rua.action_dsl import compile_ril_or_python, extract_flashcua_blocks
from scripts.build_stage2_short_reflection_data import (
    MAX_REFLECT_CHARS,
    classify_failure_cause,
    inject_short_reflection_into_record,
    synthesize_motion_short_reflection,
)


def test_reflect_tag_stripped_cleanly_by_compiler() -> None:
    src = (
        "<state>t=18; phase=recover; hold=0,0; ok=0; budget=deep</state>\n"
        "<reflect>prior target unreachable/collided; adjust waypoint (dz=+6mm) to clear obstacle/align</reflect>\n"
        "«goto!right,0.244,-0.228,0.780,pitch=90,yaw=0 > grip!right,0»"
    )
    blks = extract_flashcua_blocks(src)
    assert len(blks) == 1
    compiled = compile_ril_or_python(src, dual_arm=True)
    ast.parse(compiled)
    assert "robot.goto('right', (0.244, -0.228, 0.780)" in compiled


def test_inject_short_reflection_only_on_causal_error_turn() -> None:
    rec = {
        "id": "rd/recover_case",
        "images": [],
        "tools": [],
        "meta": {"benchmark": "robodojo", "dual_arm": True},
        "messages": [
            {"role": "system", "content": "Role: Real-time Robot-Use Agent."},
            {"role": "user", "content": "Stack the blocks."},
            {
                "role": "assistant",
                "content": "<state>t=0; phase=move; hold=0,0; ok=1; budget=fast</state>\n«goto!right,0.244,-0.228,0.774,pitch=90,yaw=0»",
            },
            {
                "role": "user",
                "content": "Traceback (cell lines): ValueError: unreachable target / collision at z=0.774",
            },
            {
                "role": "assistant",
                "content": "<state>t=1; phase=recover; hold=0,0; ok=0; budget=deep</state>\n«goto!right,0.244,-0.228,0.782,pitch=90,yaw=0 > grip!right,0»",
            },
        ],
    }
    out, reason = inject_short_reflection_into_record(rec, only_if_recovery_on_final_turn=True)
    assert out is not None and reason == "ok"
    assert "<reflect>" not in out["messages"][2]["content"]  # clean turn untouched!
    final_asst = out["messages"][4]["content"]
    assert "<reflect>" in final_asst and "</reflect>" in final_asst
    assert "dz=+8mm" in final_asst
    refl_inner = final_asst.split("<reflect>", 1)[1].split("</reflect>", 1)[0]
    assert len(refl_inner) <= MAX_REFLECT_CHARS
    ast.parse(compile_ril_or_python(final_asst, dual_arm=True))


def test_classify_guard_abort_and_perception_miss() -> None:
    assert classify_failure_cause("CodeAsGuard L1a_slip triggered: gripper opened") == "gripper_slip"
    assert classify_failure_cause("Nothing found for 'coin'") == "perception_miss"
    assert classify_failure_cause("Move right: at (0.3, -0.1, 0.9) ok") is None
    r = synthesize_motion_short_reflection(
        cause="gripper_slip",
        prev_action="«goto!left,-0.2,0.1,0.78 > grip!left,0»",
        recovery_action="«goto!left,-0.2,0.1,0.772 > grip!left,0»",
        dual_arm=True,
    )
    assert r.startswith("<reflect>grasp slipped;") and "dz=-8mm" in r
