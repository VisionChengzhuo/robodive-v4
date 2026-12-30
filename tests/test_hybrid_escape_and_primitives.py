"""Unit tests for v4-hybrid zero-drop primitives + «py!» escape hatch."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from flashcua_rua.action_dsl import (
    build_compact_system_prompt,
    compile_ril_or_python,
    contains_flashcua_blocks,
    count_flashcua_actions,
    extract_flashcua_blocks,
)
from flashcua_rua.config import HarnessConfig
from flashcua_rua.guard_and_router import ASTLookaheadPolicy
from flashcua_rua.stream_pipeline import IncrementalToolArgsParser
from scripts.build_flashcua_sft_data import convert_record


def test_new_primitives_compile_and_validate() -> None:
    cases = [
        ("«camera!'head'»", "robot.camera('head')"),
        ("«to_pixel!'head',(0.1, 0.2, 0.8)»", "robot.to_pixel('head', (0.1, 0.2, 0.8))"),
        ("«drive!forward=0.2,about=(0.1, 0.0)»", "robot.drive(forward=0.2, about=(0.1, 0.0))"),
        ("«push_arc!'left',(0.1, 0.2, 0.8),angle=30»", "robot.push_arc('left', (0.1, 0.2, 0.8), angle=30)"),
        ("«rim_pick!'right',(0.2, -0.1, 0.78)»", "robot.rim_pick('right', (0.2, -0.1, 0.78))"),
    ]
    for src, expected_sub in cases:
        compiled = compile_ril_or_python(src, dual_arm=True)
        ast.parse(compiled)
        assert expected_sub in compiled, f"Expected {expected_sub!r} in {compiled!r}"
        assert count_flashcua_actions(src, dual_arm=True) == 1


def test_py_escape_hatch_branching_math_and_comments() -> None:
    text = (
        "<state>t=4; phase=recover; hold=0,0; ok=0; budget=deep</state>\n"
        "«py!\n"
        "# don't collide with rim\n"
        "import math\n"
        "cx, cy, cz = 0.32, -0.11, 0.78\n"
        "for dz in (0.08, 0.01):\n"
        "    if cz + dz > 0.77:\n"
        "        robot.goto('right', (cx, cy, cz + dz), pitch=90, yaw=0)\n"
        "    else:\n"
        "        robot.home('right')\n"
        "»"
    )
    assert contains_flashcua_blocks(text)
    blocks = extract_flashcua_blocks(text)
    assert len(blocks) == 1
    assert count_flashcua_actions(text, dual_arm=True) == 1
    compiled = compile_ril_or_python(text, dual_arm=True)
    ast.parse(compiled)
    assert "for dz in (0.08, 0.01):" in compiled
    assert "if cz + dz > 0.77:" in compiled
    assert "robot.goto('right', (cx, cy, cz + dz), pitch=90, yaw=0)" in compiled


def test_stream_parser_handles_py_escape_with_comment_apostrophe() -> None:
    p = IncrementalToolArgsParser(raw_text=True, enable_ril_dsl=True, split_midblock_perception=True)
    stream = (
        "<state>t=1; phase=move; hold=0,0; ok=1; budget=fast</state>\n"
        "«py!\n"
        "# don't drop it!\n"
        "if x > 0:\n"
        "    robot.goto('left', (0.1, 0.2, 0.9))\n"
        "»"
    )
    emitted = []
    for i in range(0, len(stream), 5):
        emitted.extend(p.feed(stream[i : i + 5]))
    emitted.extend(p.flush())
    assert p.raw_abort_reason is None
    assert len(emitted) == 1
    assert emitted[0].startswith("«py!") and emitted[0].endswith("»")
    ast.parse(compile_ril_or_python(emitted[0], dual_arm=True))


def test_lookahead_blocks_py_and_new_contact_or_perception_ops() -> None:
    pol = ASTLookaheadPolicy(dual_arm=True)
    for op in ("py", "camera", "to_pixel", "push_arc", "rim_pick"):
        dec = pol.evaluate_dispatch(op)
        assert not dec.allowed, f"Expected {op} to block lookahead"


def test_convert_record_hybrid_zero_drop_and_clean_prompt() -> None:
    rec = {
        "id": "rd/test_hybrid",
        "images": [],
        "tools": [{"type": "function", "function": {"name": "python"}}],
        "messages": [
            {"role": "system", "content": "You control a robot in Python using robot.goto and robot.gripper."},
            {"role": "user", "content": "Stack the blocks."},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "python",
                            "arguments": json.dumps(
                                {
                                    "code": "t = robot.camera('head')\nrobot.goto('left', (-0.2, -0.1, 0.9), pitch=90, yaw=0)"
                                }
                            ),
                        },
                    }
                ],
            },
            {"role": "tool", "content": "Camera ok\nMove left ok"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {
                            "name": "python",
                            "arguments": json.dumps(
                                {
                                    "code": (
                                        "import numpy as np\n"
                                        "pts = [(-0.2, -0.1, 0.8), (-0.1, 0.0, 0.8)]\n"
                                        "for p in pts:\n"
                                        "    if p[0] < -0.15:\n"
                                        "        robot.goto('left', p, pitch=90, yaw=0)\n"
                                        "    else:\n"
                                        "        robot.goto('right', p, pitch=90, yaw=0)"
                                    )
                                }
                            ),
                        },
                    }
                ],
            },
        ],
        "meta": {"benchmark": "robodojo"},
    }
    # Pure strict mode drops due to for/if
    pure_out, pure_reason, _ = convert_record(rec, include_state_header=True, hybrid_py_escape=False)
    assert pure_out is None and pure_reason.startswith("decompile:")

    # Hybrid mode keeps 100%: Turn 0 compiles to compact «camera!... > goto!...», Turn 1 uses «py!...»
    hyb_out, hyb_reason, _ = convert_record(rec, include_state_header=True, hybrid_py_escape=True)
    assert hyb_out is not None and hyb_reason == "ok"
    sys_txt = hyb_out["messages"][0]["content"]
    assert "Python" not in sys_txt
    assert "robot." not in sys_txt
    assert "«py!" in sys_txt
    asst_msgs = [m["content"] for m in hyb_out["messages"] if m["role"] == "assistant"]
    assert "camera!'head'" in asst_msgs[0]
    assert "«py!\n" in asst_msgs[1]
    ast.parse(compile_ril_or_python(asst_msgs[0], dual_arm=True))
    ast.parse(compile_ril_or_python(asst_msgs[1], dual_arm=True))


def test_hybrid_py_escape_promotes_defining_turn_and_filters_invalid_find() -> None:
    import json
    from scripts.build_flashcua_sft_data import convert_record, _has_invalid_find_signature

    assert _has_invalid_find_signature("robot.find('head', 'head', at=(100, 120))") is True
    assert _has_invalid_find_signature("robot.find('head', at=(100, 120))") is False
    assert _has_invalid_find_signature("robot.find('head', 'red cup')") is False

    rec = {
        "id": "rd/cross_turn_var",
        "images": [],
        "meta": {"benchmark": "robodojo", "dual_arm": True},
        "messages": [
            {"role": "system", "content": "Role: Robot agent."},
            {"role": "user", "content": "Sort the blocks."},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "bs = robot.find('head', 'block')"})}}
                ],
            },
            {"role": "tool", "content": "Found 2 masks"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c2", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "if len(bs) > 1:\n    pts = [robot.measure(b).xyz for b in bs]\n    print(sorted(pts))"})}}
                ],
            },
        ],
    }
    out, reason, _ = convert_record(rec, hybrid_py_escape=True)
    assert out is not None and reason == "ok", f"unexpected reason={reason}"
    # Turn 1 must be retroactively promoted to «py!...» so `bs` is defined for Turn 2!
    t1 = out["messages"][2]["content"]
    t2 = out["messages"][4]["content"]
    assert "«py!" in t1 and "bs = robot.find" in t1
    assert "«py!" in t2 and "len(bs)" in t2


def test_p04_whole_trajectory_slicing_and_real_isolation_audit(tmp_path: Path) -> None:
    import json
    from scripts.build_flashcua_sft_data import (
        audit_split_isolation,
        convert_record,
        slice_consistent_prefixes_from_trajectory,
    )

    rec = {
        "id": "rd/ep_l2_s3",
        "images": ["img0.png", "img1.png"],
        "meta": {"benchmark": "robodojo", "dual_arm": True, "layout": 2, "seed": 3},
        "messages": [
            {"role": "system", "content": "Role: Robot agent."},
            {"role": "user", "content": "<image> Sort the blocks."},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "bs = robot.find('head', 'block')"})}}
                ],
            },
            {"role": "tool", "content": "<image> Found 2 masks"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c2", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "if len(bs) > 1:\n    pts = [robot.measure(b).xyz for b in bs]\n    print(sorted(pts))"})}}
                ],
            },
        ],
    }
    full_out, reason, _ = convert_record(rec, hybrid_py_escape=True)
    assert full_out is not None and reason == "ok"
    slices = slice_consistent_prefixes_from_trajectory(full_out)
    assert len(slices) == 2
    # Both slices share identical Turn-1 history (zero prefix-label conflict!)
    assert slices[0]["messages"][2]["content"] == slices[1]["messages"][2]["content"]
    assert slices[0]["images"] == ["img0.png"]
    assert slices[1]["images"] == ["img0.png", "img1.png"]

    train_p = tmp_path / "train.jsonl"
    val_p = tmp_path / "val.jsonl"
    train_p.write_text("\n".join(json.dumps(s) for s in slices) + "\n", encoding="utf-8")
    # Put an overlapping image in val to verify real overlap detection (never hardcoded True!)
    val_p.write_text(json.dumps({"id": "rd/val_1", "images": ["img0.png"], "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}) + "\n", encoding="utf-8")
    audit = audit_split_isolation(train_p, val_p)
    assert audit["prefix_label_conflicts"] == 0
    assert audit["train_eval_id_leaks"] == 0
    assert audit["zero_l0_and_seed0_leakage"] is True
    assert audit["train_val_image_overlap"] == 1
    assert audit["zero_train_val_overlap"] is False


def test_pil_full_decode_purges_zero_byte_corrupt_image_in_default_pipeline(tmp_path: Path) -> None:
    import json
    from PIL import Image
    from scripts.build_flashcua_sft_data import main as build_main

    good_img = tmp_path / "good.png"
    Image.new("RGB", (32, 32), color=(10, 120, 200)).save(good_img)
    bad_img = tmp_path / "corrupt_zero.jpg"
    bad_img.write_bytes(b"")

    def _make_rec(rid: str, img_p: Path) -> dict:
        return {
            "id": rid,
            "images": [str(img_p)],
            "meta": {"benchmark": "libero", "dual_arm": False, "layout": 2, "seed": 3},
            "messages": [
                {"role": "system", "content": "Role: Robot agent."},
                {"role": "user", "content": "<image> Pick cup."},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "python",
                                "arguments": json.dumps({"code": "robot.goto((0.2, 0.1, 0.3))"}),
                            },
                        }
                    ],
                },
            ],
        }

    src = tmp_path / "raw_train.jsonl"
    src.write_text(
        json.dumps(_make_rec("lp/good_1", good_img)) + "\n"
        + json.dumps(_make_rec("lp/bad_0byte", bad_img)) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_sft"
    rc = build_main(["--train-src", str(src), "--out-dir", str(out_dir)])
    assert rc == 0

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["pil_full_decode_verified"] is True
    assert manifest["pil_bad_image_count"] == 1
    assert manifest["train"]["pil_purged_records"] == 1
    assert manifest["train"]["total_ok"] == 1

    lines = [json.loads(ln) for ln in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1 and lines[0]["id"] == "lp/good_1"
