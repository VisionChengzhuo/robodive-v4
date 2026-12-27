"""Unit tests for Qwen3.8-27B bf16_mtp serving, extended FlashCUA «...» protocol, and AST SFT builder."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from flashcua_rua.action_dsl import build_compact_system_prompt, compile_ril_or_python
from flashcua_rua.config import HarnessConfig, validate_serving_profile_name
from flashcua_rua.serving_profile import build_vllm_command, get_serving_profile, ladder_from
from scripts.build_flashcua_sft_data import convert_record, decompile_python_to_flashcua


def test_bf16_mtp_profile_and_ladder() -> None:
    assert validate_serving_profile_name("bf16_mtp") == "bf16_mtp"
    prof = get_serving_profile("bf16_mtp")
    assert prof.quantization is None
    assert prof.kv_cache_dtype is None
    assert prof.speculative_config is not None
    assert prof.speculative_config["method"] == "qwen3_5_mtp"
    assert prof.speculative_config["num_speculative_tokens"] == 3
    ladder = [p.name for p in ladder_from("bf16_mtp")]
    assert ladder == ["bf16_mtp", "bf16_plain", "bf16_eager"]
    cmd = build_vllm_command("/tmp/fake_qwen38", "bf16_mtp", max_model_len=131072)
    assert "--speculative-config" in cmd
    spec_idx = cmd.index("--speculative-config")
    assert "qwen3_5_mtp" in cmd[spec_idx + 1]
    assert "131072" in cmd


def test_state_header_and_extended_primitives_compile_cleanly() -> None:
    # Single-arm with <state> containing semicolons + real HexaShell kwargs
    raw_single = (
        "<state>t=2; phase=grasp; hold=0; ok=1; budget=fast</state>\n"
        '«find!"wrist",at=(263,340) > world!"wrist",263,340,z=0.12 > '
        'goto!0.402,-0.080,0.123,pitch=90,yaw=0,path="line" > grip!0 > '
        'goto!by=(0,0,0.15) > look!"all",tile=True,grid=True > wait!10 > home!»'
    )
    py_single = compile_ril_or_python(raw_single, dual_arm=False)
    ast.parse(py_single)
    assert "phase=" not in py_single
    assert 'robot.find("wrist", at=(263,340))' in py_single
    assert "robot.to_world(" in py_single and "z=0.12" in py_single
    assert 'robot.goto((0.402, -0.080, 0.123), pitch=90, yaw=0, path="line")' in py_single
    assert "robot.goto(by=(0,0,0.15))" in py_single
    assert "robot.wait(10)" in py_single
    assert "robot.home()" in py_single

    # Dual-arm parallel + wait
    raw_dual = (
        "<state>t=4; phase=move; L=cup; R=plate; ok=1</state>\n"
        '«goto!left,-0.049,-0.204,0.925,pitch=90,yaw=0,roll=0,grip="close" | '
        'goto!right,0.043,-0.208,0.925,pitch=90,yaw=0,roll=0,grip="close"»'
    )
    py_dual = compile_ril_or_python(raw_dual, dual_arm=True)
    ast.parse(py_dual)
    assert "robot.both(" in py_dual


def test_raw_compact_system_prompt_has_examples() -> None:
    cfg = HarnessConfig(
        bench="liberopro2",
        dual_arm=False,
        compact_prompt=True,
        enable_ril_dsl=True,
        raw_flashcua_no_tools=True,
        serving_profile="bf16_plain",
    )
    prompt = build_compact_system_prompt("Workspace bounds: z >= 0.02.", cfg)
    assert "STRICT OUTPUT FORMAT" in prompt
    assert "<state>" in prompt
    assert "«goto!" in prompt


def test_ast_decompiler_roundtrips_real_libero_and_robodojo_turns() -> None:
    libero_py = """
r=robot.goto((0.402,-0.080,0.123),pitch=90,yaw=0)
print(r)
if r.ok:
    g=robot.gripper('close')
    print(g)
    if g.holding:
        print(robot.goto((0.402,-0.080,0.285)))
robot.look('all',tile=True)
print(robot.state())
"""
    res_lp = decompile_python_to_flashcua(libero_py, dual_arm=False, verify_roundtrip=True)
    assert res_lp.ok, res_lp.reason
    assert "goto!0.402,-0.08,0.123,pitch=90,yaw=0" in res_lp.flashcua
    assert "grip!0" in res_lp.flashcua
    assert "look!'all',tile=True" in res_lp.flashcua
    assert "state!" in res_lp.flashcua

    robodojo_py = """
for px in [(295,246),(318,246)]:
    print(px, robot.to_world('head', px, z=0.83))
print(robot.goto('left',(-0.049,-0.204,0.925),pitch=90,yaw=0,roll=0,grip='close',dry_run=True))
r=robot.goto('left',(-0.049,-0.204,0.818),path='line')
if r.ok:
    print(robot.goto('left',by=(0,0,0.1),path='line',contact=True))
print(robot.wait(60))
"""
    res_rd = decompile_python_to_flashcua(robodojo_py, dual_arm=True, verify_roundtrip=True)
    assert res_rd.ok, res_rd.reason
    assert res_rd.flashcua.count("world!'head'") == 2
    assert "by=(0, 0, 0.1)" in res_rd.flashcua
    assert "wait!60" in res_rd.flashcua


def test_convert_record_end_to_end() -> None:
    rec = {
        "id": "libero/libero/ep00001/t001",
        "images": ["images/a.jpg"],
        "tools": [{"type": "function", "function": {"name": "python"}}],
        "messages": [
            {"role": "system", "content": "Workspace bounds: z >= 0.02."},
            {"role": "user", "content": "Pick up the book."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "python",
                            "arguments": {"code": "print(robot.wait(10))\nrobot.look('agentview', grid=True)"},
                        },
                    }
                ],
            },
        ],
        "meta": {"benchmark": "libero", "episode_success": True},
    }
    out, reason, stats = convert_record(rec, include_state_header=True)
    assert reason == "ok" and out is not None
    assert out["tools"] == []
    assert out["messages"][-1]["role"] == "assistant"
    assert "<state>" in out["messages"][-1]["content"]
    assert "«wait!10 > look!'agentview',grid=True»" in out["messages"][-1]["content"]
    assert stats["bench"] == "libero"


def test_convert_record_causal_tool_coord_binding_and_light_grip() -> None:
    rec = {
        "id": "robocasa/test/ep00001/t002",
        "images": ["images/a.jpg"],
        "tools": [{"type": "function", "function": {"name": "python"}}],
        "messages": [
            {"role": "system", "content": "Workspace bounds: z >= 0.02."},
            {"role": "user", "content": "Pick up the bowl gently."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "python", "arguments": {"code": "b = robot.measure('bowl')\nprint(b)"}},
                    }
                ],
            },
            {
                "role": "tool",
                "content": "Thing#1 'bowl'  center (0.740, 0.395, 0.986)  top 1.032  size 0.328×0.308×0.090",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "python",
                            "arguments": {
                                "code": "r = robot.goto((b.center[0], b.center[1], b.top + 0.05))\nif r.ok:\n    robot.gripper('light')"
                            },
                        },
                    }
                ],
            },
        ],
        "meta": {"benchmark": "robocasa", "episode_success": True},
    }
    out, reason, stats = convert_record(rec, include_state_header=True)
    assert reason == "ok" and out is not None
    last_txt = out["messages"][-1]["content"]
    assert "goto!0.74,0.395,1.082" in last_txt
    assert "grip!'light'" in last_txt
    py = compile_ril_or_python(last_txt, dual_arm=False)
    ast.parse(py)
    assert stats["wire_tool_chars"] > stats["fc_chars"]


def test_stream_perception_measure_world_normalization_and_auto_print() -> None:
    from flashcua_rua.stream_pipeline import _parse_single_flashcua_perception

    ok1, spec1 = _parse_single_flashcua_perception('«measure!"agentview",(155,280)»')
    assert ok1 and spec1 is not None
    assert spec1[0] == "measure" and spec1[2] == (("agentview", (155, 280)),)

    ok2, spec2 = _parse_single_flashcua_perception('«measure!"agentview",155,280»')
    assert ok2 and spec2 is not None
    assert spec2[0] == "measure" and spec2[2] == (("agentview", (155, 280)),)

    ok3, spec3 = _parse_single_flashcua_perception('«world!"agentview",146,264»')
    assert ok3 and spec3 is not None
    assert spec3[0] == "to_world" and spec3[2] == ("agentview", (146, 264))

    # Auto-print unbound actions in raw_flashcua_no_tools mode + bare camera name quoting
    py = compile_ril_or_python(
        '«measure!agentview,(146,264) > world!agentview,146,264 > goto!0.4,-0.1,0.2 > state!»',
        dual_arm=False,
        auto_print_unbound=True,
    )
    ast.parse(py)
    assert "robot.measure(('agentview', (146,264)))" in py
    assert "robot.to_world('agentview', (146, 264))" in py
    assert "print(_fc_tmp_0)" in py
    assert "print(_fc_tmp_1)" in py
    assert "print(_fc_tmp_2)" in py
    assert "print(robot.state())" in py
