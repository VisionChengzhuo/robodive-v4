"""Unit tests for FlashCUA-RUA v3 data cleanliness fixes and true-duplex 3-stage runtime."""

from __future__ import annotations

import ast
import re
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from flashcua_rua.action_dsl import build_compact_system_prompt, compile_ril_or_python
from flashcua_rua.config import HarnessConfig
from flashcua_rua.duplex_runtime import (
    DuplexChunkExecutor,
    DuplexTelemetry,
    TailPrefillOverlap,
    parse_duplex_decision,
)
from scripts.build_flashcua_sft_data import (
    convert_record,
    decompile_python_to_flashcua,
    update_causal_holding_state,
)


def test_v3_system_prompt_has_zero_python_or_robot_residue_and_unified_grip() -> None:
    legacy_prompt = (
        "# 1. Your job and the rules\n"
        "You control a robot arm through one tool, `python(code)`. It runs your code in a "
        "persistent Python session where `robot`, `np` (numpy) and `math` are defined.\n"
        "Coordinate frame: world +x forward, +y left, +z up.\n"
        "Call `robot.look()` for a current picture and `robot.measure(m[0])` to measure.\n"
        "Use `robot.goto((0.3, 0.0, 0.2), grip='open')` on approach.\n"
        "```python\n"
        "m = robot.find('agentview', 'cup')\n"
        "robot.goto((0.3, 0.0, 0.2), grip='open')\n"
        "```\n"
    )
    for dual in (False, True):
        cfg = HarnessConfig(
            bench=("robodojo" if dual else "liberopro2"),
            dual_arm=dual,
            compact_prompt=True,
            enable_ril_dsl=True,
            raw_flashcua_no_tools=True,
            serving_profile="bf16_plain",
        )
        out = build_compact_system_prompt(legacy_prompt, cfg)
        assert "robot." not in out
        assert not re.search(r"\bpython\b", out, re.IGNORECASE)
        assert "grip!open" not in out
        assert "grip!arm,open" not in out
        assert "grip='open'" not in out
        assert "grip='close'" not in out
        assert "cont!" in out and "abort!" in out and "sync!" in out
        assert "world +x forward" in out


def test_v3_causal_holding_tracker_single_and_dual_arm() -> None:
    # Single-arm: persists hold=1 across Move turns until opened/dropped
    hl, hr = 0, 0
    hl, hr = update_causal_holding_state(
        hl, hr, "Grip: closed on something ~2.7 cm wide (holding)  10 steps  [219 steps left]", dual_arm=False
    )
    assert (hl, hr) == (1, 0)
    hl, hr = update_causal_holding_state(
        hl, hr, "Move: at (0.482, -0.244, 0.267) pitch 90 yaw 0 roll 0  25 steps", dual_arm=False
    )
    assert (hl, hr) == (1, 0)
    hl, hr = update_causal_holding_state(hl, hr, "Grip: opened  6 steps", dual_arm=False)
    assert (hl, hr) == (0, 0)

    # Dual-arm: tracks left & right independently
    hl, hr = 0, 0
    hl, hr = update_causal_holding_state(
        hl, hr, "Grip right: closed on something ~3.5 cm wide (holding)  6 steps", dual_arm=True
    )
    assert (hl, hr) == (0, 1)
    hl, hr = update_causal_holding_state(
        hl, hr, "Grip left: closed on something ~4.0 cm wide (holding)  6 steps", dual_arm=True
    )
    assert (hl, hr) == (1, 1)
    hl, hr = update_causal_holding_state(hl, hr, "Grip right: opened  5 steps", dual_arm=True)
    assert (hl, hr) == (1, 0)


def test_v3_convert_record_normalizes_grip_and_tracks_hold1() -> None:
    rec = {
        "id": "libero/test/ep0/t002",
        "images": [],
        "meta": {"benchmark": "libero"},
        "messages": [
            {"role": "system", "content": "Persistent Python session. Use robot.goto(xyz, grip='open'). Coordinate frame: +z up."},
            {"role": "user", "content": "Pick up the mug."},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "1",
                        "type": "function",
                        "function": {
                            "name": "python",
                            "arguments": '{"code": "robot.goto((0.4, 0.1, 0.2), grip=\'open\')\\nrobot.gripper(\'close\')"}',
                        },
                    }
                ],
            },
            {"role": "tool", "content": "Grip: closed on something ~3.2 cm wide (holding)  10 steps"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "2",
                        "type": "function",
                        "function": {
                            "name": "python",
                            "arguments": '{"code": "robot.goto((0.4, 0.1, 0.35))"}',
                        },
                    }
                ],
            },
        ],
    }
    out, reason, stats = convert_record(rec)
    assert reason == "ok" and out is not None
    assert stats["hold_nonzero_turns"] == 1
    sys_txt = out["messages"][0]["content"]
    assert "robot." not in sys_txt
    assert "grip!open" not in sys_txt
    asst0 = out["messages"][2]["content"]
    asst1 = out["messages"][4]["content"]
    assert "grip=1" in asst0 and "grip!0" in asst0
    assert "grip='open'" not in asst0
    assert "hold=0;" in asst0
    assert "hold=1;" in asst1


def test_duplex_primitives_compile_and_preempt_queue_with_overlap() -> None:
    # Zero-vocab-expansion primitives compile cleanly to valid Python
    for dsl in (
        "«cont!»",
        "«abort! > goto!0.3,0.1,0.2,grip=1»",
        "«sync! > measure!\"cup\"»",
    ):
        py = compile_ril_or_python(dsl, dual_arm=False)
        ast.parse(py)

    # Real timing overlap test: chunk executes while S2 sends `cont!` and then `abort!`
    executed: list[str] = []
    tel = DuplexTelemetry()

    def _exec_step(step):
        time.sleep(0.05)
        executed.append(step.action_name)
        return {"ok": True}

    t_start = time.monotonic()
    exe = DuplexChunkExecutor(_exec_step, telemetry=tel)
    prefill = TailPrefillOverlap(
        capture_fn=lambda: {"frame": 1},
        prefill_fn=lambda obs: time.sleep(0.03),
        telemetry=tel,
    )
    exe.start()
    try:
        d1 = parse_duplex_decision(
            "<state>t=1; phase=grasp; hold=0; ok=1; budget=fast</state>\n"
            "«goto!0.4,0.0,0.2,grip=1 > goto!0.4,0.0,0.1 > grip!0 > goto!0.4,0.0,0.3»",
            dual_arm=False,
            chunk_id=1,
        )
        exe.apply_decision(d1)
        prefill.trigger_async()
        # Mid-motion `cont!` does not flush queue
        d_cont = parse_duplex_decision("«cont!»", dual_arm=False, chunk_id=2)
        assert exe.apply_decision(d_cont) == 0
        # Preempt remaining steps in chunk 1 with `abort! > home!`
        time.sleep(0.02)
        d_abort = parse_duplex_decision("«abort! > home!»", dual_arm=False, chunk_id=3)
        flushed = exe.apply_decision(d_abort)
        assert flushed >= 2
        exe.wait_idle(timeout_s=5.0)
        obs = prefill.await_obs(timeout_s=5.0)
        assert obs == {"frame": 1}
    finally:
        exe.stop()
    tel.total_wall_s = time.monotonic() - t_start
    assert tel.cont_ticks == 1
    assert tel.abort_preemptions == 1
    assert tel.steps_flushed_by_abort >= 2
    assert tel.tail_prefill_completed == 1
    assert executed[-1] == "home"


def test_config_duplex_tail_prefill_and_compiled_ast_allowlist() -> None:
    from flashcua_rua.adapters.hexashell_hook import _is_compiled_ril_only_ast
    from flashcua_rua.config import HarnessConfig

    cfg_default = HarnessConfig.from_ablation_id("A5", bench="liberopro2")
    assert cfg_default.duplex_tail_prefill is False
    cfg_duplex = HarnessConfig.from_ablation_id("A5", bench="liberopro2", duplex_tail_prefill=True)
    assert cfg_duplex.duplex_tail_prefill is True

    # Regression for live simulation replay catch: auto_print_unbound `print(_fc_tmp_1)` must pass AST check.
    compiled = compile_ril_or_python(
        "«measure!'agentview',309,293»",
        dual_arm=False,
        auto_print_unbound=True,
    )
    assert "print(_fc_tmp_0)" in compiled
    assert _is_compiled_ril_only_ast(compiled) is True

    # Soft guards in raw_flashcua_no_tools prevent false aborts on contact goto/missing label & use dual-arm cameras
    soft_single = compile_ril_or_python(
        "«measure!'book' > measure!'caddy' > goto!0.5,0.1,0.06 > grip!0 > look!'agentview'»",
        dual_arm=False,
        auto_print_unbound=True,
        soft_guards=True,
    )
    assert "raise RuntimeError" not in soft_single
    assert "Nothing found for 'caddy'" in soft_single

    soft_dual = compile_ril_or_python(
        "«measure!'pink bottle'»",
        dual_arm=True,
        auto_print_unbound=True,
        soft_guards=True,
    )
    assert "robot.find('head', 'pink bottle')" in soft_dual
    assert "robot.find('left_wrist', 'pink bottle')" in soft_dual
    assert "agentview" not in soft_dual


