"""Black-box behavioral tests for FlashCUA «...» action DSL, prompt compaction, and HarnessConfig."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any

import pytest

from flashcua_rua.action_dsl import (
    build_compact_system_prompt,
    compile_ril_or_python,
    contains_flashcua_blocks,
    count_flashcua_actions,
    extract_flashcua_blocks,
    is_flashcua_perception_action,
)
from flashcua_rua.config import (
    VALID_ABLATION_IDS,
    HarnessConfig,
    validate_no_forbidden_flags,
)


@dataclass
class _TargetStub:
    ok: bool = True
    xyz: tuple[float, float, float] = (0.1, 0.2, 0.3)


@dataclass
class _GripStub:
    ok: bool = True
    holding: bool = True


class _RobotSpy:
    def __init__(self, *, find_ok: bool = True, holding: bool = True) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.find_ok = find_ok
        self.holding = holding

    def find(self, cam: str, query: str) -> _TargetStub:
        self.calls.append(("find", (cam, query), {}))
        return _TargetStub(ok=self.find_ok)

    def measure(self, target: Any) -> _TargetStub:
        self.calls.append(("measure", (target,), {}))
        return _TargetStub(ok=True)

    def goto(self, *args: Any, **kwargs: Any) -> _TargetStub:
        self.calls.append(("goto", args, kwargs))
        return _TargetStub(ok=True)

    def gripper(self, *args: Any, **kwargs: Any) -> _GripStub:
        self.calls.append(("gripper", args, kwargs))
        return _GripStub(ok=True, holding=self.holding)

    def both(self, *args: Any, **kwargs: Any) -> _TargetStub:
        self.calls.append(("both", args, kwargs))
        return _TargetStub(ok=True)

    def look(self, *args: Any, **kwargs: Any) -> dict[str, str]:
        self.calls.append(("look", args, kwargs))
        return {"cam": "agentview"}

    def to_world(self, cam: str, uv: tuple[int, int]) -> tuple[float, float, float]:
        self.calls.append(("to_world", (cam, uv), {}))
        return (0.1, 0.2, 0.3)


# ---------------------------------------------------------------------------
# FlashCUA «...» expansion, operators (!, >, |), & argument order
# ---------------------------------------------------------------------------


def test_ril_macro_expansion_all_macros_single_arm() -> None:
    src = "\n".join(
        [
            "t = «find!'agentview', 'red mug'»",
            "d = «measure!t»",
            "pt = «world!'agentview', (320, 240)»",
            "«goto!d.xyz»",
            "gr = «grip!'close'»",
            "«look!'wrist'»",
        ]
    )
    compiled = compile_ril_or_python(src, dual_arm=False)

    assert "t = robot.find('agentview', 'red mug')" in compiled
    assert "d = robot.measure(t)" in compiled
    assert "pt = robot.to_world('agentview', (320, 240))" in compiled
    assert "robot.goto(d.xyz)" in compiled
    assert "gr = robot.gripper('close')" in compiled
    assert "robot.look('wrist')" in compiled

    spy = _RobotSpy()
    exec(compiled, {"robot": spy}, {})
    assert spy.calls[0] == ("find", ("agentview", "red mug"), {})
    assert spy.calls[1][0] == "measure"
    assert spy.calls[2] == ("to_world", ("agentview", (320, 240)), {})
    assert spy.calls[3] == ("goto", ((0.1, 0.2, 0.3),), {})
    assert spy.calls[4] == ("gripper", ("close",), {})
    assert spy.calls[5] == ("look", ("wrist",), {})


def test_ril_find_argument_order_cam_first_query_second() -> None:
    compiled = compile_ril_or_python("mug = «find!'front_rgb', 'blue ceramic mug'»", dual_arm=False)
    assert "robot.find('front_rgb', 'blue ceramic mug')" in compiled

    spy = _RobotSpy()
    exec(compiled, {"robot": spy}, {})
    assert spy.calls == [("find", ("front_rgb", "blue ceramic mug"), {})]


@pytest.mark.parametrize(
    ("dual_arm", "macro_line", "expected_substr"),
    [
        (False, "«goto![0.2, 0.3, 0.4], yaw=0.5»", "robot.goto([0.2, 0.3, 0.4], yaw=0.5)"),
        (False, "«goto!0.2, 0.3, 0.4, yaw=0.5»", "robot.goto((0.2, 0.3, 0.4), yaw=0.5)"),
        (False, "«goto!'left', [0.2, 0.3, 0.4]»", "robot.goto([0.2, 0.3, 0.4])"),
        (False, "«grip!0.04»", "robot.gripper(0.04)"),
        (False, "«grip!'right', 0.0»", "robot.gripper(0.0)"),
        (True, "«goto!'left', [0.2, 0.3, 0.4], yaw=0.1»", "robot.goto('left', [0.2, 0.3, 0.4], yaw=0.1)"),
        (True, "«goto!left, 0.2, 0.3, 0.4»", "robot.goto('left', (0.2, 0.3, 0.4))"),
        (True, "«grip!'right', 0.0»", "robot.gripper('right', 0.0)"),
        (
            True,
            "«goto!left, 0.1, 0.2, 0.3 | goto!right, 0.4, 0.5, 0.6»",
            "robot.both(left=(0.1, 0.2, 0.3), right=(0.4, 0.5, 0.6))",
        ),
    ],
)
def test_ril_single_vs_dual_arm_expansion(dual_arm: bool, macro_line: str, expected_substr: str) -> None:
    compiled = compile_ril_or_python(macro_line, dual_arm=dual_arm)
    assert expected_substr in compiled


def test_ril_dual_arm_validation_errors() -> None:
    with pytest.raises(ValueError, match="Unknown FlashCUA action"):
        compile_ril_or_python("«both![0.1, 0.2, 0.3], [0.4, 0.5, 0.6]»", dual_arm=False)

    with pytest.raises(ValueError, match="arm"):
        compile_ril_or_python("«goto![0.1, 0.2, 0.3]»", dual_arm=True)

    with pytest.raises(ValueError, match="arm"):
        compile_ril_or_python("«grip!0.0»", dual_arm=True)

    for bad_op in ("«»", "«goto!0.1,0.2,0.3 | »", "«find!'a','b' > »", "«state!1»", "«bogus!1»"):
        with pytest.raises(ValueError):
            compile_ril_or_python(bad_op, dual_arm=False)


def test_flashcua_chain_parallel_and_helpers() -> None:
    # Chain operator `>` passes find result into measure! and guards every step before goto > grip.
    chain_src = '«find!"wrist","book" > measure! > goto!0.42,-0.11,0.18 > grip!0»'
    compiled_chain = compile_ril_or_python(chain_src, dual_arm=False)
    spy_chain = _RobotSpy()
    exec(compiled_chain, {"robot": spy_chain}, {})
    assert [c[0] for c in spy_chain.calls] == ["find", "measure", "goto", "gripper"]

    # Sequential failure stops at failing step without executing later steps.
    spy_fail = _RobotSpy(find_ok=False)
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(compiled_chain, {"robot": spy_fail}, {})
    assert [c[0] for c in spy_fail.calls] == ["find"]

    # Non-`both` parallel `|` is rejected (no ThreadPoolExecutor fallback; reuse native robot.both).
    with pytest.raises(ValueError, match="robot.both"):
        compile_ril_or_python('«look!"agentview" | look!"wrist"»', dual_arm=False)

    # Native dual-arm robot.both puts per-arm kwargs in dicts and only `together` top-level.
    both_kw = compile_ril_or_python(
        '«goto!left,-0.18,0.05,0.86,pitch=90,grip=1,together=True | goto!right,0.18,0.05,0.82,yaw=15»',
        dual_arm=True,
    )
    assert "robot.both(left={'to': (-0.18, 0.05, 0.86), 'pitch': 90, 'grip': 1}, right={'to': (0.18, 0.05, 0.82), 'yaw': 15}, together=True)" in both_kw

    # find! normalizes camera/query aliases to canonical cam/text.
    f_alias = compile_ril_or_python('«find!camera="head",query="cup"»', dual_arm=True)
    assert 'robot.find(cam="head", text="cup")' in f_alias

    # RoboDojo dual-arm prompt uses 640x480 and z~0.765m (no 512x512 or unsupported push_arc/rim_pick).
    rd_prompt = build_compact_system_prompt("base", HarnessConfig(bench="robodojo", dual_arm=True, raw_flashcua_no_tools=True))
    assert "640x480" in rd_prompt and "0.765" in rd_prompt
    assert "512x512" not in rd_prompt and "push_arc" not in rd_prompt and "rim_pick" not in rd_prompt

    # Helper inspection utilities ignore strings, comments, and <think> tags.
    mixed = '<think>«goto!0,0,0»</think>\ns = "«grip!0»"\n# «state!»\n«find!"a","b" > state!»\n'
    assert contains_flashcua_blocks(mixed) is True
    assert extract_flashcua_blocks(mixed) == ['find!"a","b" > state!']
    assert count_flashcua_actions(mixed, dual_arm=False) == 2
    assert is_flashcua_perception_action("find") is True
    assert is_flashcua_perception_action("goto") is False


# ---------------------------------------------------------------------------
# Fail-fast guard injection & runtime behavior
# ---------------------------------------------------------------------------


def test_ril_guard_injection_on_find_measure_and_gripper_close() -> None:
    src = "\n".join(
        [
            "obj = «find!'agentview', 'cube'»",
            "«goto!obj.xyz»",
            "g_res = «grip!0.0»",
            "«goto![0.1, 0.1, 0.5]»",
        ]
    )
    compiled = compile_ril_or_python(src, dual_arm=False)
    assert "obj.ok" in compiled
    assert "len(obj) > 0" in compiled
    assert 'getattr(g_res, "holding", False)' in compiled

    # Failing find must abort before goto runs.
    spy_fail_find = _RobotSpy(find_ok=False)
    with pytest.raises(RuntimeError, match="FlashCUA guard failed: obj"):
        exec(compiled, {"robot": spy_fail_find}, {})
    assert [c[0] for c in spy_fail_find.calls] == ["find"]

    # Failing gripper hold must abort before lifting goto runs.
    spy_fail_hold = _RobotSpy(find_ok=True, holding=False)
    with pytest.raises(RuntimeError, match="FlashCUA guard failed: g_res not holding"):
        exec(compiled, {"robot": spy_fail_hold}, {})
    assert [c[0] for c in spy_fail_hold.calls] == ["find", "goto", "gripper"]


def test_ril_explicit_user_check_does_not_force_redundant_guard() -> None:
    src = "\n".join(
        [
            "obj = «find!'agentview', 'cube'»",
            "if obj.ok:",
            "    «goto!obj.xyz»",
        ]
    )
    compiled = compile_ril_or_python(src, dual_arm=False)
    assert "robot.goto(obj.xyz)" in compiled

    spy_ok = _RobotSpy(find_ok=True)
    exec(compiled, {"robot": spy_ok}, {})
    assert [c[0] for c in spy_ok.calls] == ["find", "goto"]

    spy_fail = _RobotSpy(find_ok=False)
    exec(compiled, {"robot": spy_fail}, {})
    assert [c[0] for c in spy_fail.calls] == ["find"]


def test_ril_is_not_none_does_not_clear_guard_and_reassignment_clears_stale_guard() -> None:
    # `if r is not None:` does not verify `r.ok`, so outer dependent motion still guards `r`.
    src_not_none = "\n".join(
        [
            "r = «goto![0.1, 0.2, 0.3]»",
            "if r is not None:",
            "    pass",
            "«goto![0.4, 0.5, 0.6]»",
        ]
    )
    compiled_not_none = compile_ril_or_python(src_not_none, dual_arm=False)
    assert 'if not ((r.ok if hasattr(r, "ok") else bool(r))): raise RuntimeError("FlashCUA guard failed: r")' in compiled_not_none

    # Reassignment `r = 1` preserves the pending guard on the first motion via `_fc_res_*`.
    src_reassign = "\n".join(
        [
            "r = «goto![0.1, 0.2, 0.3]»",
            "r = 1",
            "«goto![0.4, 0.5, 0.6]»",
        ]
    )
    compiled_reassign = compile_ril_or_python(src_reassign, dual_arm=False)
    assert "_fc_res_" in compiled_reassign
    assert "r.ok" not in compiled_reassign
    assert "robot.goto([0.4, 0.5, 0.6])" in compiled_reassign

    class _FailFirstReassign:
        def __init__(self) -> None:
            self.calls: list[Any] = []

        def goto(self, pos: Any) -> Any:
            import types as _types

            self.calls.append(pos)
            return _types.SimpleNamespace(ok=False)

    spy_reassign = _FailFirstReassign()
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(compiled_reassign, {"robot": spy_reassign}, {})
    assert spy_reassign.calls == [[0.1, 0.2, 0.3]]


def test_ril_branch_reassignment_restores_outer_scope_guard() -> None:
    src = "\n".join(
        [
            "r = «goto![0.1, 0.2, 0.3]»",
            "if retry:",
            "    r = «goto![0.2, 0.3, 0.4]»",
            "«goto![0.5, 0.6, 0.7]»",
        ]
    )
    compiled = compile_ril_or_python(src, dual_arm=False)
    assert compiled.endswith("robot.goto([0.5, 0.6, 0.7])")
    # Outer `«goto![0.5, 0.6, 0.7]»` must still be guarded on `r`.
    tail_guard_region = compiled.splitlines()[-2]
    assert 'if not ((r.ok if hasattr(r, "ok") else bool(r))): raise RuntimeError("FlashCUA guard failed: r")' in tail_guard_region


def test_ril_normalized_gripper_closure_branch_guard_and_multiline_string() -> None:
    # 1. Single-arm «grip!'left', 0» and «grip!arm='left', opening=0» must inject .holding guard.
    for gr_line, expected_call in (
        ("r = «grip!'left', 0»", "robot.gripper(0)"),
        ("r = «grip!arm='left', opening=0»", "robot.gripper(opening=0)"),
    ):
        compiled_gr = compile_ril_or_python(f"{gr_line}\n«goto![0.1, 0.2, 0.5]»", dual_arm=False)
        assert 'getattr(r, "holding", False)' in compiled_gr
        assert expected_call in compiled_gr

    # 2. Branch-only assignment `if go:\n    r = «goto!...»\n«goto!...»` retains conditional guard without NameError.
    src_branch = "if go:\n    r = «goto![0.1, 0.2, 0.3]»\n«goto![0.4, 0.5, 0.6]»\n"
    compiled_branch = compile_ril_or_python(src_branch, dual_arm=False)
    assert "_fc_set_" in compiled_branch or "locals()" in compiled_branch

    # When go=False, `«goto![0.4, 0.5, 0.6]»` must execute without NameError.
    spy_skip = _RobotSpy()
    exec(compiled_branch, {"robot": spy_skip, "go": False}, {})
    assert [c[0] for c in spy_skip.calls] == ["goto"]

    # When go=True and first goto fails, second goto must abort.
    class _FailGotoSpy(_RobotSpy):
        def goto(self, *args: Any, **kwargs: Any) -> _TargetStub:
            self.calls.append(("goto", args, kwargs))
            return _TargetStub(ok=False)

    spy_fail = _FailGotoSpy()
    with pytest.raises(RuntimeError, match="FlashCUA guard failed: r"):
        exec(compiled_branch, {"robot": spy_fail, "go": True}, {})
    assert len(spy_fail.calls) == 1

    # 3. Multiline triple-quoted string containing `«goto!...»` must remain completely untouched.
    multi = 's = """\n«goto![0.1, 0.2, 0.3]»\n"""\n'
    assert compile_ril_or_python(multi, dual_arm=False) == multi


def test_ril_branch_grasp_override_and_semicolon_guards() -> None:
    # 1. Outer motion + conditional grasp override retains .holding when close=True and .ok when False.
    src_branch_grasp = "r = «goto![0.1, 0.2, 0.3]»\nif close:\n    r = «grip!0»\n«goto![0.4, 0.5, 0.6]»\n"
    compiled_bg = compile_ril_or_python(src_branch_grasp, dual_arm=False)
    assert 'getattr(r, "holding", False)' in compiled_bg

    # close=True, holding=False -> aborts before second goto!
    spy_drop = _RobotSpy(holding=False)
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(compiled_bg, {"robot": spy_drop, "close": True}, {})
    assert [c[0] for c in spy_drop.calls] == ["goto", "gripper"]

    # close=False, outer goto ok=False -> aborts before second goto!
    class _FailFirstGoto(_RobotSpy):
        def goto(self, *args: Any, **kwargs: Any) -> _TargetStub:
            self.calls.append(("goto", args, kwargs))
            return _TargetStub(ok=False)

    spy_fail_outer = _FailFirstGoto()
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(compiled_bg, {"robot": spy_fail_outer, "close": False}, {})
    assert [c[0] for c in spy_fail_outer.calls] == ["goto"]

    # close=False, outer goto ok=True -> succeeds even though holding is not involved!
    spy_ok_outer = _RobotSpy(holding=False)
    exec(compiled_bg, {"robot": spy_ok_outer, "close": False}, {})
    assert [c[0] for c in spy_ok_outer.calls] == ["goto", "goto"]

    # 2. Same-line sequential `>` actions inject guard between motions.
    compiled_semi = compile_ril_or_python("«goto![0.1, 0.2, 0.3] > goto![0.4, 0.5, 0.6]»", dual_arm=False)
    assert "raise RuntimeError(" in compiled_semi
    spy_semi_fail = _FailFirstGoto()
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(compiled_semi, {"robot": spy_semi_fail}, {})
    assert len(spy_semi_fail.calls) == 1

    # 3. Conditional suite `if close:\n    r = «grip!0»\n«goto!z»` enforces .holding guard.
    compiled_inline = compile_ril_or_python("if close:\n    r = «grip!0»\n«goto![0.4, 0.5, 0.6]»\n", dual_arm=False)
    assert 'getattr(r, "holding", False)' in compiled_inline
    spy_inline_drop = _RobotSpy(holding=False)
    with pytest.raises(RuntimeError, match="FlashCUA guard failed: r not holding"):
        exec(compiled_inline, {"robot": spy_inline_drop, "close": True}, {})
    assert [c[0] for c in spy_inline_drop.calls] == ["gripper"]
    spy_inline_skip = _RobotSpy(holding=False)
    exec(compiled_inline, {"robot": spy_inline_skip, "close": False}, {})
    assert [c[0] for c in spy_inline_skip.calls] == ["goto"]


def test_ril_unterminated_think_stripped_and_unassigned_grasp_guarded() -> None:
    # 1. Unterminated `<think>` block truncated before `</think>` must NOT execute `«goto!...»`.
    raw_trunc_think = "<think>Maybe try this:\n«goto![0.1, 0.2, 0.3]»\n"
    compiled_think = compile_ril_or_python(raw_trunc_think, dual_arm=False)
    assert "robot.goto" not in compiled_think

    # 2. Unassigned `«grip!0»\n«goto!...»` captures temporary binding and enforces `.holding` / `.ok`.
    compiled_unassigned = compile_ril_or_python("«grip!0»\n«goto![0.1, 0.2, 0.3]»\n", dual_arm=False)
    assert '"holding"' in compiled_unassigned or ".holding" in compiled_unassigned
    assert ".ok" in compiled_unassigned

    spy_drop = _RobotSpy(holding=False)
    with pytest.raises(RuntimeError, match="not holding"):
        exec(compiled_unassigned, {"robot": spy_drop}, {})
    assert [c[0] for c in spy_drop.calls] == ["gripper"]

    spy_ok = _RobotSpy(holding=True)
    exec(compiled_unassigned, {"robot": spy_ok}, {})
    assert [c[0] for c in spy_ok.calls] == ["gripper", "goto"]


def test_ril_dynamic_gripper_opening_and_persistent_kernel_sentinel_isolation() -> None:
    # 1. Dynamic opening expression `opening = 0` enforces .holding without double-evaluating.
    eval_count = 0

    def next_opening() -> float:
        nonlocal eval_count
        eval_count += 1
        return 0.0

    src_dyn = "r = «grip!next_opening()»\n«goto![0.1, 0.2, 0.3]»\n"
    compiled_dyn = compile_ril_or_python(src_dyn, dual_arm=False)
    assert 'getattr(r, "holding", False)' in compiled_dyn

    spy_drop = _RobotSpy(holding=False)
    with pytest.raises(RuntimeError, match="not holding"):
        exec(compiled_dyn, {"robot": spy_drop, "next_opening": next_opening}, {})
    assert eval_count == 1
    assert [c[0] for c in spy_drop.calls] == ["gripper"]

    # 2. Persistent kernel Turn-2 `if False:\n    «grip!0»\n«goto!...»` must not collide with Turn-1 `_fc_tmp_0`.
    ns: dict[str, Any] = {}
    turn1_code = compile_ril_or_python("«grip!0»\n", dual_arm=False)
    spy_t1_fail = _RobotSpy(holding=False)
    exec(turn1_code, {"robot": spy_t1_fail}, ns)

    turn2_code = compile_ril_or_python("if False:\n    «grip!0»\n«goto![0.4, 0.5, 0.6]»\n", dual_arm=False)
    spy_t2 = _RobotSpy(holding=False)
    exec(turn2_code, {"robot": spy_t2}, ns)
    assert [c[0] for c in spy_t2.calls] == ["goto"]


def test_ril_sibling_branches_loop_backedge_expr_preserve_and_func_scope() -> None:
    # 1. Sibling branches `if ok: r = «grip!1» else: r = «grip!0»\n«goto!...»` enforce guard in BOTH branches.
    src_sib = "if ok:\n    r = «grip!1»\nelse:\n    r = «grip!0»\n«goto![0.4, 0.5, 0.6]»\n"
    compiled_sib = compile_ril_or_python(src_sib, dual_arm=False)
    spy_else_drop = _RobotSpy(holding=False)
    with pytest.raises(RuntimeError, match="not holding"):
        exec(compiled_sib, {"robot": spy_else_drop, "ok": False}, {})
    assert [c[0] for c in spy_else_drop.calls] == ["gripper"]

    class _FailOpenSpy(_RobotSpy):
        def gripper(self, *args: Any, **kwargs: Any) -> _GripStub:
            self.calls.append(("gripper", args, kwargs))
            return _GripStub(ok=False, holding=False)

    spy_if_fail = _FailOpenSpy()
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(compiled_sib, {"robot": spy_if_fail, "ok": True}, {})
    assert [c[0] for c in spy_if_fail.calls] == ["gripper"]

    # 2. Loop back-edge `for target in targets:\n    «goto!target»` guards between iterations.
    src_loop = "for target in targets:\n    «goto!target»\n"
    compiled_loop = compile_ril_or_python(src_loop, dual_arm=False)

    class _FailFirstIterSpy(_RobotSpy):
        def goto(self, *args: Any, **kwargs: Any) -> _TargetStub:
            self.calls.append(("goto", args, kwargs))
            return _TargetStub(ok=False)

    spy_loop = _FailFirstIterSpy()
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(compiled_loop, {"robot": spy_loop, "targets": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]}, {})
    assert len(spy_loop.calls) == 1

    # 3. `r = «grip!opening».ok` preserves `.ok` attribute access so `r` is bool, not _GripStub.
    compiled_attr = compile_ril_or_python("r = «grip!opening».ok\n", dual_arm=False)
    ns_attr: dict[str, Any] = {"robot": _RobotSpy(holding=True), "opening": 0.0}
    exec(compiled_attr, ns_attr)
    assert ns_attr["r"] is True

    # 4. Function-local `«grip!0»` inside `def act():` does NOT promote guard into outer scope.
    src_fn = "def act():\n    «grip!0»\nact()\n«goto![0.1, 0.2, 0.3]»\n"
    compiled_fn = compile_ril_or_python(src_fn, dual_arm=False)
    spy_fn = _RobotSpy(holding=True)
    exec(compiled_fn, {"robot": spy_fn}, {})
    assert [c[0] for c in spy_fn.calls] == ["gripper", "goto"]


def test_ril_streaming_boundary_loop_sibling_dynamic_and_zero_iter_loop() -> None:
    # 1. Streaming loop + boundary marker + outer `«goto!...»` compiles without IndentationError.
    src_bound = "for x in xs:\n    «goto!x»\n# __FLASHCUA_STMT_BOUNDARY__\n«goto![0.4, 0.5, 0.6]»\n"
    compiled_bound = compile_ril_or_python(src_bound, dual_arm=False)
    compile(compiled_bound, "<ril_bound>", "exec")
    spy_bound = _RobotSpy()
    exec(compiled_bound, {"robot": spy_bound, "xs": [[0.1, 0.2, 0.3]]}, {})
    assert [c[0] for c in spy_bound.calls] == ["goto", "goto"]

    # 2. Sibling dynamic `if ok:\n    r = «grip!a»\nelse:\n    r = «grip!b»\n«goto!...»` checks `.holding` in BOTH branches.
    src_sib_dyn = "if ok:\n    r = «grip!a»\nelse:\n    r = «grip!b»\n«goto![0.4, 0.5, 0.6]»\n"
    compiled_sib_dyn = compile_ril_or_python(src_sib_dyn, dual_arm=False)
    for ok_flag in (True, False):
        spy_drop = _RobotSpy(holding=False)
        with pytest.raises(RuntimeError, match="not holding"):
            exec(compiled_sib_dyn, {"robot": spy_drop, "ok": ok_flag, "a": 0.0, "b": 0.0}, {})
        assert [c[0] for c in spy_drop.calls] == ["gripper"]

    # 3. Zero-iteration loop `for x in xs:\n    «goto!x»\n    break\n«goto!...»` avoids NameError when xs=[].
    src_zero = "for x in xs:\n    «goto!x»\n    break\n«goto![0.4, 0.5, 0.6]»\n"
    compiled_zero = compile_ril_or_python(src_zero, dual_arm=False)
    spy_zero = _RobotSpy()
    exec(compiled_zero, {"robot": spy_zero, "xs": []}, {})
    assert [c[0] for c in spy_zero.calls] == ["goto"]


def test_ril_sequential_dynamic_grasps_outer_conditional_and_elif_syntax() -> None:
    # 1. Sequential dynamic grasps `if cond:\n    r = «grip!a»\n    r = «grip!b»` guard `a` before `b` runs.
    src_seq = "if cond:\n    r = «grip!a»\n    r = «grip!b»\n"
    compiled_seq = compile_ril_or_python(src_seq, dual_arm=False)
    spy_drop = _RobotSpy(holding=False)
    with pytest.raises(RuntimeError, match="not holding"):
        exec(compiled_seq, {"robot": spy_drop, "cond": True, "a": 0.0, "b": 1.0}, {})
    assert len(spy_drop.calls) == 1

    # 2. `r = «goto!x»\nif cond:\n    r = «grip!a»\n«goto!y»` runs cleanly when cond=False without NameError.
    src_opt = "r = «goto![0.1, 0.2, 0.3]»\nif cond:\n    r = «grip!a»\n«goto![0.4, 0.5, 0.6]»\n"
    compiled_opt = compile_ril_or_python(src_opt, dual_arm=False)
    spy_opt = _RobotSpy(holding=False)
    exec(compiled_opt, {"robot": spy_opt, "cond": False}, {})
    assert [c[0] for c in spy_opt.calls] == ["goto", "goto"]

    # 3. `«goto!...»\nif cond:\n    pass\nelif «grip!a».ok:\n    pass` compiles to valid Python syntax.
    src_elif = "«goto![0.1, 0.2, 0.3]»\nif cond:\n    pass\nelif «grip!a».ok:\n    pass\n"
    compiled_elif = compile_ril_or_python(src_elif, dual_arm=False)
    ast.parse(compiled_elif)


def test_ril_outer_dynamic_opening_branch_local_elif_and_path_specific_close() -> None:
    # 1. `r = «grip!a»\nif cond:\n    r = «grip!b»\n«goto!y»` enforces `.holding` when cond=False, a=0.
    src_dyn = "r = «grip!a»\nif cond:\n    r = «grip!b»\n«goto![0.4, 0.5, 0.6]»\n"
    compiled_dyn = compile_ril_or_python(src_dyn, dual_arm=False)
    spy_drop = _RobotSpy(holding=False)
    with pytest.raises(RuntimeError, match="not holding"):
        exec(compiled_dyn, {"robot": spy_drop, "cond": False, "a": 0.0, "b": 1.0}, {})
    assert [c[0] for c in spy_drop.calls] == ["gripper"]

    # 2. `if cond:\n    «goto!x»\nelif «grip!a».ok:\n    pass\n«goto!z»` guards `«goto!z»` when cond=True.
    src_br_elif = "if cond:\n    «goto![0.1, 0.2, 0.3]»\nelif «grip!a».ok:\n    pass\n«goto![0.4, 0.5, 0.6]»\n"
    compiled_br_elif = compile_ril_or_python(src_br_elif, dual_arm=False)

    class _FailFirstGoto(_RobotSpy):
        def goto(self, *args: Any, **kwargs: Any) -> _TargetStub:
            self.calls.append(("goto", args, kwargs))
            return _TargetStub(ok=False)

    spy_br = _FailFirstGoto()
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(compiled_br_elif, {"robot": spy_br, "cond": True, "a": 1.0}, {})
    assert len(spy_br.calls) == 1

    # 3. `r = «grip!0»\nif cond:\n    r = «grip!1»\n«goto!y»` checks holding when cond=False, allows ok when cond=True.
    src_open_close = "r = «grip!0»\nif cond:\n    r = «grip!1»\n«goto![0.4, 0.5, 0.6]»\n"
    compiled_oc = compile_ril_or_python(src_open_close, dual_arm=False)
    spy_oc_false = _RobotSpy(holding=False)
    with pytest.raises(RuntimeError, match="not holding"):
        exec(compiled_oc, {"robot": spy_oc_false, "cond": False}, {})
    assert [c[0] for c in spy_oc_false.calls] == ["gripper"]

    # Successful close (holding=True) followed by intentional open (holding=False) allows «goto!y».
    class _CloseThenOpenSpy(_RobotSpy):
        def gripper(self, *args: Any, **kwargs: Any) -> _GripStub:
            self.calls.append(("gripper", args, kwargs))
            opening_val = args[0] if args else kwargs.get("opening", 0)
            return _GripStub(ok=True, holding=(float(opening_val) < 0.03))

    spy_oc_true = _CloseThenOpenSpy()
    exec(compiled_oc, {"robot": spy_oc_true, "cond": True}, {})
    assert [c[0] for c in spy_oc_true.calls] == ["gripper", "gripper", "goto"]


# ---------------------------------------------------------------------------
# Raw assistant text fallback & Python pass-through
# ---------------------------------------------------------------------------


def test_ril_raw_assistant_text_outside_tool_call_fallback() -> None:
    raw = (
        "<think>I should find the cup and move to it.</think>\n"
        "Let me locate the red cup first:\n"
        "```python\n"
        "cup = «find!'agentview', 'red cup'»\n"
        "«goto!cup.xyz»\n"
        "```\n"
        "Done."
    )
    compiled = compile_ril_or_python(raw, dual_arm=False)
    assert "<think>" not in compiled
    assert "```" not in compiled
    assert "# Let me locate the red cup first:" in compiled
    assert "cup = robot.find('agentview', 'red cup')" in compiled
    assert "robot.goto(cup.xyz)" in compiled
    assert "# Done." in compiled

    spy = _RobotSpy()
    exec(compiled, {"robot": spy}, {})
    assert [c[0] for c in spy.calls] == ["find", "goto"]


def test_standard_python_passthrough_unchanged() -> None:
    standard_snippets = [
        "t = robot.find('agentview', 'mug')\nif t.ok:\n    robot.goto(t.xyz)\n",
        "mat = A @ f(x)\n# comment with «find!'a', 'b'»\ns = \"«goto![0, 0, 0]»\"\n",
        "@functools.lru_cache(maxsize=8)\ndef helper(x):\n    return x + 1\n",
    ]
    for src in standard_snippets:
        assert compile_ril_or_python(src, dual_arm=False) == src
        assert compile_ril_or_python(src, dual_arm=True) == src


# ---------------------------------------------------------------------------
# System prompt compaction
# ---------------------------------------------------------------------------


def test_build_compact_system_prompt_preserves_frames_and_strips_prose() -> None:
    base_prompt = (
        "Welcome! Here is a very long narrative tutorial explaining how nice robotics is.\n"
        + ("This introductory paragraph is pure conversational filler for humans. " * 20)
        + "\nCoordinate frame: world +x forward, +y left, +z up; base origin at table center.\n"
        "Cameras available: agentview, wrist.\n"
        "Please be super polite and write long essays explaining your feelings before acting "
        + ("blah " * 60)
        + "\nAPI: robot.find(cam, text), robot.goto(xyz), robot.state()\n"
        "Limit: PICTURES_PER_TURN = 8\n"
    )
    cfg_compact = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    out = build_compact_system_prompt(base_prompt, cfg_compact)

    assert "world +x forward, +y left, +z up" in out
    assert "agentview, wrist" in out
    assert "PICTURES_PER_TURN = 8" in out
    assert "robot.find(cam, text)" in out
    assert "Mask has .box, .score, .area, .id" in out
    assert "robot.things is a list" in out
    assert "batch safe consecutive actions" in out
    assert "python(code)" in out
    assert "«find!" in out
    assert "!=call" in out
    assert "super polite" not in out
    assert len(out) < len(base_prompt)

    cfg_raw = HarnessConfig.from_ablation_id("A7", bench="liberopro2", raw_flashcua_no_tools=True)
    out_raw = build_compact_system_prompt(base_prompt, cfg_raw)
    assert "zero JSON/XML or tool-call wrappers" in out_raw
    assert "robot." not in out_raw
    assert "grip!open" not in out_raw
    assert "«finish!" in out_raw

    cfg_full = HarnessConfig.from_ablation_id("A1", bench="robodojo")
    out_full = build_compact_system_prompt(base_prompt, cfg_full)
    assert out_full == base_prompt

    cfg_full_ril = HarnessConfig.from_ablation_id("A1", bench="robodojo", enable_ril_dsl=True)
    out_full_ril = build_compact_system_prompt(base_prompt, cfg_full_ril)
    assert base_prompt in out_full_ril
    assert "«goto!left,-0.18,0.05,0.86 | goto!right,0.18,0.05,0.86»" in out_full_ril


# ---------------------------------------------------------------------------
# Forbidden flags & HarnessConfig ablation presets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_input",
    [
        {"v3_async": True},
        {"mode": "async_rtc"},
        {"decision2": True},
        {"cag_enabled": True},
        {"cag_engine": "on"},
        {"continuous_s2": True},
        {"s1_consumer": "fast"},
        {"bok": 5},
        {"best_of_k": 5},
        {"jev": True},
        {"mc": True},
        {"s1": "enabled"},
        {"k": 5},
        ["--mode=v3_async", "--k=5"],
        ["--enable-cag"],
        ["mc"],
        ["s1"],
        ["k=5"],
        ["--k=5"],
        ["k5"],
        ["--k", "5"],
    ],
)
def test_validate_no_forbidden_flags_rejects_legacy_async(bad_input: Any) -> None:
    with pytest.raises(ValueError, match="Forbidden legacy"):
        validate_no_forbidden_flags(bad_input)


def test_validate_no_forbidden_flags_allows_clean_flags() -> None:
    validate_no_forbidden_flags({"r2_mode": "homography_delta", "stream_exec": True})
    validate_no_forbidden_flags(["--bench", "liberopro2", "--ablation", "A7"])


@pytest.mark.parametrize("ablation_id", VALID_ABLATION_IDS)
def test_harness_config_from_ablation_id_all_presets(ablation_id: str) -> None:
    cfg_lp = HarnessConfig.from_ablation_id(ablation_id, bench="liberopro2")
    cfg_rd = HarnessConfig.from_ablation_id(ablation_id, bench="robodojo")

    assert cfg_lp.dual_arm is False
    assert cfg_rd.dual_arm is True
    assert cfg_lp.preserve_thinking is True
    assert cfg_rd.preserve_thinking is True
    validate_no_forbidden_flags(cfg_lp.to_dict())

    if ablation_id == "A0_serial":
        assert cfg_lp.use_upstream_baseline is True
        assert cfg_lp.history_reasoning is True
        assert cfg_lp.enable_ril_dsl is False
        assert cfg_lp.stream_exec is False
        assert cfg_lp.idle_compress is False
    elif ablation_id == "A1":
        assert cfg_lp.use_upstream_baseline is False
        assert cfg_lp.history_reasoning is True
        assert cfg_lp.enable_ril_dsl is False
        assert cfg_lp.stream_exec is False
        assert cfg_lp.idle_compress is False
    elif ablation_id == "A2":
        assert cfg_lp.history_reasoning is False
        assert cfg_lp.compact_prompt is True
        assert cfg_lp.enable_ril_dsl is False
    elif ablation_id == "A3":
        assert cfg_lp.enable_ril_dsl is True
        assert cfg_lp.stream_exec is False
    elif ablation_id == "A4":
        assert cfg_lp.serving_profile == "fp8_kvfp8_ngram"
        assert cfg_lp.stream_exec is False
    elif ablation_id == "A5":
        assert cfg_lp.stream_exec is True
        assert cfg_lp.idle_compress is False
    elif ablation_id == "A6":
        assert cfg_lp.idle_compress is True
        assert cfg_lp.images_max == 16
        assert cfg_lp.images_low == 8
        assert cfg_lp.r2_mode == "full"
    elif ablation_id == "A7":
        assert cfg_lp.idle_compress is True
        assert cfg_lp.stream_exec is True
        assert cfg_lp.r2_mode == "homography_delta"
        assert cfg_lp.jpeg_quality == 80


def test_harness_config_rejects_a0_s2rua_and_invalid_bounds() -> None:
    with pytest.raises(ValueError, match="A0_s2rua"):
        HarnessConfig.from_ablation_id("A0_s2rua", bench="liberopro2")

    with pytest.raises(ValueError):
        HarnessConfig(images_max=4, images_low=8)

    with pytest.raises(ValueError):
        HarnessConfig(serving_profile="v3_async_profile")


@pytest.mark.parametrize(
    "field_name",
    ["history_reasoning", "compact_prompt", "enable_ril_dsl", "stream_exec", "idle_compress"],
)
def test_harness_config_rejects_string_false_on_boolean_fields(field_name: str) -> None:
    with pytest.raises(TypeError, match="must be bool"):
        HarnessConfig.from_dict({field_name: "false"})


def test_ril_assert_holding_retains_ok_guard_before_motion() -> None:
    src = "r = «grip!0»\nassert r.holding\n«goto![0.4, 0.5, 0.6]»\n"
    compiled = compile_ril_or_python(src, dual_arm=False)
    assert "r.ok" in compiled

    class _BadOkHoldingSpy(_RobotSpy):
        def gripper(self, *args: Any, **kwargs: Any) -> _GripStub:
            self.calls.append(("gripper", args, kwargs))
            return _GripStub(ok=False, holding=True)

    spy = _BadOkHoldingSpy()
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(compiled, {"robot": spy}, {})
    assert [c[0] for c in spy.calls] == ["gripper"]


def test_ril_flushes_allocated_temp_guard_before_user_overwrite() -> None:
    src = "«goto![0.1, 0.2, 0.3]»\n_fc_tmp_0 = 3\n«goto![0.4, 0.5, 0.6]»\n"
    compiled = compile_ril_or_python(src, dual_arm=False)

    class _FailFirstGoto(_RobotSpy):
        def goto(self, *args: Any, **kwargs: Any) -> _TargetStub:
            self.calls.append(("goto", args, kwargs))
            return _TargetStub(ok=False)

    spy = _FailFirstGoto()
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(compiled, {"robot": spy}, {})
    assert len(spy.calls) == 1


def test_ril_rejects_mismatched_delimiters_preserves_matmul_and_merge_overrides() -> None:
    # 1. `«goto!x]` must raise ValueError (mismatched delimiter), never compile to `robot.goto(x)`.
    with pytest.raises(ValueError, match="Unclosed|Mismatched|Unterminated|delimiter"):
        compile_ril_or_python("«goto!x]\n", dual_arm=False)

    # 2. `A @ g(x)` is matrix multiplication, not a FlashCUA block.
    matmul_src = "res = A @ g(x)\n"
    assert compile_ril_or_python(matmul_src, dual_arm=False) == matmul_src

    # 3. `HarnessConfig.merge_overrides` merges onto preset & rejects conflicting bench/dual_arm.
    base_rd = HarnessConfig.from_ablation_id("A1", bench="robodojo")
    merged = HarnessConfig.merge_overrides(base_rd, {"max_tokens": 512})
    assert merged.bench == "robodojo"
    assert merged.dual_arm is True
    assert merged.stream_exec is False
    assert merged.max_tokens == 512

    with pytest.raises(ValueError, match="Conflicting bench"):
        HarnessConfig.merge_overrides(base_rd, {"bench": "liberopro2"})
    with pytest.raises(ValueError, match="Conflicting dual_arm"):
        HarnessConfig.merge_overrides(base_rd, {"dual_arm": False})


def test_ril_preserves_think_tag_inside_print_string_literal(capsys: pytest.CaptureFixture[str]) -> None:
    src = 'r = «goto![0.1, 0.2, 0.3]»\nprint("<think>hey</think>")\n'
    compiled = compile_ril_or_python(src, dual_arm=False)
    assert 'print("<think>hey</think>")' in compiled

    spy = _RobotSpy()
    exec(compiled, {"robot": spy}, {})
    captured = capsys.readouterr()
    assert "<think>hey</think>" in captured.out
    assert ("goto", ([0.1, 0.2, 0.3],), {}) in spy.calls


def test_ril_conditional_close_after_open_multiline_call_and_multidigit_bok() -> None:
    # 1. r = «grip!1»; if cond: r = «grip!0»; «goto!y»
    # Must skip .holding check when cond=False (r stays open), and enforce .holding when cond=True.
    branch_src = "r = «grip!1»\nif cond:\n    r = «grip!0»\n«goto![0.1, 0.2, 0.3]»\n"
    compiled = compile_ril_or_python(branch_src, dual_arm=False)

    spy_open = _RobotSpy(holding=False)
    exec(compiled, {"robot": spy_open, "cond": False}, {})
    assert len(spy_open.calls) == 2  # gripper(1) + goto

    spy_failed_close = _RobotSpy(holding=False)
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(compiled, {"robot": spy_failed_close, "cond": True}, {})

    spy_ok_close = _RobotSpy(holding=True)
    exec(compiled, {"robot": spy_ok_close, "cond": True}, {})
    assert len(spy_ok_close.calls) == 3  # gripper(1) + gripper(0) + goto

    # 2. Multiline FlashCUA block expands cleanly as a complete logical statement.
    multi_src = "r = «goto!\n    [1, 2, 3]\n»\n"
    compiled_multi = compile_ril_or_python(multi_src, dual_arm=False)
    ast.parse(compiled_multi)
    spy_multi = _RobotSpy()
    exec(compiled_multi, {"robot": spy_multi}, {})
    assert spy_multi.calls == [("goto", ([1, 2, 3],), {})]

    # 3. validate_no_forbidden_flags rejects multi-digit K>1 values (and centralized validator rejects K=1).
    for bad in ("K=10", "K=16", "--k=12", "best_of_k=100", "K=1", "--k=1"):
        with pytest.raises(ValueError, match="[Ff]orbidden"):
            validate_no_forbidden_flags([bad])
    validate_no_forbidden_flags(["--max-turns=20", "--r2-mode=homography_delta"])


def test_ril_independent_conditionals_and_shadowed_conditional_rebind() -> None:
    # 1. Separate conditionals: `if a: r = «grip!0»; if b: r = «grip!1»; «goto!y»`
    # When a=True and b=False, r.holding MUST still be enforced before «goto!y».
    src_sep = "if a:\n    r = «grip!0»\nif b:\n    r = «grip!1»\n«goto![0.4, 0.5, 0.6]»\n"
    compiled_sep = compile_ril_or_python(src_sep, dual_arm=False)

    spy_drop = _RobotSpy(holding=False)
    with pytest.raises(RuntimeError, match="not holding"):
        exec(compiled_sep, {"robot": spy_drop, "a": True, "b": False}, {})
    assert [c[0] for c in spy_drop.calls] == ["gripper"]

    spy_hold = _RobotSpy(holding=True)
    exec(compiled_sep, {"robot": spy_hold, "a": True, "b": False}, {})
    assert [c[0] for c in spy_hold.calls] == ["gripper", "goto"]

    spy_open_b = _RobotSpy(holding=False)
    exec(compiled_sep, {"robot": spy_open_b, "a": False, "b": True}, {})
    assert [c[0] for c in spy_open_b.calls] == ["gripper", "goto"]

    # 2. Shadowed conditional rebind: `r = «goto!x»; if cond: r = None; «goto!y»`
    # When cond=True and «goto!x» succeeded, «goto!y» guards original motion result without AttributeError.
    src_rebind = "r = «goto![0.1, 0.2, 0.3]»\nif cond:\n    r = None\n«goto![0.4, 0.5, 0.6]»\n"
    compiled_rebind = compile_ril_or_python(src_rebind, dual_arm=False)

    spy_ok = _RobotSpy()
    exec(compiled_rebind, {"robot": spy_ok, "cond": True}, {})
    assert [c[0] for c in spy_ok.calls] == ["goto", "goto"]

    # And if first «goto!x» failed, rebinding r = None in branch still enforces guard on original motion result.
    class _FailFirstGotoSpy(_RobotSpy):
        def goto(self, *args: Any, **kwargs: Any) -> _TargetStub:
            self.calls.append(("goto", args, kwargs))
            return _TargetStub(ok=False)

    spy_fail = _FailFirstGotoSpy()
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(compiled_rebind, {"robot": spy_fail, "cond": True}, {})
    assert len(spy_fail.calls) == 1


def test_ril_parenthesized_grasp_assignment_preserves_holding_guard() -> None:
    src = "r = («grip!0»)\n«goto![0.1, 0.2, 0.3]»\n"
    compiled = compile_ril_or_python(src, dual_arm=False)
    assert "holding" in compiled
    assert ".ok" in compiled

    spy_drop = _RobotSpy(holding=False)
    with pytest.raises(RuntimeError, match="not holding"):
        exec(compiled, {"robot": spy_drop}, {})
    assert [c[0] for c in spy_drop.calls] == ["gripper"]

    spy_hold = _RobotSpy(holding=True)
    exec(compiled, {"robot": spy_hold}, {})
    assert [c[0] for c in spy_hold.calls] == ["gripper", "goto"]


def test_ril_annotated_chained_multiline_nested_dynamic_and_a2_prompt() -> None:
    # 1. Annotated & chained assignments enforce `.holding` guard before `«goto!y»`.
    for assign_src in (
        "r: object = «grip!0»\n«goto![0.1, 0.2, 0.3]»\n",
        "r = s = «grip!0»\n«goto![0.1, 0.2, 0.3]»\n",
    ):
        compiled = compile_ril_or_python(assign_src, dual_arm=False)
        assert "holding" in compiled
        spy_drop = _RobotSpy(holding=False)
        with pytest.raises(RuntimeError, match="not holding"):
            exec(compiled, {"robot": spy_drop}, {})
        assert [c[0] for c in spy_drop.calls] == ["gripper"]

    # 2. Multiline parenthesized bare block `r = (\n    «grip!0»\n)\n«goto!y»` compiles & enforces guard.
    multi_paren = "r = (\n    «grip!0»\n)\n«goto![0.1, 0.2, 0.3]»\n"
    compiled_mp = compile_ril_or_python(multi_paren, dual_arm=False)
    ast.parse(compiled_mp)
    spy_mp_drop = _RobotSpy(holding=False)
    with pytest.raises(RuntimeError, match="not holding"):
        exec(compiled_mp, {"robot": spy_mp_drop}, {})
    spy_mp_ok = _RobotSpy(holding=True)
    exec(compiled_mp, {"robot": spy_mp_ok}, {})
    assert [c[0] for c in spy_mp_ok.calls] == ["gripper", "goto"]

    # 3. Chained measure then dynamic gripper opening expands cleanly.
    nested_src = "m = «measure!target»\nr = «grip!m.width»\n«goto![0.1, 0.2, 0.3]»\n"
    compiled_nested = compile_ril_or_python(nested_src, dual_arm=False)
    assert "«" not in compiled_nested
    assert "robot.measure(target)" in compiled_nested

    class _MeasureWidthSpy(_RobotSpy):
        def measure(self, t: Any) -> Any:
            self.calls.append(("measure", (t,), {}))
            return type("M", (), {"ok": True, "width": 0.0})()

    spy_nw = _MeasureWidthSpy(holding=False)
    with pytest.raises(RuntimeError, match="not holding"):
        exec(compiled_nested, {"robot": spy_nw, "target": _TargetStub()}, {})
    assert [c[0] for c in spy_nw.calls] == ["measure", "gripper"]

    # 4. Single-arm dynamic keyword opening `«grip!arm='left', opening=width»` strips `arm='left'`.
    kw_dyn_src = "r = «grip!arm='left', opening=width»\n"
    compiled_kd = compile_ril_or_python(kw_dyn_src, dual_arm=False)
    assert "arm=" not in compiled_kd
    assert "robot.gripper(opening=" in compiled_kd

    # 5. Dual-arm mixed positional arm + keyword target `«goto!'left', xyz=target»` and `«grip!'left', opening=0»`.
    dual_mix = "«goto!'left', xyz=target»\nr = «grip!'left', opening=0»\n"
    compiled_dm = compile_ril_or_python(dual_mix, dual_arm=True)
    assert "robot.goto('left', xyz=target)" in compiled_dm
    assert "robot.gripper('left', opening=0)" in compiled_dm

    # 6. A2 compact prompt (`enable_ril_dsl=False`) instructs python(code), NOT FlashCUA «...».
    a2_cfg = HarnessConfig.from_ablation_id("A2", bench="liberopro2")
    a2_prompt = build_compact_system_prompt("Coordinate frame: world +x forward.", a2_cfg)
    assert "FlashCUA" not in a2_prompt
    assert "«" not in a2_prompt
    a3_cfg = HarnessConfig.from_ablation_id("A3", bench="liberopro2")
    a3_prompt = build_compact_system_prompt("Coordinate frame: world +x forward.", a3_cfg)
    assert "FlashCUA" in a3_prompt and "«" in a3_prompt


def test_ril_mixed_branch_rebind_and_multiline_python_expr_guard_placement() -> None:
    # 1. r = «goto!x»; if pick: r = «grip!0» else: r = None; «goto!y»
    # Guards «goto!x» before the branch, enforces .holding when pick=True, and avoids AttributeError when pick=False.
    src_mix = (
        "r = «goto![0.1, 0.2, 0.3]»\n"
        "if pick:\n"
        "    r = «grip!0»\n"
        "else:\n"
        "    r = None\n"
        "«goto![0.4, 0.5, 0.6]»\n"
    )
    compiled_mix = compile_ril_or_python(src_mix, dual_arm=False)
    ast.parse(compiled_mix)

    class _FailFirstGotoSpy(_RobotSpy):
        def goto(self, *args: Any, **kwargs: Any) -> _TargetStub:
            self.calls.append(("goto", args, kwargs))
            return _TargetStub(ok=(len(self.calls) > 1))

    # Pre-branch «goto!x» failure must abort before `if pick:` enters.
    spy_fail_pre = _FailFirstGotoSpy()
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(compiled_mix, {"robot": spy_fail_pre, "pick": False}, {})
    assert len(spy_fail_pre.calls) == 1

    # pick=True, failed grasp -> aborts before final «goto!y».
    spy_pick_drop = _RobotSpy(holding=False)
    with pytest.raises(RuntimeError, match="not holding"):
        exec(compiled_mix, {"robot": spy_pick_drop, "pick": True}, {})
    assert [c[0] for c in spy_pick_drop.calls] == ["goto", "gripper"]

    # pick=True, successful grasp -> runs final «goto!y».
    spy_pick_hold = _RobotSpy(holding=True)
    exec(compiled_mix, {"robot": spy_pick_hold, "pick": True}, {})
    assert [c[0] for c in spy_pick_hold.calls] == ["goto", "gripper", "goto"]

    # pick=False (r = None in else branch) -> avoids AttributeError on r.holding / r.ok and runs «goto!y».
    spy_else_none = _RobotSpy(holding=False)
    exec(compiled_mix, {"robot": spy_else_none, "pick": False}, {})
    assert [c[0] for c in spy_else_none.calls] == ["goto", "goto"]

    # 2. `r = «grip!0»\nresults = [\n    robot.goto(y)\n]` injects guard before `results = [` (valid AST).
    src_multiline_py = "r = «grip!0»\nresults = [\n    robot.goto([0.1, 0.2, 0.3])\n]\n"
    compiled_mp = compile_ril_or_python(src_multiline_py, dual_arm=False)
    ast.parse(compiled_mp)
    assert compiled_mp.index("raise RuntimeError(") < compiled_mp.index("results = [")
    spy_mp_drop = _RobotSpy(holding=False)
    with pytest.raises(RuntimeError, match="not holding"):
        exec(compiled_mp, {"robot": spy_mp_drop}, {})
    assert [c[0] for c in spy_mp_drop.calls] == ["gripper"]


@pytest.mark.parametrize(
    ("bad_src", "dual_arm"),
    [
        ("«goto!,xyz»\n", False),
        ("«grip!,0»\n", False),
        ('«goto!arm="left"»\n', True),
        ('«grip!arm="left"»\n', True),
    ],
)
def test_ril_rejects_empty_and_incomplete_arguments(bad_src: str, dual_arm: bool) -> None:
    with pytest.raises(ValueError):
        compile_ril_or_python(bad_src, dual_arm=dual_arm)


def test_ril_survives_optimize_level_one_and_rejects_hyphenated_flags_and_unknown_profile() -> None:
    # 1. Compiled FlashCUA guard MUST still fire under Python `optimize=1` (-O flag removes `assert`).
    compiled = compile_ril_or_python("r = «grip!0»\n«goto![0.1, 0.2, 0.3]»\n", dual_arm=False)
    code_opt = compile(compiled, "<ril_opt1>", "exec", optimize=1)
    spy_drop = _RobotSpy(holding=False)
    with pytest.raises(RuntimeError, match="not holding"):
        exec(code_opt, {"robot": spy_drop}, {})
    assert [c[0] for c in spy_drop.calls] == ["gripper"]

    # 2. Config/CLI validator rejects hyphenated legacy flags and training commands.
    for bad_flag in ("--v3-async", "--best-of-k", "--sft", "train.py"):
        with pytest.raises(ValueError, match="[Ff]orbidden"):
            validate_no_forbidden_flags([bad_flag])

    # 3. Unknown serving_profile must raise ValueError.
    with pytest.raises(ValueError):
        HarnessConfig(serving_profile="unknown_nonexistent_profile")


def test_ril_flushes_perception_guard_before_attribute_extract_and_bare_assert_under_opt() -> None:
    # 1. `t = «find!'cam', 'cup'»\np = t.xyz\n«goto!p»` flushes `t` RuntimeError guard right before `p = t.xyz`.
    src_attr = "t = «find!'agentview', 'cup'»\np = t.xyz\n«goto!p»\n"
    compiled_attr = compile_ril_or_python(src_attr, dual_arm=False)
    assert compiled_attr.index("raise RuntimeError(") < compiled_attr.index("p = t.xyz")

    spy_fail = _RobotSpy(find_ok=False)
    with pytest.raises(RuntimeError, match="FlashCUA guard failed: t"):
        exec(compiled_attr, {"robot": spy_fail}, {})
    assert [c[0] for c in spy_fail.calls] == ["find"]

    # 2. Bare user `assert r.ok and r.holding` must NOT discharge RuntimeError guard under optimize=1.
    src_assert = "r = «grip!0»\nassert r.ok and r.holding\n«goto![0.1, 0.2, 0.3]»\n"
    compiled_assert = compile_ril_or_python(src_assert, dual_arm=False)
    assert "raise RuntimeError(" in compiled_assert
    code_opt = compile(compiled_assert, "<ril_opt1_assert>", "exec", optimize=1)
    spy_drop = _RobotSpy(holding=False)
    with pytest.raises(RuntimeError, match="not holding"):
        exec(code_opt, {"robot": spy_drop}, {})
    assert [c[0] for c in spy_drop.calls] == ["gripper"]


def test_ril_nested_perception_macro_hoists_and_guards_before_enclosing_motion() -> None:
    src = "«find!'agentview', 'cup' > goto!_fc_tmp_0.xyz»\n"
    # More idiomatically with named binding or inline Python expression:
    src = "t = «find!'agentview', 'cup'»\n«goto!t.xyz»\n"
    compiled = compile_ril_or_python(src, dual_arm=False)
    assert "raise RuntimeError(" in compiled
    assert compiled.index("robot.find('agentview', 'cup')") < compiled.index("raise RuntimeError(")
    assert compiled.index("raise RuntimeError(") < compiled.index("robot.goto(")

    spy_fail = _RobotSpy(find_ok=False)
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(compiled, {"robot": spy_fail}, {})
    assert [c[0] for c in spy_fail.calls] == ["find"]

    spy_ok = _RobotSpy(find_ok=True)
    exec(compiled, {"robot": spy_ok}, {})
    assert [c[0] for c in spy_ok.calls] == ["find", "goto"]


def test_ril_lazy_short_circuit_lambda_comprehension_nested_guards_under_opt() -> None:
    # 1. Conditional Python guard around «find!...» + «goto!...» short-circuits when ready=True.
    src_if = (
        "if ready:\n"
        "    «goto!default»\n"
        "else:\n"
        "    _t = «find!'agentview', 'cup'»\n"
        "    «goto!_t.xyz»\n"
    )
    comp_if = compile_ril_or_python(src_if, dual_arm=False)
    code_if = compile(comp_if, "<ifexp_opt1>", "exec", optimize=1)

    spy_skip = _RobotSpy(find_ok=False)
    exec(code_if, {"robot": spy_skip, "ready": True, "default": [0.5, 0.5, 0.5]}, {})
    assert spy_skip.calls == [("goto", ([0.5, 0.5, 0.5],), {})]

    spy_eval_fail = _RobotSpy(find_ok=False)
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(code_if, {"robot": spy_eval_fail, "ready": False, "default": [0.5, 0.5, 0.5]}, {})
    assert [c[0] for c in spy_eval_fail.calls] == ["find"]

    # 2. Single evaluation of dynamic «grip!next_open()» inside conditional branch under optimize=1:
    evals = 0

    def next_open() -> float:
        nonlocal evals
        evals += 1
        return 0.0

    src_dyn_if = "out = None\nif not skip:\n    out = «grip!next_open()»\n"
    comp_dyn_if = compile_ril_or_python(src_dyn_if, dual_arm=False)
    code_dyn_if = compile(comp_dyn_if, "<dyn_if_opt1>", "exec", optimize=1)

    spy_dyn_skip = _RobotSpy(holding=False)
    exec(code_dyn_if, {"robot": spy_dyn_skip, "skip": True, "next_open": next_open}, {})
    assert evals == 0
    assert spy_dyn_skip.calls == []

    spy_dyn_fail = _RobotSpy(holding=False)
    exec(code_dyn_if, {"robot": spy_dyn_fail, "skip": False, "next_open": next_open}, {})
    assert evals == 1
    assert [c[0] for c in spy_dyn_fail.calls] == ["gripper"]

    # 3. Function and loop containing `«find!...» > «goto!...»` guard under optimize=1.
    for expr_src in (
        "def fn():\n    t = «find!'agentview', 'cup'»\n    «goto!t.xyz»\nfn()\n",
        "for _ in [1]:\n    t = «find!'agentview', 'cup'»\n    «goto!t.xyz»\n",
    ):
        comp_e = compile_ril_or_python(expr_src, dual_arm=False)
        code_e = compile(comp_e, "<expr_opt1>", "exec", optimize=1)
        spy_e = _RobotSpy(find_ok=False)
        with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
            exec(code_e, {"robot": spy_e}, {})
        assert [c[0] for c in spy_e.calls] == ["find"]


def test_round33_macro_kwarg_strict_validation_comparisons_and_left_to_right_eval() -> None:
    # [P1-1] Invalid/unsupported kwargs or missing required args raise ValueError,
    # while `==` comparisons inside action arguments compile cleanly without confusion.
    for bad_macro in ("«grip!force=2»\n", "«grip!»\n", "«goto!foo=1»\n"):
        with pytest.raises(ValueError):
            compile_ril_or_python(bad_macro, dual_arm=False)

    comp_cmp = compile_ril_or_python("«grip!(0 if x == 1 else 1)»\n", dual_arm=False)
    spy_cmp = _RobotSpy(holding=True)
    exec(comp_cmp, {"robot": spy_cmp, "x": 1}, {})
    assert spy_cmp.calls == [("gripper", (0,), {})]

    # [P1-2] Inline `robot.goto(robot.to_world(«look!», «find!"agentview", "x"»))` preserves left-to-right eval: `look` BEFORE `find`!
    src_ltr = 'robot.goto(robot.to_world(«look!», «find!"agentview", "x"»))\n'
    comp_ltr = compile_ril_or_python(src_ltr, dual_arm=False)
    code_ltr = compile(comp_ltr, "<ltr_opt1>", "exec", optimize=1)

    spy_ok = _RobotSpy(find_ok=True)
    exec(code_ltr, {"robot": spy_ok}, {})
    assert [c[0] for c in spy_ok.calls] == ["look", "find", "to_world", "goto"]

    spy_fail = _RobotSpy(find_ok=False)
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(code_ltr, {"robot": spy_fail}, {})
    assert [c[0] for c in spy_fail.calls] == ["look", "find"]


def test_round37_embedded_macro_guard_and_dynamic_gripper_consistency() -> None:
    import types

    # 1. [P1-1] Embedded motion block `results = [«goto!x»]\n«goto!y»` enforces immediate guard on first goto before second goto.
    src_emb = "results = [«goto![0.1, 0.2, 0.3]»]\n«goto![0.4, 0.5, 0.6]»\n"
    compiled_emb = compile_ril_or_python(src_emb, dual_arm=False)
    code_emb = compile(compiled_emb, "<ril_emb>", "exec", optimize=1)

    class _FailFirstRobot:
        def __init__(self) -> None:
            self.calls: list[Any] = []

        def goto(self, pos: Any) -> Any:
            self.calls.append(pos)
            return types.SimpleNamespace(ok=False)

    spy_emb = _FailFirstRobot()
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(code_emb, {"robot": spy_emb})
    assert spy_emb.calls == [[0.1, 0.2, 0.3]]

    # 2. [P1-2] `opening = "0.01"\nr = «grip!opening»\n«goto!target»` and `r = «grip!close=True»\n«goto!target»`
    # both enforce `.holding` across static & dynamic classifiers even under optimize=1.
    for gr_src in (
        'opening = "0.01"\nr = «grip!opening»\n«goto![0.2, 0.3, 0.4]»\n',
        "r = «grip!close=True»\n«goto![0.2, 0.3, 0.4]»\n",
    ):
        comp_gr = compile_ril_or_python(gr_src, dual_arm=False)
        code_gr = compile(comp_gr, "<ril_gr>", "exec", optimize=1)

        class _NoHoldRobot:
            def __init__(self) -> None:
                self.gotos: list[Any] = []

            def gripper(self, *args: Any, **kwargs: Any) -> Any:
                return types.SimpleNamespace(ok=True, holding=False)

            def goto(self, pos: Any) -> Any:
                self.gotos.append(pos)
                return types.SimpleNamespace(ok=True)

        spy_gr = _NoHoldRobot()
        with pytest.raises(RuntimeError, match="not holding"):
            exec(code_gr, {"robot": spy_gr})
        assert spy_gr.gotos == []


def test_round38_lazy_bool_guard_dynamic_grasp_kwarg_rejection_missing_holding_and_prompt_constraints() -> None:
    import types

    # #5: Failed first motion inside `«goto!x»` > `«goto!y»` executes ZERO subsequent motions.
    bool_src = "ok = «goto![0.1, 0.2, 0.3] > goto![0.4, 0.5, 0.6]»\n"
    bool_compiled = compile_ril_or_python(bool_src, dual_arm=False)
    bool_code = compile(bool_compiled, "<ril_bool>", "exec", optimize=1)

    class _BoolRobot:
        def __init__(self) -> None:
            self.calls: list[Any] = []

        def goto(self, pos: Any) -> Any:
            self.calls.append(pos)
            return types.SimpleNamespace(ok=False)

    spy_b = _BoolRobot()
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(bool_code, {"robot": spy_b})
    assert spy_b.calls == [[0.1, 0.2, 0.3]]

    # #6a: Dynamic gripper with unsupported kwargs is rejected at compile time.
    with pytest.raises(ValueError):
        compile_ril_or_python("opening = 0.0\n«grip!opening, extra=1»\n", dual_arm=False)

    # #6b: Closing grip returning an object WITHOUT a `.holding` attribute fails closed (P1-2).
    no_attr_src = "r = «grip!0»\n«goto![0.1, 0.2, 0.3]»\n"
    no_attr_code = compile(compile_ril_or_python(no_attr_src, dual_arm=False), "<ril_no_hold_attr>", "exec", optimize=1)

    class _MissingHoldingAttrRobot:
        def __init__(self) -> None:
            self.gotos: list[Any] = []

        def gripper(self, *args: Any, **kwargs: Any) -> Any:
            return types.SimpleNamespace(ok=True)  # no .holding attribute!

        def goto(self, pos: Any) -> Any:
            self.gotos.append(pos)
            return types.SimpleNamespace(ok=True)

    spy_mh = _MissingHoldingAttrRobot()
    with pytest.raises(RuntimeError, match="not holding"):
        exec(no_attr_code, {"robot": spy_mh})
    assert spy_mh.gotos == []

    # #6c: Long (>240 char) mandatory constraints/workspace bounds are preserved verbatim in compact prompt (P1-4).
    long_constraint = (
        "Safety constraint: never move gripper below table height z >= 0.015 meters while holding objects "
        "and keep workspace bounds within x in [-0.45, 0.45], y in [-0.50, 0.50], and avoid collision with "
        "all surrounding cabinet fixtures, fragile glassware, and calibration markers at all times during execution."
    )
    assert len(long_constraint) > 240
    cfg_c = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    compact_p = build_compact_system_prompt(f"Hello assistant.\n{long_constraint}\nNice day!", cfg_c)
    assert long_constraint in compact_p


def test_round39_reassignment_to_none_enforces_holding_and_conflicting_gr_args_rejected() -> None:
    # P0: Reassigning `r = None` after `r = «grip!0»` MUST NOT clear the pending `.holding` guard.
    src = "r = «grip!0»\nr = None\n«goto![0.1, 0.2, 0.3]»\n"
    compiled = compile_ril_or_python(src, dual_arm=False)
    code_obj = compile(compiled, "<ril_r39_none>", "exec", optimize=1)

    class _DropRobot:
        def __init__(self) -> None:
            self.gotos: list[Any] = []

        def gripper(self, *args: Any, **kwargs: Any) -> Any:
            import types as _types

            return _types.SimpleNamespace(ok=True, holding=False)

        def goto(self, pos: Any) -> Any:
            import types as _types

            self.gotos.append(pos)
            return _types.SimpleNamespace(ok=True)

    spy = _DropRobot()
    with pytest.raises(RuntimeError, match="not holding"):
        exec(code_obj, {"robot": spy}, {})
    assert spy.gotos == []

    # P1: Conflicting gripper opening & close args must raise ValueError.
    for bad in ("«grip!opening=1, close=True»\n", "«grip!0.5, close=True»\n"):
        with pytest.raises(ValueError):
            compile_ril_or_python(bad, dual_arm=False)


def test_round40_ril_to_ril_rebind_dynamic_grasp_unknown_wait_order_and_prompt_keep() -> None:
    # P0-05: Action-to-action rebinding (`r = «grip!0»; r = «find!...»`) MUST preserve earlier grasp guard!
    src_rebind = "r = «grip!0»\nr = «find!'front', 'object'»\n«goto![0.1, 0.2, 0.3]»\n"
    comp_rebind = compile(compile_ril_or_python(src_rebind, dual_arm=False), "<r40_rebind>", "exec", optimize=1)

    class _DropThenFindRobot:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def gripper(self, *args: Any, **kwargs: Any) -> Any:
            import types as _types

            self.calls.append("gripper")
            return _types.SimpleNamespace(ok=True, holding=False)

        def find(self, *args: Any, **kwargs: Any) -> Any:
            import types as _types

            self.calls.append("find")
            return _types.SimpleNamespace(ok=True)

        def goto(self, *args: Any, **kwargs: Any) -> Any:
            import types as _types

            self.calls.append("goto")
            return _types.SimpleNamespace(ok=True)

    spy = _DropThenFindRobot()
    with pytest.raises(RuntimeError, match="not holding"):
        exec(comp_rebind, {"robot": spy}, {})
    assert spy.calls[0] == "gripper"
    assert "goto" not in spy.calls

    # P1-04: Dynamic unknown string passed to «grip!...» raises ValueError at runtime instead of silently skipping.
    src_unk = "opening = 'unknown'\nr = «grip!opening»\n«goto![0.1, 0.2, 0.3]»\n"
    comp_unk = compile(compile_ril_or_python(src_unk, dual_arm=False), "<r40_unk>", "exec", optimize=1)
    with pytest.raises(ValueError):
        exec(comp_unk, {"robot": _DropThenFindRobot()}, {})

    # P1-05: Inline `«world!a, (10, 20)»` preserves evaluation order relative to earlier `«look!»`.
    src_w = "a = «look!»; b = «world!a, (10, 20)»\n"
    # Compile as two lines so binding + usage work sequentially:
    src_w = "a = «look!»\nb = «world!a, (10, 20)»\n"
    comp_w = compile(compile_ril_or_python(src_w, dual_arm=False), "<r40_w>", "exec", optimize=1)
    order: list[str] = []

    class _OrderRobot:
        def look(self) -> Any:
            import types as _types

            order.append("look")
            return _types.SimpleNamespace(ok=True)

        def to_world(self, cam: Any, uv: Any) -> Any:
            import types as _types

            order.append("to_world")
            return _types.SimpleNamespace(ok=True)

    exec(comp_w, {"robot": _OrderRobot()}, {})
    assert order == ["look", "to_world"]

    # P1-06: Safety instruction without exact legacy keyword still preserved in compact prompt.
    cfg_p = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    compact = build_compact_system_prompt(
        "Intro prose.\nKeep the gripper upright throughout.\nNice day!",
        cfg_p,
    )
    assert "Keep the gripper upright throughout." in compact


def test_round41_p1_05_p1_06_status_inspection_and_conditional_expr_guards() -> None:
    import types

    # 1. [P1-05]: Status inspection `print(«grip!0».ok)` MUST NOT suppress the pending grasp holding guard.
    src_insp = "print(«grip!0».ok)\n«goto![0.1, 0.2, 0.3]»\n"
    comp_insp = compile(compile_ril_or_python(src_insp, dual_arm=False), "<r41_insp>", "exec", optimize=1)

    class _InspectSpy:
        def __init__(self, *, holding: bool, measure_ok: bool = True) -> None:
            self.holding = holding
            self.measure_ok = measure_ok
            self.calls: list[str] = []

        def gripper(self, *args: Any, **kwargs: Any) -> Any:
            self.calls.append("gripper")
            return types.SimpleNamespace(ok=True, holding=self.holding)

        def measure(self, *args: Any, **kwargs: Any) -> Any:
            self.calls.append("measure")
            return types.SimpleNamespace(ok=self.measure_ok, dist=0.25)

        def goto(self, *args: Any, **kwargs: Any) -> Any:
            self.calls.append("goto")
            return types.SimpleNamespace(ok=True)

    spy_drop = _InspectSpy(holding=False)
    with pytest.raises(RuntimeError, match="not holding|FlashCUA guard failed"):
        exec(comp_insp, {"robot": spy_drop}, {})
    assert spy_drop.calls == ["gripper"]

    spy_ok = _InspectSpy(holding=True)
    exec(comp_insp, {"robot": spy_ok}, {})
    assert spy_ok.calls == ["gripper", "goto"]

    # 2. [P1-06]: Conditional measure + goto guards `measure!` when enabled=True and skips when False.
    src_cond = "if enabled:\n    _m = «measure!target»\n    «goto!_m»\nelse:\n    «goto!fallback»\n"
    comp_cond = compile(compile_ril_or_python(src_cond, dual_arm=False), "<r41_cond>", "exec", optimize=1)

    spy_fail_m = _InspectSpy(holding=True, measure_ok=False)
    with pytest.raises(RuntimeError, match="FlashCUA guard failed"):
        exec(comp_cond, {"robot": spy_fail_m, "target": "cup", "enabled": True, "fallback": [0.0, 0.0, 0.0]}, {})
    assert spy_fail_m.calls == ["measure"]

    spy_short = _InspectSpy(holding=True, measure_ok=False)
    exec(comp_cond, {"robot": spy_short, "target": "cup", "enabled": False, "fallback": [0.0, 0.0, 0.0]}, {})
    assert spy_short.calls == ["goto"]


def test_round42_p0_05_p1_14_p1_15_ok_predicate_alias_conflicts_and_prompt_preserve() -> None:
    import types

    # 1. [P0-05]: `if «grip!0».ok:` MUST NOT bypass `.holding` check before subsequent motion!
    src_ok_pred = "if «grip!0».ok:\n    «goto![0.1, 0.2, 0.3]»\n"
    comp_ok_pred = compile(compile_ril_or_python(src_ok_pred, dual_arm=False), "<r42_ok>", "exec", optimize=1)

    class _GripOnlyOkRobot:
        def __init__(self, *, holding: bool) -> None:
            self.holding = holding
            self.calls: list[str] = []

        def gripper(self, *args: Any, **kwargs: Any) -> Any:
            self.calls.append("gripper")
            return types.SimpleNamespace(ok=True, holding=self.holding)

        def goto(self, *args: Any, **kwargs: Any) -> Any:
            self.calls.append("goto")
            return types.SimpleNamespace(ok=True)

    spy_fail = _GripOnlyOkRobot(holding=False)
    with pytest.raises(RuntimeError, match="not holding|FlashCUA guard failed"):
        exec(comp_ok_pred, {"robot": spy_fail}, {})
    assert spy_fail.calls == ["gripper"]

    spy_pass = _GripOnlyOkRobot(holding=True)
    exec(comp_ok_pred, {"robot": spy_pass}, {})
    assert spy_pass.calls == ["gripper", "goto"]

    # 2. [P1-14]: Duplicate/conflicting action aliases and extra positional args raise ValueError.
    for bad_macro, is_dual in (
        ("«goto!target=[0.1, 0.2, 0.3], xyz=[0.4, 0.5, 0.6]»\n", False),
        ("«measure!'agentview', target='wrist'»\n", False),
        ("«goto!'left', [0.1, 0.2, 0.3], [0.4, 0.5, 0.6]»\n", True),
    ):
        with pytest.raises(ValueError):
            compile_ril_or_python(bad_macro, dual_arm=is_dual)

    # 3. [P1-15]: Authoritative narrative constraints & indented code blocks preserved intact.
    cfg_p = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    raw_prompt = (
        "Operational safety notice:\n"
        "Always orient the wrist camera downward.\n"
        "Example:\n"
        "if ready:\n"
        "    robot.goto(target)\n"
        "    robot.goto(target)\n"
    )
    compact = build_compact_system_prompt(raw_prompt, cfg_p)
    assert "Always orient the wrist camera downward." in compact
    assert "if ready:\n    robot.goto(target)\n    robot.goto(target)" in compact
