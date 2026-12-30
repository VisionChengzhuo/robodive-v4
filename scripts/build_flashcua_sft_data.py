#!/usr/bin/env python3
"""Deterministic AST decompiler & FlashCUA-RUA SFT dataset builder.

Converts existing HexaShell Python tool-call SFT/teleop/successful trajectories
(e.g., Fast-RUA-SFT-Action, robodojo_v2, or verified HexaShell eval runs) into
the frozen FlashCUA-RUA compact action protocol:

    <state>turn=3; phase=grasp; ok=1; budget=fast</state>
    «goto!0.42,-0.11,0.18,pitch=90,yaw=0 > grip!0 > goto!0.42,-0.11,0.28»

Guarantees:
- 100% deterministic AST-based Python -> FlashCUA «...» decompilation.
- 100% round-trip verification via `flashcua_rua.action_dsl.compile_ril_or_python()` + `ast.parse()`.
- Strictly causal `<state>` header (derived solely from prior observation/tool feedback and
  current turn index — zero future-frame leakage).
- Append-only multi-turn history rewrite (`tools=[]`) matching runtime inference.
- Zero `/dev/shm` writes; outputs `train.jsonl`, `val.jsonl`, and `manifest.json` with SHA-256.
"""

from __future__ import annotations

import argparse
import ast
import builtins
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from flashcua_rua.action_dsl import (
    build_compact_system_prompt,
    compile_ril_or_python,
    count_flashcua_actions,
    extract_flashcua_blocks,
)
from flashcua_rua.config import HarnessConfig, is_dev_shm_path, is_heldout_eval_episode, is_tool_error_output

# Robot method name -> FlashCUA primitive name
_METHOD_TO_PRIMITIVE: Mapping[str, str] = {
    "find": "find",
    "measure": "measure",
    "to_world": "world",
    "look": "look",
    "goto": "goto",
    "gripper": "grip",
    "wait": "wait",
    "home": "home",
    "state": "state",
    "arc": "arc",
    "drive": "drive",
    "camera": "camera",
    "to_pixel": "to_pixel",
    "push_arc": "push_arc",
    "rim_pick": "rim_pick",
}

_DROPPABLE_PRINT_ATTRS = frozenset({"task"})
_SAFE_GUARD_ATTRS = frozenset({"ok", "holding", "width_m", "reached"})

_THING_LINE_RE = re.compile(
    r"Thing#\d+\s+(?:'([^']*)'|\"([^\"]*)\")?[^\n]*?center\s*\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)"
)
_TOP_RE = re.compile(r"\btop\s+([-+]?\d*\.?\d+)")
_BOTTOM_RE = re.compile(r"\b(?:bottom|base)\s+([-+]?\d*\.?\d+)")
_YAW_RE = re.compile(r"\bgrip_yaw\s+([-+]?\d*\.?\d+)")
_SIZE_RE = re.compile(r"\bsize\s+([-+]?\d*\.?\d+)[×x]([-+]?\d*\.?\d+)[×x]([-+]?\d*\.?\d+)")
_WORLD_XYZ_RE = re.compile(
    r"(?:xyz|world|point)\s*[:=]?\s*\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)",
    re.IGNORECASE,
)
_AT_XYZ_RE = re.compile(
    r"(?:grasp point|at)\s*\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)"
)


def _parse_causal_tool_output(tool_text: str) -> dict[str, Any]:
    """Extract strictly causal measured coordinates from preceding tool stdout."""
    things: list[dict[str, Any]] = []
    for line in tool_text.splitlines():
        m = _THING_LINE_RE.search(line)
        if not m:
            continue
        label = (m.group(1) or m.group(2) or "").strip()
        cx, cy, cz = float(m.group(3)), float(m.group(4)), float(m.group(5))
        obj: dict[str, Any] = {"center": (cx, cy, cz), "xyz": (cx, cy, cz), "label": label}
        mt = _TOP_RE.search(line)
        if mt:
            obj["top"] = float(mt.group(1))
        mb = _BOTTOM_RE.search(line)
        if mb:
            obj["bottom"] = float(mb.group(1))
        my = _YAW_RE.search(line)
        if my:
            obj["grip_yaw"] = float(my.group(1))
        ms = _SIZE_RE.search(line)
        if ms:
            obj["size"] = (float(ms.group(1)), float(ms.group(2)), float(ms.group(3)))
        things.append(obj)

    world_pts = [
        (float(m.group(1)), float(m.group(2)), float(m.group(3)))
        for m in _WORLD_XYZ_RE.finditer(tool_text)
    ]
    at_pts = [
        (float(m.group(1)), float(m.group(2)), float(m.group(3)))
        for m in _AT_XYZ_RE.finditer(tool_text)
    ]
    return {"things": things, "world_pts": world_pts, "at_pts": at_pts}


def _unwrap_robot_call_expr(node: ast.AST) -> tuple[ast.Call | None, str | None]:
    """Unwrap `robot.foo(...)`, `robot.foo(...).xyz`, `tuple(robot.foo(...).at)`, `np.array(...)`."""
    rc = _is_robot_call(node)
    if rc is not None:
        return rc, None
    if isinstance(node, ast.Attribute):
        rc2 = _is_robot_call(node.value)
        if rc2 is not None:
            return rc2, node.attr
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        fn_name = ""
        if isinstance(node.func, ast.Name):
            fn_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            fn_name = node.func.attr
        if fn_name in ("tuple", "list", "array"):
            return _unwrap_robot_call_expr(node.args[0])
    return None, None


@dataclass
class DecompileResult:
    ok: bool
    flashcua: str
    reason: str
    primitives: list[str]


def _unparse(node: ast.AST) -> str:
    return ast.unparse(node).strip()


def _is_robot_call(node: ast.AST) -> ast.Call | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "robot"
    ):
        return node
    return None


def _is_print_call(node: ast.AST) -> ast.Call | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
    ):
        return node
    return None


def _is_literal_tuple_or_list(node: ast.AST) -> list[ast.AST] | None:
    if isinstance(node, (ast.Tuple, ast.List)):
        return list(node.elts)
    return None


def _substitute_name(node: ast.AST, var_name: str, replacement: ast.AST) -> ast.AST:
    import copy

    class _Sub(ast.NodeTransformer):
        def visit_Name(self, n: ast.Name) -> ast.AST:
            if n.id == var_name and isinstance(n.ctx, ast.Load):
                return copy.deepcopy(replacement)
            return n

    return _Sub().visit(copy.deepcopy(node))


def _format_grip_arg(arg_node: ast.AST) -> str:
    try:
        val = ast.literal_eval(arg_node)
    except Exception:
        return _unparse(arg_node)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("close", "closed", "grasp"):
            return "0"
        if low in ("open", "opened", "release"):
            return "1"
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if float(val) <= 0.0:
            return "0"
        if float(val) >= 1.0:
            return "1"
    return _unparse(arg_node)


def _format_arm_arg(arg_node: ast.AST) -> str:
    try:
        val = ast.literal_eval(arg_node)
    except Exception:
        return _unparse(arg_node)
    if isinstance(val, str) and val.strip() in ("left", "right"):
        return val.strip()
    return _unparse(arg_node)


def _safe_eval_expr(
    node: ast.AST,
    lit_env: Mapping[str, ast.AST],
    obj_env: Mapping[str, Any] | None = None,
) -> tuple[bool, Any]:
    """Safely evaluate constant arithmetic, causal object attrs, and literal lookups."""
    oenv = obj_env or {}
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.Name):
        if node.id in lit_env:
            return _safe_eval_expr(lit_env[node.id], lit_env, oenv)
        if node.id in oenv:
            return True, oenv[node.id]
        return False, None
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id == "robot" and node.attr == "things" and "__all_things__" in oenv:
            return True, oenv["__all_things__"]
        ok_v, val = _safe_eval_expr(node.value, lit_env, oenv)
        if ok_v and isinstance(val, Mapping) and node.attr in val:
            return True, val[node.attr]
        return False, None
    if isinstance(node, (ast.Tuple, ast.List)):
        vals = []
        for e in node.elts:
            ok, v = _safe_eval_expr(e, lit_env, oenv)
            if not ok:
                return False, None
            vals.append(v)
        return True, (tuple(vals) if isinstance(node, ast.Tuple) else vals)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        ok, v = _safe_eval_expr(node.operand, lit_env, oenv)
        if ok and isinstance(v, (int, float)) and not isinstance(v, bool):
            return True, (+v if isinstance(node.op, ast.UAdd) else -v)
        return False, None
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        ok1, v1 = _safe_eval_expr(node.left, lit_env, oenv)
        ok2, v2 = _safe_eval_expr(node.right, lit_env, oenv)
        if ok1 and ok2:
            if isinstance(node.op, ast.Add) and isinstance(v1, str) and isinstance(v2, str):
                return True, v1 + v2
            if isinstance(v1, (int, float)) and isinstance(v2, (int, float)) and not isinstance(v1, bool) and not isinstance(v2, bool):
                if isinstance(node.op, ast.Add):
                    return True, round(v1 + v2, 6)
                if isinstance(node.op, ast.Sub):
                    return True, round(v1 - v2, 6)
                if isinstance(node.op, ast.Mult):
                    return True, round(v1 * v2, 6)
                if isinstance(node.op, ast.Div) and v2 != 0:
                    return True, round(v1 / v2, 6)
            # Element-wise numeric tuple/vector + or -
            if isinstance(v1, (tuple, list)) and isinstance(v2, (tuple, list)) and len(v1) == len(v2):
                if all(isinstance(x, (int, float)) for x in v1) and all(isinstance(x, (int, float)) for x in v2):
                    if isinstance(node.op, ast.Add):
                        return True, tuple(round(a + b, 6) for a, b in zip(v1, v2))
                    if isinstance(node.op, ast.Sub):
                        return True, tuple(round(a - b, 6) for a, b in zip(v1, v2))
        return False, None
    if isinstance(node, ast.Subscript):
        ok_v, val = _safe_eval_expr(node.value, lit_env, oenv)
        if isinstance(node.slice, ast.Slice):
            ok_lo, lo = _safe_eval_expr(node.slice.lower, lit_env, oenv) if node.slice.lower else (True, None)
            ok_hi, hi = _safe_eval_expr(node.slice.upper, lit_env, oenv) if node.slice.upper else (True, None)
            if ok_v and ok_lo and ok_hi and isinstance(val, (tuple, list)):
                return True, val[lo:hi]
            return False, None
        ok_s, sl = _safe_eval_expr(node.slice, lit_env, oenv)
        if ok_v and ok_s and isinstance(val, (tuple, list)) and isinstance(sl, int) and -len(val) <= sl < len(val):
            return True, val[sl]
        if ok_v and ok_s and isinstance(val, Mapping) and sl in val:
            return True, val[sl]
        return False, None
    if isinstance(node, ast.IfExp):
        ok_t, tv = _safe_eval_expr(node.test, lit_env, oenv)
        if ok_t:
            return _safe_eval_expr(node.body if tv else node.orelse, lit_env, oenv)
        return False, None
    if isinstance(node, ast.Call) and not node.keywords:
        fn_name = ""
        if isinstance(node.func, ast.Name):
            fn_name = node.func.id
        elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in ("np", "math"):
            fn_name = node.func.attr
        if fn_name in ("tuple", "list", "array") and len(node.args) == 1:
            ok1, v1 = _safe_eval_expr(node.args[0], lit_env, oenv)
            if ok1 and isinstance(v1, (tuple, list)):
                return True, (tuple(v1) if fn_name in ("tuple", "array") else list(v1))
        if fn_name in ("abs", "float", "int", "radians", "degrees", "sin", "cos") and len(node.args) == 1:
            import math as _math
            ok1, v1 = _safe_eval_expr(node.args[0], lit_env, oenv)
            if ok1 and isinstance(v1, (int, float)) and not isinstance(v1, bool):
                if fn_name == "abs":
                    return True, round(abs(v1), 6)
                if fn_name == "float":
                    return True, float(v1)
                if fn_name == "int":
                    return True, int(v1)
                if fn_name == "radians":
                    return True, round(_math.radians(v1), 6)
                if fn_name == "degrees":
                    return True, round(_math.degrees(v1), 6)
                if fn_name == "sin":
                    return True, round(_math.sin(v1), 6)
                if fn_name == "cos":
                    return True, round(_math.cos(v1), 6)
        if fn_name == "round" and len(node.args) in (1, 2):
            ok1, v1 = _safe_eval_expr(node.args[0], lit_env, oenv)
            if ok1 and isinstance(v1, (int, float)) and not isinstance(v1, bool):
                if len(node.args) == 2:
                    ok2, v2 = _safe_eval_expr(node.args[1], lit_env, oenv)
                    if ok2 and isinstance(v2, int):
                        return True, round(v1, v2)
                else:
                    return True, round(v1)
        if fn_name == "len" and len(node.args) == 1:
            ok1, v1 = _safe_eval_expr(node.args[0], lit_env, oenv)
            if ok1 and isinstance(v1, (tuple, list, str, Mapping)):
                return True, len(v1)
        if fn_name in ("min", "max"):
            if len(node.args) == 1 and isinstance(node.args[0], ast.GeneratorExp) and len(node.args[0].generators) == 1:
                gen = node.args[0].generators[0]
                if isinstance(gen.target, ast.Name) and not gen.ifs:
                    ok_it, it_val = _safe_eval_expr(gen.iter, lit_env, oenv)
                    if ok_it and isinstance(it_val, (tuple, list)) and it_val:
                        vals = []
                        for elem in it_val:
                            sub_oenv = dict(oenv)
                            sub_oenv[gen.target.id] = elem
                            ok_e, ev = _safe_eval_expr(node.args[0].elt, lit_env, sub_oenv)
                            if not ok_e or not isinstance(ev, (int, float)):
                                vals = []
                                break
                            vals.append(ev)
                        if vals:
                            return True, (min(vals) if fn_name == "min" else max(vals))
            elif len(node.args) >= 1:
                vals = []
                for a in node.args:
                    oka, va = _safe_eval_expr(a, lit_env, oenv)
                    if not oka:
                        vals = []
                        break
                    vals.append(va)
                if len(vals) == 1 and isinstance(vals[0], (tuple, list)) and vals[0]:
                    vals = list(vals[0])
                if vals and all(isinstance(x, (int, float)) for x in vals):
                    return True, (min(vals) if fn_name == "min" else max(vals))
    return False, None


def _is_scalar_or_seq(val: Any) -> bool:
    if isinstance(val, (int, float, str, bool)) or val is None:
        return True
    if isinstance(val, (tuple, list)):
        return all(_is_scalar_or_seq(v) for v in val)
    return False


def _value_to_ast(val: Any) -> ast.AST:
    if isinstance(val, tuple):
        return ast.Tuple(elts=[_value_to_ast(v) for v in val], ctx=ast.Load())
    if isinstance(val, list):
        return ast.List(elts=[_value_to_ast(v) for v in val], ctx=ast.Load())
    return ast.Constant(value=val)


def _format_robot_call(
    call: ast.Call,
    *,
    dual_arm: bool,
    var_env: Mapping[str, ast.AST],
    symbolic_target_env: Mapping[str, ast.AST] | None = None,
    obj_env: Mapping[str, Any] | None = None,
) -> tuple[str | None, str | None, str]:
    """Convert a single `robot.<method>(...)` AST call into FlashCUA primitive syntax.

    Returns ``(primitive_text, primitive_name, err_reason)``.
    """
    assert isinstance(call.func, ast.Attribute)
    method = call.func.attr

    if method == "both":
        # Expand robot.both(left=..., right=..., shared...) -> goto!left,... | goto!right,...
        kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
        if "left" not in kw_map or "right" not in kw_map:
            return None, None, "both_missing_arm"
        shared = [
            f"{kw.arg}={_format_grip_arg(kw.value) if kw.arg == 'grip' else _unparse(kw.value)}"
            for kw in call.keywords
            if kw.arg not in ("left", "right", None)
        ]
        left_elts = _is_literal_tuple_or_list(kw_map["left"])
        right_elts = _is_literal_tuple_or_list(kw_map["right"])
        left_tgt = ",".join(_unparse(e) for e in left_elts) if (left_elts and len(left_elts) == 3) else _unparse(kw_map["left"])
        right_tgt = ",".join(_unparse(e) for e in right_elts) if (right_elts and len(right_elts) == 3) else _unparse(kw_map["right"])
        l_str = ",".join([f"left,{left_tgt}", *shared])
        r_str = ",".join([f"right,{right_tgt}", *shared])
        return f"goto!{l_str} | goto!{r_str}", "both", ""

    if method not in _METHOD_TO_PRIMITIVE:
        return None, None, f"unsupported_method:{method}"

    prim = _METHOD_TO_PRIMITIVE[method]

    # Reject *args / **kwargs
    if any(isinstance(a, ast.Starred) for a in call.args) or any(kw.arg is None for kw in call.keywords):
        return None, None, f"starred_args:{method}"

    sym_env = symbolic_target_env or {}

    def _resolve_expr(expr: ast.AST, *, allow_sym: bool = False) -> ast.AST:
        ok, val = _safe_eval_expr(expr, var_env, obj_env)
        if ok and _is_scalar_or_seq(val):
            return _value_to_ast(val)
        if allow_sym:
            if isinstance(expr, ast.Name) and expr.id in sym_env:
                return sym_env[expr.id]
            if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name) and expr.value.id in sym_env:
                return sym_env[expr.value.id]
            if ok and isinstance(val, Mapping) and val.get("label"):
                lbl = str(val["label"])
                m_at = re.fullmatch(r"at\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", lbl)
                if m_at:
                    return _value_to_ast(("head", (int(m_at.group(1)), int(m_at.group(2)))))
                return ast.Constant(value=lbl)
        return expr

    args = [_resolve_expr(a, allow_sym=(prim == "measure")) for a in call.args]
    kws: list[tuple[str, ast.AST]] = []
    for kw in call.keywords:
        if kw.arg is None:
            continue
        # For robot.look(..., masks=var, marks=var), drop unbound visual overlay kwargs so observation is preserved.
        resolved_v = _resolve_expr(kw.value, allow_sym=False)
        if prim == "look" and kw.arg in ("masks", "marks"):
            if any(isinstance(sub, ast.Name) and sub.id not in ("True", "False", "None") for sub in ast.walk(resolved_v)):
                continue
        kws.append((kw.arg, resolved_v))

    # Reject unresolved dynamic Python variable names in arguments (cannot round-trip without bindings)
    def _has_unbound_names(expr: ast.AST) -> bool:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Name) and sub.id not in ("True", "False", "None"):
                return True
        return False

    for a in args:
        if _has_unbound_names(a):
            return None, None, f"unbound_var_in_{method}:{_unparse(a)}"
    for k, v in kws:
        if _has_unbound_names(v):
            return None, None, f"unbound_var_in_{method}:{k}={_unparse(v)}"

    if prim == "state":
        return "state!", "state", ""

    if prim == "wait":
        parts = [_unparse(a) for a in args] + [f"{k}={_unparse(v)}" for k, v in kws]
        return f"wait!{','.join(parts)}", "wait", ""

    if prim == "home":
        parts = [_format_arm_arg(a) for a in args] + [
            f"{k}={_format_arm_arg(v) if k == 'arm' else _unparse(v)}" for k, v in kws
        ]
        return f"home!{','.join(parts)}", "home", ""

    if prim == "find":
        parts = [_unparse(a) for a in args] + [f"{k}={_unparse(v)}" for k, v in kws]
        return f"find!{','.join(parts)}", "find", ""

    if prim == "measure":
        # Flatten robot.measure(('head', (462, 260))) -> measure!"head",462,260
        if len(args) == 1 and not kws:
            tup = _is_literal_tuple_or_list(args[0])
            if tup and len(tup) == 2:
                uv = _is_literal_tuple_or_list(tup[1])
                if uv and len(uv) == 2:
                    return f"measure!{_unparse(tup[0])},{_unparse(uv[0])},{_unparse(uv[1])}", "measure", ""
                return f"measure!{_unparse(tup[0])},{_unparse(tup[1])}", "measure", ""
        parts = [_unparse(a) for a in args] + [f"{k}={_unparse(v)}" for k, v in kws]
        return f"measure!{','.join(parts)}", "measure", ""

    if prim == "world":
        # Flatten robot.to_world('head', (129, 207), z=0.815) -> world!"head",129,207,z=0.815
        kw_strs = [f"{k}={_unparse(v)}" for k, v in kws]
        if len(args) == 2:
            uv = _is_literal_tuple_or_list(args[1])
            if uv and len(uv) == 2:
                parts = [_unparse(args[0]), _unparse(uv[0]), _unparse(uv[1]), *kw_strs]
                return f"world!{','.join(parts)}", "world", ""
        parts = [_unparse(a) for a in args] + kw_strs
        return f"world!{','.join(parts)}", "world", ""

    if prim == "look":
        parts = [_unparse(a) for a in args] + [f"{k}={_unparse(v)}" for k, v in kws]
        return f"look!{','.join(parts)}", "look", ""

    if prim == "grip":
        kw_strs = [
            f"{k}={_format_arm_arg(v) if k == 'arm' else (_format_grip_arg(v) if k in ('opening','open','width') else _unparse(v))}"
            for k, v in kws
        ]
        if dual_arm and len(args) >= 2:
            parts = [_format_arm_arg(args[0]), _format_grip_arg(args[1]), *(_unparse(a) for a in args[2:]), *kw_strs]
        elif dual_arm and len(args) == 1 and any(k == "arm" for k, _ in kws):
            parts = [_format_grip_arg(args[0]), *kw_strs]
        elif not dual_arm and len(args) == 1:
            parts = [_format_grip_arg(args[0]), *kw_strs]
        else:
            parts = [_unparse(a) for a in args] + kw_strs
        return f"grip!{','.join(parts)}", "grip", ""

    if prim == "goto":
        kw_strs = [
            f"{k}={_format_arm_arg(v) if k == 'arm' else (_format_grip_arg(v) if k == 'grip' else _unparse(v))}"
            for k, v in kws
        ]
        if dual_arm and args:
            arm_str = _format_arm_arg(args[0])
            rest = args[1:]
            if len(rest) == 1:
                xyz = _is_literal_tuple_or_list(rest[0])
                if xyz and len(xyz) == 3:
                    parts = [arm_str, _unparse(xyz[0]), _unparse(xyz[1]), _unparse(xyz[2]), *kw_strs]
                    return f"goto!{','.join(parts)}", "goto", ""
            parts = [arm_str, *(_unparse(a) for a in rest), *kw_strs]
            return f"goto!{','.join(parts)}", "goto", ""
        if not dual_arm and len(args) == 1:
            xyz = _is_literal_tuple_or_list(args[0])
            if xyz and len(xyz) == 3:
                parts = [_unparse(xyz[0]), _unparse(xyz[1]), _unparse(xyz[2]), *kw_strs]
                return f"goto!{','.join(parts)}", "goto", ""
        parts = [_unparse(a) for a in args] + kw_strs
        return f"goto!{','.join(parts)}", "goto", ""

    parts = [_unparse(a) for a in args] + [
        f"{k}={_format_grip_arg(v) if k == 'grip' else _unparse(v)}" for k, v in kws
    ]
    return f"{prim}!{','.join(parts)}", prim, ""


def decompile_python_to_flashcua(
    code: str,
    *,
    dual_arm: bool,
    verify_roundtrip: bool = True,
    episode_lit_env: dict[str, ast.AST] | None = None,
    episode_sym_env: dict[str, ast.AST] | None = None,
    episode_obj_env: dict[str, Any] | None = None,
    pending_bindings: list[tuple[str, str, int]] | None = None,
) -> DecompileResult:
    """Deterministically decompile HexaShell Python code into FlashCUA «...» syntax."""
    src = (code or "").strip()
    if not src:
        return DecompileResult(False, "", "empty_code", [])
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return DecompileResult(False, "", f"syntax_error:{exc.msg}", [])

    steps: list[str] = []
    prims: list[str] = []
    # Persist literal, symbolic target & causal object bindings across turns in the same episode.
    lit_env: dict[str, ast.AST] = episode_lit_env if episode_lit_env is not None else {}
    sym_env: dict[str, ast.AST] = episode_sym_env if episode_sym_env is not None else {}
    obj_env: dict[str, Any] = episode_obj_env if episode_obj_env is not None else {}
    pbind: list[tuple[str, str, int]] = pending_bindings if pending_bindings is not None else []
    guarded_vars: set[str] = set()

    def _record_sym_target(var_name: str, rc: ast.Call) -> None:
        assert isinstance(rc.func, ast.Attribute)
        m = rc.func.attr
        if m == "find":
            if len(rc.args) >= 2:
                ok, qv = _safe_eval_expr(rc.args[1], lit_env, obj_env)
                if ok and isinstance(qv, str):
                    sym_env[var_name] = ast.Constant(value=qv)
            else:
                for kw in rc.keywords:
                    if kw.arg in ("query", "text"):
                        ok, qv = _safe_eval_expr(kw.value, lit_env, obj_env)
                        if ok and isinstance(qv, str):
                            sym_env[var_name] = ast.Constant(value=qv)
                    elif kw.arg == "at" and rc.args:
                        okc, cv = _safe_eval_expr(rc.args[0], lit_env, obj_env)
                        oku, uv = _safe_eval_expr(kw.value, lit_env, obj_env)
                        if okc and oku:
                            sym_env[var_name] = _value_to_ast((cv, uv))
                    elif kw.arg == "box" and rc.args:
                        okc, cv = _safe_eval_expr(rc.args[0], lit_env, obj_env)
                        okb, bv = _safe_eval_expr(kw.value, lit_env, obj_env)
                        if okc and okb and isinstance(bv, (tuple, list)) and len(bv) == 4:
                            cx = int(round((bv[0] + bv[2]) / 2))
                            cy = int(round((bv[1] + bv[3]) / 2))
                            sym_env[var_name] = _value_to_ast((cv, (cx, cy)))
        elif m == "measure" and rc.args:
            ok, mv = _safe_eval_expr(rc.args[0], lit_env, obj_env)
            if ok and _is_scalar_or_seq(mv):
                sym_env[var_name] = _value_to_ast(mv)
            elif isinstance(rc.args[0], ast.Name) and rc.args[0].id in sym_env:
                sym_env[var_name] = sym_env[rc.args[0].id]

    def _record_pending(var_name: str, rc: ast.Call, count: int = 1) -> None:
        assert isinstance(rc.func, ast.Attribute)
        m = rc.func.attr
        if m == "measure":
            pbind.append(("thing" if count == 1 else "things", var_name, count))
        elif m == "to_world":
            pbind.append(("world" if count == 1 else "worlds", var_name, count))
        elif m == "state":
            pbind.append(("state_at", var_name, 1))

    def _is_safe_guard_expr(node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in guarded_vars or node.id in ("True", "False", "None")
        if isinstance(node, ast.Attribute):
            return _is_safe_guard_expr(node.value)
        if isinstance(node, ast.Subscript):
            return _is_safe_guard_expr(node.value)
        if isinstance(node, ast.BinOp):
            return _is_safe_guard_expr(node.left) or _is_safe_guard_expr(node.right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("abs", "len", "round", "float", "int"):
            return all(_is_safe_guard_expr(a) or isinstance(a, ast.Constant) or _safe_eval_expr(a, lit_env, obj_env)[0] for a in node.args)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.UAdd, ast.USub)):
            return _is_safe_guard_expr(node.operand)
        if isinstance(node, ast.BoolOp):
            return all(_is_safe_guard_expr(v) for v in node.values)
        if isinstance(node, ast.Compare):
            parts = [node.left, *node.comparators]
            has_g = any(_is_safe_guard_expr(p) for p in parts)
            all_safe = all(
                _is_safe_guard_expr(p) or isinstance(p, ast.Constant) or _safe_eval_expr(p, lit_env, obj_env)[0]
                for p in parts
            )
            return has_g and all_safe
        return False

    def _process_stmts(stmt_list: Sequence[ast.stmt]) -> str | None:
        for stmt in stmt_list:
            if isinstance(stmt, ast.Pass):
                continue
            if isinstance(stmt, ast.Expr):
                rc, _ = _unwrap_robot_call_expr(stmt.value)
                if rc is not None:
                    s_txt, p_name, err = _format_robot_call(rc, dual_arm=dual_arm, var_env=lit_env, symbolic_target_env=sym_env, obj_env=obj_env)
                    if err:
                        return err
                    assert s_txt is not None and p_name is not None
                    steps.append(s_txt)
                    prims.append(p_name)
                    continue
                pc = _is_print_call(stmt.value)
                if pc is not None:
                    if not pc.args:
                        continue
                    robot_calls_in_print = [
                        _unwrap_robot_call_expr(a)[0] for a in pc.args
                    ]
                    robot_calls_in_print = [r for r in robot_calls_in_print if r is not None]
                    if robot_calls_in_print:
                        for rc_inner in robot_calls_in_print:
                            s_txt, p_name, err = _format_robot_call(rc_inner, dual_arm=dual_arm, var_env=lit_env, symbolic_target_env=sym_env, obj_env=obj_env)
                            if err:
                                return err
                            assert s_txt is not None and p_name is not None
                            steps.append(s_txt)
                            prims.append(p_name)
                        continue
                    # Purely informational print(...) with no robot calls
                    continue
                if (
                    isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Attribute)
                    and stmt.value.func.attr in ("append", "extend", "sort", "reverse")
                    and not any(_unwrap_robot_call_expr(a)[0] for a in stmt.value.args)
                ):
                    continue
                return f"unsupported_expr:{_unparse(stmt)}"

            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Tuple):
                ok_lit, lit_val = _safe_eval_expr(stmt.value, lit_env, obj_env)
                if ok_lit and isinstance(lit_val, (tuple, list)) and len(lit_val) == len(stmt.targets[0].elts):
                    if all(isinstance(e, ast.Name) for e in stmt.targets[0].elts):
                        for e, v in zip(stmt.targets[0].elts, lit_val):
                            name_id = e.id  # type: ignore[union-attr]
                            if name_id == "_":
                                continue
                            if _is_scalar_or_seq(v):
                                lit_env[name_id] = _value_to_ast(v)
                            else:
                                obj_env[name_id] = v
                        continue
                return f"complex_tuple_assign:{_unparse(stmt)}"

            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Subscript):
                rc, _ = _unwrap_robot_call_expr(stmt.value)
                if rc is not None:
                    s_txt, p_name, err = _format_robot_call(rc, dual_arm=dual_arm, var_env=lit_env, symbolic_target_env=sym_env, obj_env=obj_env)
                    if err:
                        return err
                    assert s_txt is not None and p_name is not None
                    steps.append(s_txt)
                    prims.append(p_name)
                    continue
                return f"complex_sub_assign:{_unparse(stmt)}"

            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                t_name = stmt.targets[0].id
                val_node = stmt.value
                if isinstance(val_node, ast.IfExp):
                    ok_t, tv = _safe_eval_expr(val_node.test, lit_env, obj_env)
                    if ok_t:
                        val_node = val_node.body if tv else val_node.orelse
                rc, _ = _unwrap_robot_call_expr(val_node)
                if rc is not None:
                    s_txt, p_name, err = _format_robot_call(rc, dual_arm=dual_arm, var_env=lit_env, symbolic_target_env=sym_env, obj_env=obj_env)
                    if err:
                        return err
                    assert s_txt is not None and p_name is not None
                    steps.append(s_txt)
                    prims.append(p_name)
                    guarded_vars.add(t_name)
                    _record_sym_target(t_name, rc)
                    _record_pending(t_name, rc, 1)
                    lit_env.pop(t_name, None)
                    continue
                # List comprehension calling robot.* (including tuple(robot.to_world(...).xyz))
                if isinstance(val_node, ast.ListComp) and len(val_node.generators) == 1:
                    gen = val_node.generators[0]
                    elt_rc, _ = _unwrap_robot_call_expr(val_node.elt)
                    if isinstance(gen.target, ast.Name) and not gen.ifs and elt_rc is not None:
                        ok_it, it_val = _safe_eval_expr(gen.iter, lit_env, obj_env)
                        if ok_it and isinstance(it_val, (tuple, list)) and 1 <= len(it_val) <= 10:
                            for elem in it_val:
                                sub_rc = _substitute_name(elt_rc, gen.target.id, _value_to_ast(elem))
                                rc_inner = _is_robot_call(sub_rc)
                                assert rc_inner is not None
                                s_txt, p_name, err = _format_robot_call(rc_inner, dual_arm=dual_arm, var_env=lit_env, symbolic_target_env=sym_env, obj_env=obj_env)
                                if err:
                                    return err
                                assert s_txt is not None and p_name is not None
                                steps.append(s_txt)
                                prims.append(p_name)
                            guarded_vars.add(t_name)
                            _record_pending(t_name, elt_rc, len(it_val))
                            continue
                        # Symbolic iterator (e.g. `ms` or `ms[:3]`)
                        sym_iter_name: str | None = None
                        if isinstance(gen.iter, ast.Name) and gen.iter.id in sym_env:
                            sym_iter_name = gen.iter.id
                        elif isinstance(gen.iter, ast.Subscript) and isinstance(gen.iter.value, ast.Name) and gen.iter.value.id in sym_env:
                            sym_iter_name = gen.iter.value.id
                        if sym_iter_name is not None:
                            sub_rc = _substitute_name(elt_rc, gen.target.id, sym_env[sym_iter_name])
                            rc_inner = _is_robot_call(sub_rc)
                            assert rc_inner is not None
                            s_txt, p_name, err = _format_robot_call(rc_inner, dual_arm=dual_arm, var_env=lit_env, symbolic_target_env=sym_env, obj_env=obj_env)
                            if err:
                                return err
                            assert s_txt is not None and p_name is not None
                            steps.append(s_txt)
                            prims.append(p_name)
                            sym_env[t_name] = sym_env[sym_iter_name]
                            guarded_vars.add(t_name)
                            _record_pending(t_name, elt_rc, 0)  # 0 = all Things from next tool output
                            continue
                ok_lit, lit_val = _safe_eval_expr(val_node, lit_env, obj_env)
                if ok_lit:
                    if _is_scalar_or_seq(lit_val):
                        lit_env[t_name] = _value_to_ast(lit_val)
                    else:
                        obj_env[t_name] = lit_val
                    continue
                if isinstance(val_node, ast.Dict) and not val_node.keys:
                    continue
                return f"complex_assign:{_unparse(stmt)}"

            if isinstance(stmt, ast.If):
                if stmt.orelse:
                    return "if_with_else"
                if not _is_safe_guard_expr(stmt.test):
                    return f"complex_if:{_unparse(stmt.test)}"
                err = _process_stmts(stmt.body)
                if err:
                    return err
                continue

            if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Tuple) and not stmt.orelse:
                # Tuple-unpacked literal loop (e.g. `for name, xy in [('a',(1,2)), ...]`) or `enumerate(...)`
                it_node = stmt.iter
                is_enum = (
                    isinstance(it_node, ast.Call)
                    and isinstance(it_node.func, ast.Name)
                    and it_node.func.id == "enumerate"
                    and len(it_node.args) == 1
                )
                ok_it, raw_it = _safe_eval_expr(it_node.args[0] if is_enum else it_node, lit_env, obj_env)
                if ok_it and isinstance(raw_it, (tuple, list)) and 1 <= len(raw_it) <= 10:
                    seq = list(enumerate(raw_it)) if is_enum else list(raw_it)
                    if all(isinstance(e, ast.Name) for e in stmt.target.elts):
                        t_names = [e.id for e in stmt.target.elts]  # type: ignore[union-attr]
                        prev_l = {n: lit_env.get(n) for n in t_names}
                        prev_o = {n: obj_env.get(n) for n in t_names}
                        for row in seq:
                            if not isinstance(row, (tuple, list)) or len(row) != len(t_names):
                                return "tuple_for_len_mismatch"
                            unrolled = list(stmt.body)
                            for n, v in zip(t_names, row):
                                if n == "_":
                                    continue
                                if _is_scalar_or_seq(v):
                                    v_ast = _value_to_ast(v)
                                    lit_env[n] = v_ast
                                    unrolled = [_substitute_name(b, n, v_ast) for b in unrolled]  # type: ignore[misc]
                                else:
                                    obj_env[n] = v
                            err = _process_stmts(unrolled)  # type: ignore[arg-type]
                            if err:
                                return err
                        for n in t_names:
                            if prev_l[n] is None:
                                lit_env.pop(n, None)
                            else:
                                lit_env[n] = prev_l[n]  # type: ignore[assignment]
                            if prev_o[n] is None:
                                obj_env.pop(n, None)
                            else:
                                obj_env[n] = prev_o[n]
                        continue
                # Pure print-only tuple loop
                if all(
                    isinstance(b, ast.Expr)
                    and _is_print_call(b.value) is not None
                    and not any(_unwrap_robot_call_expr(a)[0] for a in b.value.args)  # type: ignore[union-attr]
                    for b in stmt.body
                ):
                    continue
                return "non_literal_tuple_for"

            if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name) and not stmt.orelse:
                if all(
                    isinstance(b, ast.Expr)
                    and _is_print_call(b.value) is not None
                    and not any(_unwrap_robot_call_expr(a)[0] for a in b.value.args)  # type: ignore[union-attr]
                    for b in stmt.body
                ):
                    continue
                ok_it, it_val = _safe_eval_expr(stmt.iter, lit_env, obj_env)
                if ok_it and isinstance(it_val, (tuple, list)) and 1 <= len(it_val) <= 10:
                    loop_var = stmt.target.id
                    prev_lit = lit_env.get(loop_var)
                    prev_obj = obj_env.get(loop_var)
                    for elem in it_val:
                        if _is_scalar_or_seq(elem):
                            elt_ast = _value_to_ast(elem)
                            lit_env[loop_var] = elt_ast
                            unrolled_body = [_substitute_name(b, loop_var, elt_ast) for b in stmt.body]
                        else:
                            obj_env[loop_var] = elem
                            unrolled_body = list(stmt.body)
                        err = _process_stmts(unrolled_body)  # type: ignore[arg-type]
                        if err:
                            return err
                    if prev_lit is None:
                        lit_env.pop(loop_var, None)
                    else:
                        lit_env[loop_var] = prev_lit
                    if prev_obj is None:
                        obj_env.pop(loop_var, None)
                    else:
                        obj_env[loop_var] = prev_obj
                    continue
                # Loop over symbolic find! result OR slice (e.g. `for m in rms[:1]:`)
                sym_iter_name = None
                if isinstance(stmt.iter, ast.Name) and stmt.iter.id in sym_env:
                    sym_iter_name = stmt.iter.id
                elif isinstance(stmt.iter, ast.Subscript) and isinstance(stmt.iter.value, ast.Name) and stmt.iter.value.id in sym_env:
                    sym_iter_name = stmt.iter.value.id
                if sym_iter_name is not None:
                    unrolled_body = [_substitute_name(b, stmt.target.id, sym_env[sym_iter_name]) for b in stmt.body]
                    err = _process_stmts(unrolled_body)  # type: ignore[arg-type]
                    if err:
                        return err
                    continue
                return "non_literal_for"

            return f"unsupported_stmt:{type(stmt).__name__}"
        return None

    err = _process_stmts(tree.body)
    if err:
        return DecompileResult(False, "", err, prims)
    if not steps:
        return DecompileResult(False, "", "no_robot_calls", [])

    # Join sequential steps with ` > ` inside a single `«...»` block (or separate `«...»` if `|` is present with other steps).
    if any(" | " in s for s in steps) and len(steps) > 1:
        flashcua = "\n".join(f"«{s}»" for s in steps)
    else:
        flashcua = f"«{' > '.join(steps)}»"

    if verify_roundtrip:
        try:
            blocks = extract_flashcua_blocks(flashcua)
            if not blocks:
                return DecompileResult(False, flashcua, "roundtrip_no_blocks", prims)
            compiled = compile_ril_or_python(flashcua, dual_arm=dual_arm)
            ast.parse(compiled)
            if count_flashcua_actions(flashcua, dual_arm=dual_arm) < len(steps):
                return DecompileResult(False, flashcua, "roundtrip_count_mismatch", prims)
        except Exception as exc:
            return DecompileResult(False, flashcua, f"roundtrip_compile_err:{exc}", prims)

    return DecompileResult(True, flashcua, "ok", prims)


_HOLD_TRUE_RE = re.compile(r"(?:\(holding\)|holding\s*[:=]\s*True|closed\s+on\s+something)", re.IGNORECASE)
_HOLD_CLEAR_RE = re.compile(
    r"(?:\b(?:opened|open\b|empty|nothing|not\s+holding|closed\s+empty|released|dropped)\b|holding\s*[:=]\s*False)",
    re.IGNORECASE,
)


def update_causal_holding_state(
    hold_l: int,
    hold_r: int,
    tool_text: str,
    *,
    dual_arm: bool,
) -> tuple[int, int]:
    """Causally update persistent gripper holding state from tool execution feedback lines."""
    if not tool_text:
        return hold_l, hold_r
    for raw_line in tool_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()
        is_grip_or_state = (
            low.startswith("grip")
            or low.startswith("state")
            or low.startswith("left:")
            or low.startswith("right:")
            or "dropped" in low
            or "holding=" in low
            or "holding:" in low
            or "(holding)" in low
        )
        if not is_grip_or_state:
            continue
        is_hold_true = bool(_HOLD_TRUE_RE.search(line))
        is_hold_clear = (not is_hold_true) and bool(_HOLD_CLEAR_RE.search(line))
        if not dual_arm:
            if is_hold_true:
                hold_l = 1
            elif is_hold_clear:
                hold_l = 0
            continue
        mentions_left = bool(re.search(r"\bleft\b", low))
        mentions_right = bool(re.search(r"\bright\b", low))
        if mentions_left and not mentions_right:
            if is_hold_true:
                hold_l = 1
            elif is_hold_clear:
                hold_l = 0
        elif mentions_right and not mentions_left:
            if is_hold_true:
                hold_r = 1
            elif is_hold_clear:
                hold_r = 0
        elif mentions_left and mentions_right:
            # Split per-arm clauses if both appear on one state line
            for part in re.split(r"[;|]", line):
                pl = part.lower()
                if "left" in pl:
                    if _HOLD_TRUE_RE.search(part):
                        hold_l = 1
                    elif _HOLD_CLEAR_RE.search(part):
                        hold_l = 0
                if "right" in pl:
                    if _HOLD_TRUE_RE.search(part):
                        hold_r = 1
                    elif _HOLD_CLEAR_RE.search(part):
                        hold_r = 0
        else:
            if "dropped" in low:
                hold_l, hold_r = 0, 0
    return hold_l, hold_r


def build_causal_state_header(
    *,
    turn_idx: int,
    prev_tool_output: str,
    prims: Sequence[str],
    dual_arm: bool = False,
    hold_l: int = 0,
    hold_r: int = 0,
) -> str:
    """Build a strictly causal compact `<state>` header with zero future leakage.

    Derived ONLY from turn_idx, cumulative causal holding state, prior tool execution feedback,
    and current turn's action class.
    """
    had_err = is_tool_error_output(prev_tool_output)
    ok_flag = 0 if had_err else 1
    any_holding = bool(hold_l or hold_r)
    hold_str = f"{hold_l},{hold_r}" if dual_arm else f"{hold_l}"
    prim_set = set(prims)
    if had_err:
        phase = "recover"
        budget = "deep"
    elif "finish" in prim_set or "done" in prim_set:
        phase = "done"
        budget = "fast"
    elif "grip" in prim_set:
        phase = "grasp" if not any_holding else "release"
        budget = "fast"
    elif "goto" in prim_set or "both" in prim_set or "home" in prim_set or "drive" in prim_set:
        phase = "move"
        budget = "fast"
    elif "wait" in prim_set:
        phase = "wait"
        budget = "fast"
    elif turn_idx == 0:
        phase = "init"
        budget = "normal"
    else:
        phase = "inspect"
        budget = "fast"
    return f"<state>t={turn_idx}; phase={phase}; hold={hold_str}; ok={ok_flag}; budget={budget}</state>"


def _extract_assistant_code(msg: Mapping[str, Any]) -> tuple[str | None, bool, str]:
    """Extract Python code or finish call from an OpenAI-style assistant message."""
    tcs = msg.get("tool_calls") or []
    if not tcs:
        content = str(msg.get("content") or "").strip()
        if content and extract_flashcua_blocks(content):
            return content, False, "already_flashcua"
        return None, False, "no_tool_calls"
    if len(tcs) != 1:
        return None, False, f"multi_tool_calls:{len(tcs)}"
    fn = tcs[0].get("function") or {}
    name = str(fn.get("name") or "")
    raw_args = fn.get("arguments", {})
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except Exception:
            return None, False, "bad_tool_args_json"
    elif isinstance(raw_args, Mapping):
        args = dict(raw_args)
    else:
        return None, False, "bad_tool_args_type"
    if name == "finish":
        ok_v = bool(args.get("success", args.get("ok", True)))
        summary = str(args.get("summary", args.get("message", "")))
        return f"«finish!{ok_v!r},{summary!r}»", True, "finish"
    if name != "python":
        return None, False, f"unsupported_tool:{name}"
    code = args.get("code")
    if not isinstance(code, str) or not code.strip():
        return None, False, "empty_python_code"
    return code, False, "python"


_KERNEL_AND_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins)) | frozenset(
    {
        "robot", "left_robot", "right_robot", "np", "numpy", "math", "cv2", "time",
        "json", "re", "os", "sys", "PIL", "Image", "collections", "itertools",
        "functools", "scipy", "overlay", "View", "True", "False", "None",
    }
)


def _ast_defined_and_free_names(code: str) -> tuple[set[str], set[str]]:
    """Return ``(top_level_defined_names, free_loaded_names)`` for a Python snippet."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set(), set()

    defined: set[str] = set()
    loaded: set[str] = set()
    local_scoped: set[str] = set()

    def _collect_targets(node: ast.AST, out: set[str]) -> None:
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                _collect_targets(elt, out)
        elif isinstance(node, ast.Starred):
            _collect_targets(node.value, out)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                _collect_targets(tgt, defined)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            _collect_targets(node.target, defined)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            _collect_targets(node.target, defined)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _collect_targets(item.optional_vars, defined)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                    local_scoped.add(a.arg)
                if node.args.vararg:
                    local_scoped.add(node.args.vararg.arg)
                if node.args.kwarg:
                    local_scoped.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Lambda):
            for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                local_scoped.add(a.arg)
        elif isinstance(node, ast.comprehension):
            _collect_targets(node.target, local_scoped)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            local_scoped.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    defined.add(alias.asname or alias.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loaded.add(node.id)

    free = loaded - defined - local_scoped - _KERNEL_AND_BUILTIN_NAMES
    return defined, free


def _has_invalid_find_signature(code: str) -> bool:
    """Detect malformed ``robot.find(cam, query, at=...)`` / ``box=...`` conflicts."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "find"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ("robot", "left_robot", "right_robot")
        ):
            kw_names = {kw.arg for kw in node.keywords if kw.arg}
            has_loc = ("at" in kw_names) or ("box" in kw_names)
            if has_loc and (len(node.args) >= 2 or "query" in kw_names or "text" in kw_names):
                return True
    return False


def _wrap_hybrid_py_escape(code: str, *, dual_arm: bool) -> tuple[str | None, list[str], str]:
    """Losslessly wrap complex Python (branching/math/recovery) in «py!...» and round-trip verify."""
    cleaned = (code or "").strip()
    if not cleaned:
        return None, [], "empty_code"
    try:
        ast.parse(cleaned)
    except SyntaxError as exc:
        return None, [], f"py_syntax_err:{exc.msg}"
    if _has_invalid_find_signature(cleaned):
        return None, [], "invalid_find_sig"
    if "»" in cleaned:
        # Rare guillemet inside comment/string: sanitize to ASCII `>>` and re-parse
        sanitized = cleaned.replace("»", ">>")
        try:
            ast.parse(sanitized)
            cleaned = sanitized
        except SyntaxError:
            return None, [], "guillemet_in_code"
    fc_text = f"«py!\n{cleaned}\n»"
    try:
        compiled = compile_ril_or_python(fc_text, dual_arm=dual_arm)
        ast.parse(compiled)
    except Exception as exc:
        return None, [], f"py_escape_roundtrip_err:{exc}"
    # Infer coarse action class for causal <state> header without future leakage
    prims = ["py"]
    low = cleaned.lower()
    if "robot.gripper(" in low:
        prims.append("grip")
    elif "robot.goto(" in low or "robot.both(" in low or "robot.arc(" in low or "robot.drive(" in low or "robot.push_arc(" in low or "robot.rim_pick(" in low:
        prims.append("goto")
    elif "robot.wait(" in low:
        prims.append("wait")
    return fc_text, prims, ""


def convert_record(
    record: Mapping[str, Any],
    *,
    include_state_header: bool = True,
    require_all_history_converted: bool = True,
    allowed_benchmarks: frozenset[str] | None = None,
    hybrid_py_escape: bool = False,
) -> tuple[dict[str, Any] | None, str, dict[str, Any]]:
    """Convert one multi-turn JSONL SFT record into FlashCUA-RUA `tools=[]` format."""
    meta = dict(record.get("meta") or {})
    bench = str(meta.get("benchmark") or "unknown").lower()
    if allowed_benchmarks and bench not in allowed_benchmarks:
        return None, f"filtered_bench:{bench}", {}

    dual_arm = bench in ("robodojo", "robotwin", "unknown")
    cfg = HarnessConfig(
        bench=("robodojo" if dual_arm else "liberopro2"),
        dual_arm=dual_arm,
        thinking_mode="off",
        history_reasoning=False,
        compact_prompt=True,
        enable_ril_dsl=True,
        stream_exec=True,
        idle_compress=False,
        r2_mode="full",
        serving_profile="bf16_plain",
        raw_flashcua_no_tools=True,
    )

    orig_msgs = record.get("messages") or []
    if not orig_msgs:
        return None, "empty_messages", {}

    new_msgs: list[dict[str, Any]] = []
    last_tool_out = ""
    hold_l, hold_r = 0, 0
    a_turn = 0
    hold_nonzero_turns = 0
    prims_all: list[str] = []
    py_chars_total = 0
    wire_tool_chars_total = 0
    fc_action_chars_total = 0
    fc_chars_total = 0
    ep_lit_env: dict[str, ast.AST] = {}
    ep_sym_env: dict[str, ast.AST] = {}
    ep_obj_env: dict[str, Any] = {}
    pending_bindings: list[tuple[str, str, int]] = []
    defined_in_py: set[str] = set()
    dsl_turn_defs: dict[str, tuple[int, str, str, set[str], set[str]]] = {}
    promoted_py_turns = 0

    for msg in orig_msgs:
        role = str(msg.get("role") or "")
        if role == "system":
            sys_txt = str(msg.get("content") or "")
            new_sys = build_compact_system_prompt(sys_txt, cfg)
            new_msgs.append({"role": "system", "content": new_sys})
        elif role == "user":
            new_msgs.append({"role": "user", "content": msg.get("content")})
        elif role == "tool":
            # In raw_flashcua_no_tools mode (`tools=[]`), tool feedback becomes a user observation turn.
            t_content = msg.get("content")
            if isinstance(t_content, list):
                txt_parts = [str(p.get("text") or "") for p in t_content if isinstance(p, Mapping) and p.get("type") == "text"]
                last_tool_out = "\n".join(txt_parts)
            else:
                last_tool_out = str(t_content or "")
            hold_l, hold_r = update_causal_holding_state(hold_l, hold_r, last_tool_out, dual_arm=dual_arm)
            # Resolve strictly causal variable bindings from this tool output for subsequent turns.
            obs = _parse_causal_tool_output(last_tool_out)
            if obs["things"]:
                all_t = ep_obj_env.setdefault("__all_things__", [])
                all_t.extend(obs["things"])
            if pending_bindings:
                t_idx = 0
                w_idx = 0
                a_idx = 0
                for b_kind, b_var, b_cnt in pending_bindings:
                    if b_kind == "thing" and t_idx < len(obs["things"]):
                        ep_obj_env[b_var] = obs["things"][t_idx]
                        t_idx += 1
                    elif b_kind == "things":
                        if b_cnt == 0 and t_idx < len(obs["things"]):
                            ep_obj_env[b_var] = obs["things"][t_idx:]
                            t_idx = len(obs["things"])
                        elif b_cnt > 0 and t_idx + b_cnt <= len(obs["things"]):
                            ep_obj_env[b_var] = obs["things"][t_idx : t_idx + b_cnt]
                            t_idx += b_cnt
                    elif b_kind == "world" and w_idx < len(obs["world_pts"]):
                        ep_lit_env[b_var] = _value_to_ast(obs["world_pts"][w_idx])
                        w_idx += 1
                    elif b_kind == "worlds" and b_cnt > 0 and w_idx + b_cnt <= len(obs["world_pts"]):
                        ep_lit_env[b_var] = _value_to_ast(obs["world_pts"][w_idx : w_idx + b_cnt])
                        w_idx += b_cnt
                    elif b_kind == "state_at" and a_idx < len(obs["at_pts"]):
                        ep_lit_env[b_var] = _value_to_ast(obs["at_pts"][a_idx])
                        a_idx += 1
                pending_bindings.clear()
            new_msgs.append({"role": "user", "content": t_content})
        elif role == "assistant":
            code, is_finish, kind = _extract_assistant_code(msg)
            if code is None:
                return None, f"assistant_extract:{kind}", {}
            py_chars_total += len(code)
            # Realistic OpenAI/Qwen3.5 wire format length: `<tool_call>\n{"name": "python", "arguments": {"code": ...}}\n</tool_call>`
            wire_tool_chars_total += len(json.dumps({"name": "python", "arguments": {"code": code}}, ensure_ascii=False)) + 25
            if is_finish:
                fc_text = code
                cur_prims = ["finish"]
            elif kind == "already_flashcua":
                fc_text = code
                cur_prims = ["flashcua"]
            else:
                pending_bindings.clear()
                dec = decompile_python_to_flashcua(
                    code,
                    dual_arm=dual_arm,
                    verify_roundtrip=True,
                    episode_lit_env=ep_lit_env,
                    episode_sym_env=ep_sym_env,
                    episode_obj_env=ep_obj_env,
                    pending_bindings=pending_bindings,
                )
                if not dec.ok:
                    if hybrid_py_escape:
                        esc_fc, esc_prims, esc_err = _wrap_hybrid_py_escape(code, dual_arm=dual_arm)
                        if esc_fc is not None:
                            fc_text = esc_fc
                            cur_prims = esc_prims
                        else:
                            return None, f"hybrid_py_fail:{esc_err}", {}
                    else:
                        if require_all_history_converted:
                            return None, f"decompile:{dec.reason}", {}
                        return None, f"decompile_partial:{dec.reason}", {}
                else:
                    fc_text = dec.flashcua
                    cur_prims = dec.primitives
            fc_action_chars_total += len(fc_text)
            if include_state_header:
                hdr = build_causal_state_header(
                    turn_idx=a_turn,
                    prev_tool_output=last_tool_out,
                    prims=cur_prims,
                    dual_arm=dual_arm,
                    hold_l=hold_l,
                    hold_r=hold_r,
                )
                if hold_l or hold_r:
                    hold_nonzero_turns += 1
                out_content = f"{hdr}\n{fc_text}"
            else:
                out_content = fc_text
            msg_idx_out = len(new_msgs)
            if hybrid_py_escape and not is_finish and kind != "already_flashcua":
                turn_defs, turn_free = _ast_defined_and_free_names(code)
                if fc_text.startswith("«py!"):
                    # Retroactively promote any earlier pure-DSL defining turns referenced by this «py!» block
                    queue_vars = set(turn_free) - defined_in_py
                    promoted_idxs: set[int] = set()
                    while queue_vars:
                        v = queue_vars.pop()
                        info = dsl_turn_defs.get(v)
                        if info is None:
                            continue
                        p_idx, p_code, p_hdr, p_defs, p_free = info
                        if p_idx not in promoted_idxs:
                            p_fc, _, p_err = _wrap_hybrid_py_escape(p_code, dual_arm=dual_arm)
                            if p_fc is not None:
                                new_msgs[p_idx]["content"] = f"{p_hdr}\n{p_fc}" if p_hdr else p_fc
                                promoted_idxs.add(p_idx)
                                promoted_py_turns += 1
                                defined_in_py.update(p_defs)
                                queue_vars.update(p_free - defined_in_py)
                    defined_in_py.update(turn_defs)
                elif turn_defs:
                    hdr_str = hdr if include_state_header else ""
                    for d_name in turn_defs:
                        dsl_turn_defs[d_name] = (msg_idx_out, code, hdr_str, turn_defs, turn_free)
            fc_chars_total += len(out_content)
            prims_all.extend(cur_prims)
            new_msgs.append({"role": "assistant", "content": out_content})
            a_turn += 1
        else:
            return None, f"unknown_role:{role}", {}

    if not new_msgs or new_msgs[-1]["role"] != "assistant":
        return None, "last_msg_not_assistant", {}

    out_rec = {
        "id": record.get("id", ""),
        "images": list(record.get("images") or []),
        "tools": [],
        "messages": new_msgs,
        "meta": {
            **meta,
            "protocol": "flashcua_rua_v3",
            "dual_arm": dual_arm,
            "include_state_header": include_state_header,
            "assistant_turns": a_turn,
            "hold_nonzero_turns": hold_nonzero_turns,
            "py_chars": py_chars_total,
            "wire_tool_chars": wire_tool_chars_total,
            "fc_action_chars": fc_action_chars_total,
            "fc_chars": fc_chars_total,
        },
    }
    return out_rec, "ok", {
        "bench": bench,
        "prims": prims_all,
        "assistant_turns": a_turn,
        "hold_nonzero_turns": hold_nonzero_turns,
        "py_chars": py_chars_total,
        "wire_tool_chars": wire_tool_chars_total,
        "fc_action_chars": fc_action_chars_total,
        "fc_chars": fc_chars_total,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_single_image_strict(path_str: str) -> tuple[str, str | None]:
    """Strictly decode an image with ``LOAD_TRUNCATED_IMAGES=False`` and ``im.load()``."""
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = False
    p = Path(path_str)
    if not p.is_file():
        return path_str, "missing_file"
    try:
        if p.stat().st_size <= 0:
            return path_str, "empty_file"
        with Image.open(p) as im:
            im.load()
        return path_str, None
    except Exception as exc:
        return path_str, f"{type(exc).__name__}:{exc}"


def verify_and_purge_corrupt_images(
    jsonl_path: Path,
    *,
    max_workers: int = 16,
) -> dict[str, Any]:
    """Scan all unique images referenced by ``jsonl_path`` with strict PIL decode and purge bad records."""
    from concurrent.futures import ThreadPoolExecutor

    unique_imgs: set[str] = set()
    with jsonl_path.open("r", encoding="utf-8") as fin:
        for ln in fin:
            ln = ln.strip()
            if not ln:
                continue
            rec = json.loads(ln)
            for img in rec.get("images") or []:
                if isinstance(img, str) and img.strip():
                    unique_imgs.add(img)

    bad_images: dict[str, str] = {}
    if unique_imgs:
        workers = max(1, min(int(max_workers), len(unique_imgs)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for img_p, err in ex.map(_check_single_image_strict, sorted(unique_imgs)):
                if err is not None:
                    bad_images[img_p] = err

    purged_records = 0
    kept_records = 0
    if bad_images:
        tmp_path = jsonl_path.parent / f".{jsonl_path.name}.pilclean.tmp"
        with jsonl_path.open("r", encoding="utf-8") as fin, tmp_path.open("w", encoding="utf-8") as fout:
            for ln in fin:
                s = ln.strip()
                if not s:
                    continue
                rec = json.loads(s)
                imgs = rec.get("images") or []
                if any(str(img) in bad_images for img in imgs):
                    purged_records += 1
                    continue
                fout.write(s + "\n")
                kept_records += 1
        tmp_path.replace(jsonl_path)
    else:
        with jsonl_path.open("r", encoding="utf-8") as fin:
            kept_records = sum(1 for ln in fin if ln.strip())

    return {
        "pil_full_decode_verified": True,
        "pil_unique_images_checked": len(unique_imgs),
        "pil_bad_image_count": len(bad_images),
        "pil_purged_records": purged_records,
        "kept_records": kept_records,
        "bad_images_sample": dict(list(bad_images.items())[:20]),
    }


def process_split(
    src_paths: Sequence[Path],
    dst_path: Path,
    *,
    include_state_header: bool,
    allowed_benchmarks: frozenset[str] | None,
    max_records: int = 0,
    hybrid_py_escape: bool = False,
    verify_images: bool = True,
    verify_workers: int = 16,
) -> dict[str, Any]:
    reasons = Counter()
    benches = Counter()
    prims = Counter()
    total_in = 0
    total_ok = 0
    py_chars = 0
    wire_tool_chars = 0
    fc_action_chars = 0
    fc_chars = 0
    assistant_turns_total = 0
    hold_nonzero_turns_total = 0
    sys_legacy_robot_hits = 0
    sys_python_hits = 0
    sys_grip_open_hits = 0
    asst_grip_str_hits = 0
    _grip_str_re = re.compile(r"grip\s*=\s*['\"](?:open|close)['\"]", re.IGNORECASE)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("w", encoding="utf-8") as fout:
        for src in src_paths:
            with src.open("r", encoding="utf-8") as fin:
                for line in fin:
                    if max_records > 0 and total_in >= max_records:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    total_in += 1
                    rec = json.loads(line)
                    out_rec, reason, stats = convert_record(
                        rec,
                        include_state_header=include_state_header,
                        allowed_benchmarks=allowed_benchmarks,
                        hybrid_py_escape=hybrid_py_escape,
                    )
                    reasons[reason] += 1
                    if out_rec is not None:
                        # Cleanliness audit on every emitted v3 record
                        sys_c = str(out_rec["messages"][0].get("content") or "") if out_rec["messages"] and out_rec["messages"][0].get("role") == "system" else ""
                        if re.search(r"\brobot\.[a-zA-Z_]", sys_c):
                            sys_legacy_robot_hits += 1
                        if re.search(r"\bpython\b", sys_c, re.IGNORECASE):
                            sys_python_hits += 1
                        if "grip!open" in sys_c or "grip!arm,open" in sys_c:
                            sys_grip_open_hits += 1
                        for m in out_rec["messages"]:
                            if m.get("role") == "assistant" and _grip_str_re.search(str(m.get("content") or "")):
                                asst_grip_str_hits += 1
                        fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                        total_ok += 1
                        benches[stats["bench"]] += 1
                        prims.update(stats["prims"])
                        assistant_turns_total += stats["assistant_turns"]
                        hold_nonzero_turns_total += stats["hold_nonzero_turns"]
                        py_chars += stats["py_chars"]
                        wire_tool_chars += stats["wire_tool_chars"]
                        fc_action_chars += stats["fc_action_chars"]
                        fc_chars += stats["fc_chars"]
    pil_stats = (
        verify_and_purge_corrupt_images(dst_path, max_workers=verify_workers)
        if verify_images
        else {
            "pil_full_decode_verified": False,
            "pil_unique_images_checked": 0,
            "pil_bad_image_count": 0,
            "pil_purged_records": 0,
            "kept_records": total_ok,
            "bad_images_sample": {},
        }
    )
    if verify_images:
        total_ok = int(pil_stats["kept_records"])
    return {
        "src_files": [str(p) for p in src_paths],
        "out_file": str(dst_path),
        "sha256": _sha256_file(dst_path),
        "total_in": total_in,
        "total_ok": total_ok,
        "pil_full_decode_verified": pil_stats["pil_full_decode_verified"],
        "pil_unique_images_checked": pil_stats["pil_unique_images_checked"],
        "pil_bad_image_count": pil_stats["pil_bad_image_count"],
        "pil_purged_records": pil_stats["pil_purged_records"],
        "conversion_rate": round(total_ok / max(1, total_in), 4),
        "assistant_turns_total": assistant_turns_total,
        "hold_nonzero_turns_total": hold_nonzero_turns_total,
        "hold_nonzero_frac": round(hold_nonzero_turns_total / max(1, assistant_turns_total), 4),
        "cleanliness_audit": {
            "sys_legacy_robot_hits": sys_legacy_robot_hits,
            "sys_python_hits": sys_python_hits,
            "sys_grip_open_hits": sys_grip_open_hits,
            "asst_grip_str_hits": asst_grip_str_hits,
        },
        "py_chars_total": py_chars,
        "wire_tool_chars_total": wire_tool_chars,
        "fc_action_chars_total": fc_action_chars,
        "fc_chars_total": fc_chars,
        "py_vs_action_ratio": round(py_chars / max(1, fc_action_chars), 3) if fc_action_chars else 0.0,
        "py_vs_full_ratio": round(py_chars / max(1, fc_chars), 3) if fc_chars else 0.0,
        "wire_vs_full_ratio": round(wire_tool_chars / max(1, fc_chars), 3) if fc_chars else 0.0,
        "benches": dict(benches),
        "primitives": dict(prims.most_common()),
        "top_reasons": dict(reasons.most_common(15)),
    }


def audit_split_isolation(
    train_path: Path,
    val_path: Path | None = None,
) -> dict[str, Any]:
    """Compute real measured train/val image & message overlap, eval `_l0`/`seed=0` leaks,
    and same-prefix different-label conflicts (never hardcoded).
    """
    train_imgs: set[str] = set()
    train_msg_hashes: set[str] = set()
    prefix_to_labels: dict[str, set[str]] = {}
    train_eval_leaks = 0
    train_records = 0

    with Path(train_path).open("r", encoding="utf-8") as fin:
        for ln in fin:
            ln = ln.strip()
            if not ln:
                continue
            rec = json.loads(ln)
            train_records += 1
            meta = rec.get("meta") if isinstance(rec.get("meta"), Mapping) else {}
            blocked, _ = is_heldout_eval_episode(
                eval_mode=False,
                layout=meta.get("layout"),
                seed=meta.get("seed"),
                episode_id=str(rec.get("id") or meta.get("episode_dir") or ""),
            )
            if blocked:
                train_eval_leaks += 1
            for img in rec.get("images") or []:
                train_imgs.add(str(img))
            msgs = rec.get("messages") or []
            if len(msgs) >= 2 and msgs[-1].get("role") == "assistant":
                pfx_h = hashlib.sha256(
                    json.dumps(msgs[:-1], ensure_ascii=False, sort_keys=True).encode("utf-8")
                ).hexdigest()
                lbl = str(msgs[-1].get("content") or "")
                prefix_to_labels.setdefault(pfx_h, set()).add(lbl)
                train_msg_hashes.add(pfx_h)

    val_img_overlap = 0
    val_msg_overlap = 0
    val_records = 0
    if val_path is not None and Path(val_path).is_file():
        val_imgs: set[str] = set()
        val_hashes: set[str] = set()
        with Path(val_path).open("r", encoding="utf-8") as fin:
            for ln in fin:
                ln = ln.strip()
                if not ln:
                    continue
                rec = json.loads(ln)
                val_records += 1
                for img in rec.get("images") or []:
                    val_imgs.add(str(img))
                msgs = rec.get("messages") or []
                if len(msgs) >= 2:
                    pfx_h = hashlib.sha256(
                        json.dumps(msgs[:-1], ensure_ascii=False, sort_keys=True).encode("utf-8")
                    ).hexdigest()
                    val_hashes.add(pfx_h)
        val_img_overlap = len(train_imgs & val_imgs)
        val_msg_overlap = len(train_msg_hashes & val_hashes)

    prefix_label_conflicts = sum(1 for lbls in prefix_to_labels.values() if len(lbls) > 1)
    return {
        "train_records": train_records,
        "val_records": val_records,
        "train_eval_id_leaks": train_eval_leaks,
        "train_val_image_overlap": val_img_overlap,
        "train_val_msg_hash_overlap": val_msg_overlap,
        "prefix_label_conflicts": prefix_label_conflicts,
        "zero_l0_and_seed0_leakage": (train_eval_leaks == 0),
        "zero_train_val_overlap": (val_img_overlap == 0 and val_msg_overlap == 0),
    }


def slice_consistent_prefixes_from_trajectory(
    converted_full_record: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Slice causal assistant-ending prefixes from ONE converted full trajectory.

    Because AST promotion runs once on the full trajectory before slicing, every shared
    prefix across slices has bit-for-bit identical history and zero label conflicts.
    """
    msgs = list(converted_full_record.get("messages") or [])
    imgs = list(converted_full_record.get("images") or [])
    base_id = str(converted_full_record.get("id") or "ep")
    meta = dict(converted_full_record.get("meta") or {})
    slices: list[dict[str, Any]] = []
    img_idx = 0
    for i, m in enumerate(msgs):
        c = m.get("content")
        if isinstance(c, list):
            img_idx += sum(1 for p_item in c if isinstance(p_item, Mapping) and p_item.get("type") in ("image", "image_url"))
        elif isinstance(c, str):
            img_idx += c.count("<image>")
        if m.get("role") == "assistant":
            slices.append(
                {
                    "id": f"{base_id}#turn{len(slices)}",
                    "images": imgs[:img_idx],
                    "tools": [],
                    "messages": msgs[: i + 1],
                    "meta": {**meta, "slice_turn": len(slices)},
                }
            )
    return slices


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build FlashCUA-RUA compact action SFT dataset")
    ap.add_argument("--train-src", action="append", required=True, help="Source train JSONL path(s)")
    ap.add_argument("--val-src", action="append", default=[], help="Source val JSONL path(s)")
    ap.add_argument("--out-dir", required=True, help="Output directory (must not be in /dev/shm)")
    ap.add_argument("--benchmarks", default="libero,robodojo,robotwin,robocasa,unknown", help="Comma-separated allowed benchmarks")
    ap.add_argument("--no-state-header", action="store_true", help="Omit <state>...</state> header")
    ap.add_argument("--max-train", type=int, default=0, help="Optional cap on input train lines (0=all)")
    ap.add_argument("--max-val", type=int, default=0, help="Optional cap on input val lines (0=all)")
    ap.add_argument("--no-verify-images", action="store_true", help="Skip strict PIL full-decode image verification (not recommended)")
    ap.add_argument("--verify-workers", type=int, default=16, help="Threads for PIL full-decode image verification")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir).expanduser().resolve()
    if is_dev_shm_path(str(out_dir)):
        raise SystemExit(f"ABORT: out_dir must not be inside /dev/shm: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    allowed_benches = frozenset(b.strip().lower() for b in args.benchmarks.split(",") if b.strip()) or None
    include_state = not args.no_state_header

    verify_imgs = not bool(args.no_verify_images)
    train_stats = process_split(
        [Path(p) for p in args.train_src],
        out_dir / "train.jsonl",
        include_state_header=include_state,
        allowed_benchmarks=allowed_benches,
        max_records=args.max_train,
        verify_images=verify_imgs,
        verify_workers=args.verify_workers,
    )
    val_stats = None
    if args.val_src:
        val_stats = process_split(
            [Path(p) for p in args.val_src],
            out_dir / "val.jsonl",
            include_state_header=include_state,
            allowed_benchmarks=allowed_benches,
            max_records=args.max_val,
            verify_images=verify_imgs,
            verify_workers=args.verify_workers,
        )

    iso_audit = audit_split_isolation(
        out_dir / "train.jsonl",
        (out_dir / "val.jsonl") if val_stats is not None else None,
    )
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "flashcua_rua_v3",
        "include_state_header": include_state,
        "allowed_benchmarks": sorted(allowed_benches) if allowed_benches else None,
        "pil_full_decode_verified": bool(
            train_stats.get("pil_full_decode_verified")
            and (val_stats is None or val_stats.get("pil_full_decode_verified"))
        ),
        "pil_bad_image_count": int(train_stats.get("pil_bad_image_count", 0))
        + int((val_stats or {}).get("pil_bad_image_count", 0)),
        "train": train_stats,
        "val": val_stats,
        "isolation_audit": iso_audit,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
