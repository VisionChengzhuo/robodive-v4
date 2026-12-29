"""FlashCUA «...» action DSL compiler and compact system prompt builder.

FlashCUA syntax uses existing tokenizer punctuation with zero training or vocab changes:
  - Block delimiters: « ... »
  - Operators:
      !  primitive action call:   «goto!0.42,-0.11,0.18», «state!»
      >  sequential chaining:     «find!"wrist","book" > measure! > goto!0.42,-0.11,0.18 > grip!0»
      |  parallel execution:      «goto!left,0.35,0.18,0.12 | goto!right,0.35,-0.18,0.12»
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import math
import re
import textwrap
from typing import Any, Callable, Iterable, Sequence

from .config import HarnessConfig

_ARM_LITERALS = frozenset({"'left'", '"left"', "'right'", '"right"'})
_BARE_ARM_NAMES = frozenset({"left", "right"})
_BARE_CAM_NAMES = frozenset({"agentview", "wrist", "head", "left_wrist", "right_wrist", "all", "left", "right"})
_FENCE_RE = re.compile(r"^\s*```(?:python|py|ril|flashcua)?\s*$", re.IGNORECASE)
_DELIM_PAIRS: dict[str, str] = {"(": ")", "[": "]", "{": "}"}

# ---------------------------------------------------------------------------
# 1. Canonical Gripper Classifier (Static & Dynamic)
# ---------------------------------------------------------------------------

_GRIPPER_CLOSE_STRINGS: tuple[str, ...] = (
    "close",
    "closed",
    "grasp",
    "light",
    "gentle",
    "medium",
    "firm",
    "strong",
)
_GRIPPER_OPEN_STRINGS: tuple[str, ...] = ("open", "opened", "release")
_CLOSE_FLAG_TRUE_STRINGS: tuple[str, ...] = (
    "true",
    "1",
    "yes",
    "close",
    "closed",
    "grasp",
    "light",
    "gentle",
    "medium",
    "firm",
    "strong",
)
_CLOSE_FLAG_FALSE_STRINGS: tuple[str, ...] = ("false", "0", "no", "open", "opened", "release")
_GRIPPER_CLOSE_THRESHOLD = 0.03

_FINITE_CHECK_TMPL = "(float({x}) == float({x}) and abs(float({x})) != float('inf'))"
_FINITE_FLOAT_STR_FN = (
    "(lambda _s: (lambda _u: (lambda _p: ("
    "(len(_p) == 1 and bool(_p[0]) and _p[0] != '.' and _p[0].replace('.', '', 1).isdigit()) "
    "or (len(_p) == 2 and bool(_p[0]) and _p[0] != '.' and _p[0].replace('.', '', 1).isdigit() "
    "and (lambda _eu: _eu.isdigit())(_p[1][1:] if _p[1][:1] in '+-' else _p[1]))"
    "))(_u.split('e')))(_s[1:] if _s[:1] in '+-' else _s))"
)


def _is_finite_float_str(low: str) -> bool:
    u = low[1:] if low[:1] in "+-" else low
    parts = u.split("e")
    if len(parts) == 1:
        m = parts[0]
        return bool(m) and m != "." and m.replace(".", "", 1).isdigit()
    if len(parts) == 2:
        m, exp = parts
        eu = exp[1:] if exp[:1] in "+-" else exp
        return bool(m) and m != "." and m.replace(".", "", 1).isdigit() and eu.isdigit()
    return False


def is_closing_gripper_value(val: Any, *, is_close_flag: bool = False) -> bool:
    """Canonical classifier deciding whether a gripper opening/close argument is a grasp."""
    if is_close_flag:
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"Ambiguous non-finite gripper close flag: {val!r}")
            return bool(val)
        if isinstance(val, str):
            low = val.strip().lower()
            if low in _CLOSE_FLAG_TRUE_STRINGS:
                return True
            if low in _CLOSE_FLAG_FALSE_STRINGS:
                return False
            raise ValueError(f"Ambiguous gripper close flag: {val!r}")
        raise ValueError(f"Unsupported gripper close flag: {val!r}")

    if isinstance(val, bool):
        raise ValueError(
            f"Ambiguous boolean gripper opening value {val!r}; use close=True/False"
        )
    if isinstance(val, (int, float)):
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite gripper opening value: {val!r}")
        return fval < _GRIPPER_CLOSE_THRESHOLD
    if isinstance(val, str):
        low = val.strip().lower()
        if low in _GRIPPER_CLOSE_STRINGS:
            return True
        if low in _GRIPPER_OPEN_STRINGS:
            return False
        if _is_finite_float_str(low):
            fval = float(low)
            if math.isfinite(fval):
                return fval < _GRIPPER_CLOSE_THRESHOLD
        raise ValueError(f"Ambiguous gripper opening value: {val!r}")
    raise ValueError(f"Unsupported gripper opening value: {val!r}")


def _build_dynamic_gripper_close_expr(var_expr: str, *, is_close_flag: bool) -> str:
    """Generate a self-contained runtime predicate matching `is_closing_gripper_value`."""
    if is_close_flag:
        return (
            f"(lambda _v: _v if isinstance(_v, bool) else ("
            f"(bool(_v) if {_FINITE_CHECK_TMPL.format(x='_v')} else "
            f"(_ for _ in ()).throw(ValueError(f'Ambiguous non-finite gripper close flag: {{_v!r}}'))) "
            f"if isinstance(_v, (int, float)) else ("
            f"(True if _v.strip().lower() in {_CLOSE_FLAG_TRUE_STRINGS!r} else ("
            f"False if _v.strip().lower() in {_CLOSE_FLAG_FALSE_STRINGS!r} else "
            f"(_ for _ in ()).throw(ValueError(f'Ambiguous gripper close flag: {{_v!r}}')))) "
            f"if isinstance(_v, str) else "
            f"(_ for _ in ()).throw(ValueError(f'Unsupported gripper close flag: {{_v!r}}')))))({var_expr})"
        )
    return (
        f"(lambda _v: (_ for _ in ()).throw(ValueError(f'Ambiguous boolean gripper opening value: {{_v!r}}')) "
        f"if isinstance(_v, bool) else ("
        f"((float(_v) < {_GRIPPER_CLOSE_THRESHOLD!r}) if {_FINITE_CHECK_TMPL.format(x='_v')} else "
        f"(_ for _ in ()).throw(ValueError(f'Non-finite gripper opening value: {{_v!r}}'))) "
        f"if isinstance(_v, (int, float)) else ("
        f"(lambda _s: True if _s in {_GRIPPER_CLOSE_STRINGS!r} else ("
        f"False if _s in {_GRIPPER_OPEN_STRINGS!r} else ("
        f"((float(_s) < {_GRIPPER_CLOSE_THRESHOLD!r}) if {_FINITE_CHECK_TMPL.format(x='_s')} else "
        f"(_ for _ in ()).throw(ValueError(f'Ambiguous gripper opening value: {{_v!r}}'))) "
        f"if {_FINITE_FLOAT_STR_FN}(_s) else "
        f"(_ for _ in ()).throw(ValueError(f'Ambiguous gripper opening value: {{_v!r}}')))))(_v.strip().lower()) "
        f"if isinstance(_v, str) else "
        f"(_ for _ in ()).throw(ValueError(f'Unsupported gripper opening value: {{_v!r}}')))))({var_expr})"
    )


def _classify_static_opening(
    opening_expr: str, *, is_close_flag: bool = False
) -> str | None:
    """Return 'gripper_close' / 'gripper' for literal args, or None for dynamic expressions."""
    try:
        val = ast.literal_eval(opening_expr.strip())
    except Exception:
        return None
    if isinstance(val, (str, int, float, bool)):
        return "gripper_close" if is_closing_gripper_value(val, is_close_flag=is_close_flag) else "gripper"
    return None


# ---------------------------------------------------------------------------
# 2. Quote/Delimiter Scanners & FlashCUA Block Extraction
# ---------------------------------------------------------------------------


def _consume_string_or_comment_step(
    text: str,
    i: int,
    in_quote: str | None,
    escape: bool,
    *,
    stop_at_comment: bool = True,
) -> tuple[bool, int, str | None, bool, bool]:
    """Advance one scanner step inside string literals or '#' comments."""
    ch = text[i]
    if in_quote is not None:
        if len(in_quote) == 3:
            if text[i : i + 3] == in_quote:
                return True, i + 3, None, False, False
            return True, i + 1, in_quote, False, False
        if escape:
            return True, i + 1, in_quote, False, False
        if ch == "\\":
            return True, i + 1, in_quote, True, False
        if ch == in_quote:
            return True, i + 1, None, False, False
        if ch == "\n":
            return True, i + 1, None, False, False
        return True, i + 1, in_quote, False, False

    if ch == "#" and stop_at_comment:
        return True, i, None, False, True
    if text[i : i + 3] in ('"""', "'''"):
        return True, i + 3, text[i : i + 3], False, False
    if ch in ('"', "'"):
        return True, i + 1, ch, False, False
    return False, i, None, False, False


def _is_py_escape_body(body: str) -> bool:
    """Return True if a FlashCUA block payload uses the `py!` lossless hybrid escape hatch."""
    return body.lstrip().startswith("py!")


def _extract_py_escape_code(body: str) -> str:
    """Extract and syntax-validate dedented Python code from a `py!...` escape block."""
    s = body.lstrip()
    if not s.startswith("py!"):
        raise ValueError(f"Expected py! escape payload, got {body!r}")
    raw = s[3:]
    if raw.startswith("\r\n"):
        raw = raw[2:]
    elif raw.startswith("\n"):
        raw = raw[1:]
    elif raw.startswith(" "):
        raw = raw[1:]
    code = textwrap.dedent(raw).strip("\n")
    if not code.strip():
        raise ValueError("Empty «py!» escape block is not allowed")
    try:
        ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"Invalid Python inside «py!» block: {exc.msg}") from exc
    return code


def _find_block_close(text: str, open_idx: int) -> int:
    """Find matching '»' for '«' at open_idx, respecting quotes, comments (for py!), and brackets."""
    n = len(text)
    i = open_idx + 1
    is_py_block = text[i:].lstrip().startswith("py!")
    in_quote: str | None = None
    escape = False
    in_comment = False
    stack: list[str] = []

    while i < n:
        ch = text[i]
        if is_py_block:
            if in_comment:
                if ch == "\n":
                    in_comment = False
                i += 1
                continue
            handled, next_i, in_quote, escape, hit_comment = _consume_string_or_comment_step(
                text, i, in_quote, escape, stop_at_comment=True
            )
            if hit_comment:
                in_comment = True
                i = next_i
                continue
            if handled:
                i = next_i
                continue
            if ch in _DELIM_PAIRS:
                stack.append(_DELIM_PAIRS[ch])
                i += 1
                continue
            if ch in (")", "]", "}"):
                if not stack or ch != stack[-1]:
                    raise ValueError(
                        f"Mismatched delimiter {ch!r} inside FlashCUA block: {text[open_idx:]!r}"
                    )
                stack.pop()
                i += 1
                continue
            if ch == "»" and not stack:
                return i
            i += 1
            continue

        if in_quote is not None:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_quote = ch
            i += 1
            continue
        if ch in _DELIM_PAIRS:
            stack.append(_DELIM_PAIRS[ch])
            i += 1
            continue
        if ch in (")", "]", "}"):
            if not stack or ch != stack[-1]:
                raise ValueError(
                    f"Mismatched delimiter {ch!r} inside FlashCUA block: {text[open_idx:]!r}"
                )
            stack.pop()
            i += 1
            continue
        if ch == "»" and not stack:
            return i
        i += 1
    return -1


def _strip_tagged_block_outside_strings(text: str, tag: str) -> str:
    """Strip <tag>...</tag> (and unterminated <tag>...) outside Python strings/comments."""
    open_tag = f"<{tag}>"
    close_tag = f"</{tag}>"
    open_len = len(open_tag)
    close_len = len(close_tag)
    low_text = text.lower()
    if open_tag not in low_text:
        return text
    out: list[str] = []
    n = len(text)
    i = 0
    in_quote: str | None = None
    escape = False
    in_comment = False

    while i < n:
        if in_comment:
            out.append(text[i])
            if text[i] == "\n":
                in_comment = False
            i += 1
            continue
        handled, next_i, in_quote, escape, hit_comment = _consume_string_or_comment_step(
            text, i, in_quote, escape, stop_at_comment=True
        )
        if hit_comment:
            in_comment = True
            out.append("#")
            i = next_i
            continue
        if handled:
            out.append(text[i:next_i])
            i = next_i
            continue
        if text[i] == "<" and low_text[i : i + open_len] == open_tag:
            close_idx = low_text.find(close_tag, i + open_len)
            if close_idx == -1:
                break
            i = close_idx + close_len
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _strip_think_tags_outside_strings(text: str) -> str:
    """Strip <think>...</think>, <state>...</state>, and <reflect>...</reflect> outside strings/comments."""
    stripped = _strip_tagged_block_outside_strings(text, "think")
    stripped = _strip_tagged_block_outside_strings(stripped, "state")
    return _strip_tagged_block_outside_strings(stripped, "reflect")


def _scan_flashcua_blocks_stateful(
    text: str,
    in_quote: str | None = None,
    *,
    strict_unclosed: bool = False,
) -> tuple[list[tuple[int, int, str]], str | None]:
    """Return [(start, end, inner_body), ...] for '«...»' outside Python strings/comments."""
    blocks: list[tuple[int, int, str]] = []
    n = len(text)
    i = 0
    escape = False
    in_comment = False

    while i < n:
        if in_comment:
            if text[i] == "\n":
                in_comment = False
            i += 1
            continue
        handled, next_i, in_quote, escape, hit_comment = _consume_string_or_comment_step(
            text, i, in_quote, escape, stop_at_comment=True
        )
        if hit_comment:
            in_comment = True
            i = next_i
            continue
        if handled:
            i = next_i
            continue
        if text[i] == "«":
            end_idx = _find_block_close(text, i)
            if end_idx == -1:
                if strict_unclosed:
                    raise ValueError(f"Unterminated FlashCUA block starting at index {i}")
                break
            blocks.append((i, end_idx + 1, text[i + 1 : end_idx]))
            i = end_idx + 1
            continue
        i += 1

    if in_quote in ("'", '"') and not escape:
        in_quote = None
    return blocks, in_quote


def extract_flashcua_blocks(text: str) -> list[str]:
    """Extract all complete «...» action block payloads outside <think> and Python strings/comments."""
    if not text or "«" not in text:
        return []
    cleaned = _strip_think_tags_outside_strings(text)
    if "«" not in cleaned:
        return []
    spans, _ = _scan_flashcua_blocks_stateful(cleaned, None, strict_unclosed=False)
    return [body for _, _, body in spans]


def contains_flashcua_blocks(text: str) -> bool:
    """Return True if text contains at least one valid «...» action block outside strings/comments."""
    return bool(extract_flashcua_blocks(text))


def _split_top_level(expr: str, sep: str) -> list[str]:
    """Split expr on single-character separator at delimiter depth 0 outside strings."""
    parts: list[str] = []
    cur: list[str] = []
    stack: list[str] = []
    in_quote: str | None = None
    escape = False
    i = 0
    n = len(expr)

    while i < n:
        ch = expr[i]
        if in_quote is not None:
            cur.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_quote = ch
            cur.append(ch)
            i += 1
            continue
        if ch in _DELIM_PAIRS:
            stack.append(_DELIM_PAIRS[ch])
            cur.append(ch)
            i += 1
            continue
        if ch in (")", "]", "}"):
            if not stack or ch != stack[-1]:
                raise ValueError(f"Mismatched delimiter {ch!r} in FlashCUA expression: {expr!r}")
            stack.pop()
            cur.append(ch)
            i += 1
            continue
        if ch == sep and not stack:
            parts.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1

    if in_quote is not None or stack:
        raise ValueError(f"Unclosed quote or delimiter in FlashCUA expression: {expr!r}")
    parts.append("".join(cur).strip())
    return parts


_FLASHCUA_PERCEPTION_ACTIONS: frozenset[str] = frozenset(
    {"find", "measure", "world", "look", "state", "camera", "to_pixel"}
)


def is_flashcua_perception_action(action_name: str) -> bool:
    """Return True if a FlashCUA action is read-only / non-actuating perception or state."""
    return action_name.strip().lower() in _FLASHCUA_PERCEPTION_ACTIONS


def count_flashcua_actions(text: str, *, dual_arm: bool | None = None) -> int:
    """Count individual `action!args` primitives across all complete «...» blocks."""
    total = 0
    for body in extract_flashcua_blocks(text):
        stripped = body.strip()
        if not stripped:
            continue
        if _is_py_escape_body(stripped):
            try:
                _extract_py_escape_code(stripped)
                total += 1
            except ValueError:
                pass
            continue
        try:
            par_branches = _split_top_level(stripped, "|")
            for branch in par_branches:
                if not branch:
                    continue
                seq_steps = _split_top_level(branch, ">")
                for step in seq_steps:
                    if "!" not in step or not step.split("!", 1)[0].strip():
                        continue
                    if dual_arm is not None:
                        _parse_and_validate_action(step, dual_arm=dual_arm)
                    total += 1
        except ValueError:
            continue
    return total


# ---------------------------------------------------------------------------
# 3. FlashCUA Action Schema Validation & Compilation
# ---------------------------------------------------------------------------

_PASSTHROUGH_PRIMITIVES: frozenset[str] = frozenset(
    {"camera", "to_pixel", "push_arc", "rim_pick"}
)

_ALLOWED_ACTION_KWARGS: dict[str, frozenset[str]] = {
    "find": frozenset({"cam", "camera", "query", "text", "at", "box"}),
    "measure": frozenset({"target", "cam", "camera", "uv", "xy", "pixel"}),
    "world": frozenset({"cam", "camera", "uv", "xy", "pixel", "z", "pair"}),
    "look": frozenset({"cam", "camera", "target", "mode", "focus", "crop", "roi", "zoom", "tile", "grid", "masks", "marks"}),
    "goto": frozenset(
        {
            "arm",
            "xyz",
            "pos",
            "pose",
            "target",
            "position",
            "by",
            "yaw",
            "pitch",
            "roll",
            "rpy",
            "quat",
            "euler",
            "rot",
            "orientation",
            "speed",
            "vel",
            "velocity",
            "steps",
            "wait",
            "blocking",
            "rel",
            "relative",
            "frame",
            "grip",
            "path",
            "contact",
            "dry_run",
            "gentle",
        }
    ),
    "grip": frozenset({"arm", "opening", "open", "width", "close", "wait", "blocking", "speed"}),
    "wait": frozenset({"steps", "seconds", "s"}),
    "home": frozenset({"arm"}),
    "arc": frozenset({"arm", "axis", "angle", "radius", "steps", "speed", "path", "contact", "gentle", "dry_run"}),
    "drive": frozenset({"left", "forward", "turn", "to", "heading", "speed", "about", "distance", "angle", "deg", "radius", "steps", "dry_run", "path", "wait"}),
    "camera": frozenset(),
    "to_pixel": frozenset(),
    "push_arc": frozenset(),
    "rim_pick": frozenset(),
    "state": frozenset(),
    "cont": frozenset(),
    "abort": frozenset(),
    "sync": frozenset(),
    "finish": frozenset({"ok", "success", "summary", "message", "result"}),
    "done": frozenset({"summary", "message", "result"}),
}
_OPEN_KWARG_KEYS: tuple[str, ...] = ("opening", "open", "width", "close")
_TARGET_KWARG_KEYS: tuple[str, ...] = ("xyz", "pos", "pose", "target", "position", "by")
_ORIENT_ALIAS_KEYS: tuple[str, ...] = ("rpy", "quat", "euler", "rot", "orientation")
_SPEED_ALIAS_KEYS: tuple[str, ...] = ("speed", "vel", "velocity")
_WAIT_ALIAS_KEYS: tuple[str, ...] = ("wait", "blocking")
_REL_ALIAS_KEYS: tuple[str, ...] = ("rel", "relative")


@dataclass(frozen=True)
class _ParsedAction:
    name: str
    raw_args: str
    pos_args: list[str]
    kw_pairs: list[tuple[str, str]]


def _parse_action_args_ast(raw_args: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Structurally parse comma-separated action args via Python AST."""
    if not raw_args.strip():
        return [], []
    wrapped = f"_m({raw_args})"
    try:
        node = ast.parse(wrapped, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"Malformed FlashCUA action arguments {raw_args!r}: {exc.msg}") from exc
    if not isinstance(node, ast.Call):
        raise ValueError(f"Malformed FlashCUA action arguments {raw_args!r}")

    raw_bytes = wrapped.encode("utf-8")
    lines_bytes = raw_bytes.splitlines(keepends=True)
    line_offsets: list[int] = [0]
    for lb in lines_bytes:
        line_offsets.append(line_offsets[-1] + len(lb))

    def _slice(expr: ast.AST) -> str:
        start = line_offsets[expr.lineno - 1] + expr.col_offset
        end = line_offsets[expr.end_lineno - 1] + expr.end_col_offset  # type: ignore[arg-type]
        return raw_bytes[start:end].decode("utf-8").strip()

    pos_args: list[str] = []
    for arg in node.args:
        if isinstance(arg, ast.Starred):
            raise ValueError(f"*args unpacking is not allowed in FlashCUA: {raw_args!r}")
        pos_args.append(_slice(arg))

    kw_pairs: list[tuple[str, str]] = []
    for kw in node.keywords:
        if kw.arg is None:
            raise ValueError(f"**kwargs unpacking is not allowed in FlashCUA: {raw_args!r}")
        kw_pairs.append((kw.arg, _slice(kw.value)))
    return pos_args, kw_pairs


def _validate_alias_group(
    kw_names: list[str],
    group: tuple[str, ...],
    action_name: str,
    raw_args: str,
) -> str | None:
    hits = [k for k in kw_names if k in group]
    if len(hits) > 1:
        raise ValueError(
            f"Conflicting keyword aliases {hits} in {action_name}!{raw_args}"
        )
    return hits[0] if hits else None


def _normalize_arm_token(tok: str) -> str:
    s = tok.strip()
    if s in _BARE_ARM_NAMES:
        return f"{s!r}"
    return s


def _normalize_cam_token(tok: str) -> str:
    s = tok.strip()
    if s in _BARE_CAM_NAMES:
        return f"{s!r}"
    return s


def _is_arm_token(tok: str) -> bool:
    s = tok.strip()
    return s in _ARM_LITERALS or s in _BARE_ARM_NAMES


def _parse_and_validate_action(step_text: str, *, dual_arm: bool) -> _ParsedAction:
    if "!" not in step_text:
        raise ValueError(f"Expected `action!args` primitive, got {step_text!r}")
    raw_name, raw_args = step_text.split("!", 1)
    name = raw_name.strip().lower()
    if not name or not re.fullmatch(r"[a-z_][a-z0-9_]*", name):
        raise ValueError(f"Invalid FlashCUA action name in {step_text!r}")
    if name not in _ALLOWED_ACTION_KWARGS:
        raise ValueError(f"Unknown FlashCUA action {name!r} in {step_text!r}")

    pos_args, kw_pairs = _parse_action_args_ast(raw_args)
    allowed = _ALLOWED_ACTION_KWARGS[name]
    is_passthrough = name in _PASSTHROUGH_PRIMITIVES
    kw_names: list[str] = []
    seen_kws: set[str] = set()
    for k_name, _ in kw_pairs:
        if not is_passthrough and k_name not in allowed:
            raise ValueError(f"Unsupported keyword argument {k_name!r} for {name}!")
        if k_name in seen_kws:
            raise ValueError(f"Duplicate keyword argument {k_name!r} in {name}!{raw_args}")
        seen_kws.add(k_name)
        kw_names.append(k_name)

    if name == "find":
        cam_kw = _validate_alias_group(kw_names, ("cam", "camera"), name, raw_args)
        qry_kw = _validate_alias_group(kw_names, ("query", "text"), name, raw_args)
        has_locator = ("at" in seen_kws) or ("box" in seen_kws)
        if len(pos_args) > 2:
            raise ValueError(f"find! accepts at most 2 positional args, got {raw_args!r}")
        if (len(pos_args) >= 1 and cam_kw) or (len(pos_args) >= 2 and qry_kw):
            raise ValueError(f"Conflicting positional/keyword args in find!{raw_args}")
        if not has_locator and len(pos_args) + len(kw_names) != 2:
            raise ValueError(f"find!cam,query requires 2 arguments, got {raw_args!r}")
        if has_locator and (len(pos_args) + (1 if cam_kw else 0)) < 1:
            raise ValueError(f"find!cam,at=... requires a camera argument, got {raw_args!r}")

    elif name == "measure":
        cam_kw = _validate_alias_group(kw_names, ("cam", "camera"), name, raw_args)
        uv_kw = _validate_alias_group(kw_names, ("uv", "xy", "pixel"), name, raw_args)
        if len(pos_args) > 3:
            raise ValueError(f"measure! accepts at most 3 positional args, got {raw_args!r}")
        if "target" in seen_kws and (pos_args or cam_kw or uv_kw):
            raise ValueError(f"Conflicting target and cam/uv arguments in measure!{raw_args}")
        if len(pos_args) == 3 and (cam_kw or uv_kw):
            raise ValueError(f"Conflicting positional/keyword args in measure!{raw_args}")
        if len(pos_args) >= 1 and cam_kw:
            raise ValueError(f"Conflicting positional/keyword cam in measure!{raw_args}")
        if len(pos_args) >= 2 and uv_kw:
            raise ValueError(f"Conflicting positional/keyword uv in measure!{raw_args}")
        if uv_kw and not (cam_kw or len(pos_args) == 1):
            raise ValueError(f"measure! uv requires camera argument in measure!{raw_args}")

    elif name == "world":
        cam_kw = _validate_alias_group(kw_names, ("cam", "camera"), name, raw_args)
        uv_kw = _validate_alias_group(kw_names, ("uv", "xy", "pixel"), name, raw_args)
        extra_world_kws = [k for k in kw_names if k in ("z", "pair")]
        core_kw_count = len(kw_names) - len(extra_world_kws)
        if len(pos_args) > 3:
            raise ValueError(f"world! accepts at most 3 positional args, got {raw_args!r}")
        if len(pos_args) == 3:
            if cam_kw or uv_kw:
                raise ValueError(f"Conflicting positional/keyword args in world!{raw_args}")
        else:
            if (len(pos_args) >= 1 and cam_kw) or (len(pos_args) >= 2 and uv_kw):
                raise ValueError(f"Conflicting positional/keyword args in world!{raw_args}")
            if len(pos_args) + core_kw_count != 2:
                raise ValueError(f"world!cam,u,v or world!cam,(u,v) requires cam and uv, got {raw_args!r}")

    elif name == "look":
        cam_kw = _validate_alias_group(kw_names, ("cam", "camera"), name, raw_args)
        _validate_alias_group(kw_names, ("crop", "roi"), name, raw_args)
        if len(pos_args) not in (0, 1, 2, 5):
            raise ValueError(f"look! expects 0, 1, 2, or 5 positional args, got {raw_args!r}")
        if len(pos_args) >= 1 and cam_kw:
            raise ValueError(f"Conflicting positional/keyword cam in look!{raw_args}")
        if len(pos_args) >= 2 and ("crop" in seen_kws or "roi" in seen_kws):
            raise ValueError(f"Conflicting positional/keyword crop in look!{raw_args}")

    elif name == "goto":
        tgt_kw = _validate_alias_group(kw_names, _TARGET_KWARG_KEYS, name, raw_args)
        _validate_alias_group(kw_names, _ORIENT_ALIAS_KEYS, name, raw_args)
        if "quat" in seen_kws and (seen_kws & {"yaw", "pitch", "roll"}):
            raise ValueError(f"Conflicting quat and euler angles in goto!{raw_args}")
        _validate_alias_group(kw_names, _SPEED_ALIAS_KEYS, name, raw_args)
        _validate_alias_group(kw_names, _WAIT_ALIAS_KEYS, name, raw_args)
        _validate_alias_group(kw_names, _REL_ALIAS_KEYS, name, raw_args)

        if dual_arm:
            if "arm" in seen_kws:
                if pos_args and _is_arm_token(pos_args[0]):
                    raise ValueError(f"Duplicate arm argument in goto!{raw_args}")
                tgt_pos = pos_args
            else:
                if not pos_args:
                    raise ValueError(f"Dual-arm goto!arm,x,y,z requires arm and target, got {raw_args!r}")
                if not _is_arm_token(pos_args[0]) and len(pos_args) not in (2, 4):
                    raise ValueError(f"Dual-arm goto!arm,x,y,z requires arm and target, got {raw_args!r}")
                tgt_pos = pos_args[1:]
        else:
            if pos_args and _is_arm_token(pos_args[0]):
                tgt_pos = pos_args[1:]
            else:
                tgt_pos = pos_args

        if tgt_kw is not None:
            if tgt_pos:
                raise ValueError(f"Conflicting positional and keyword target in goto!{raw_args}")
        elif len(tgt_pos) not in (1, 3):
            raise ValueError(
                f"goto! requires (x,y,z) scalar triple or single target expr, got {raw_args!r}"
            )

    elif name == "grip":
        _validate_alias_group(kw_names, _WAIT_ALIAS_KEYS, name, raw_args)
        open_kws = [k for k in kw_names if k in _OPEN_KWARG_KEYS]
        if dual_arm:
            if "arm" in seen_kws:
                if pos_args and _is_arm_token(pos_args[0]):
                    raise ValueError(f"Duplicate arm argument in grip!{raw_args}")
                pos_open = pos_args
            else:
                if not pos_args or (not _is_arm_token(pos_args[0]) and len(pos_args) < 2):
                    raise ValueError(f"Dual-arm grip!arm,opening requires arm and opening, got {raw_args!r}")
                pos_open = pos_args[1:]
        else:
            if "arm" in seen_kws:
                pos_open = pos_args
            elif len(pos_args) >= 2 and _is_arm_token(pos_args[0]):
                pos_open = pos_args[1:]
            else:
                pos_open = pos_args

        total_open = len(pos_open) + len(open_kws)
        if total_open == 0:
            raise ValueError(f"grip! requires an opening/close argument, got {raw_args!r}")
        if total_open > 1:
            raise ValueError(f"Conflicting gripper opening/close arguments in grip!{raw_args}")

    elif name in ("state", "cont", "abort", "sync"):
        if pos_args or kw_pairs:
            raise ValueError(f"{name}! takes no arguments, got {raw_args!r}")

    elif name == "wait":
        if len(pos_args) > 1 or (len(pos_args) == 1 and kw_pairs):
            raise ValueError(f"wait! accepts at most 1 argument, got {raw_args!r}")

    elif name == "home":
        if len(pos_args) > 1 or (len(pos_args) == 1 and "arm" in seen_kws):
            raise ValueError(f"home! accepts at most 1 arm argument, got {raw_args!r}")

    elif name in ("arc", "drive", "camera", "to_pixel", "push_arc", "rim_pick"):
        pass

    elif name == "finish":
        ok_kw = _validate_alias_group(kw_names, ("ok", "success"), name, raw_args)
        sum_kw = _validate_alias_group(kw_names, ("summary", "message", "result"), name, raw_args)
        if len(pos_args) > 2:
            raise ValueError(f"finish! accepts at most 2 positional args, got {raw_args!r}")
        if (len(pos_args) >= 1 and ok_kw) or (len(pos_args) >= 2 and sum_kw):
            raise ValueError(f"Conflicting positional/keyword args in finish!{raw_args}")

    elif name == "done":
        sum_kw = _validate_alias_group(kw_names, ("summary", "message", "result"), name, raw_args)
        if len(pos_args) > 1 or (len(pos_args) == 1 and sum_kw):
            raise ValueError(f"done! accepts at most 1 summary argument, got {raw_args!r}")

    return _ParsedAction(name=name, raw_args=raw_args, pos_args=pos_args, kw_pairs=kw_pairs)


def _strip_single_arm_for_action(
    pos_args: list[str], kw_pairs: list[tuple[str, str]], *, allow_two_pos: bool
) -> tuple[list[str], list[tuple[str, str]]]:
    rem_kw = [(k, v) for k, v in kw_pairs if k != "arm"]
    rem_pos = list(pos_args)
    if rem_pos and _is_arm_token(rem_pos[0]) and (not allow_two_pos or len(rem_pos) >= 2):
        rem_pos = rem_pos[1:]
    return rem_pos, rem_kw


def _extract_grip_opening_info(
    act: _ParsedAction, *, dual_arm: bool
) -> tuple[str | None, bool]:
    kw_map = dict(act.kw_pairs)
    for key in _OPEN_KWARG_KEYS:
        if key in kw_map:
            return kw_map[key], (key == "close")
    if dual_arm:
        if "arm" in kw_map:
            return (act.pos_args[0], False) if act.pos_args else (None, False)
        return (act.pos_args[1], False) if len(act.pos_args) >= 2 else (None, False)
    rem_pos, _ = _strip_single_arm_for_action(act.pos_args, act.kw_pairs, allow_two_pos=True)
    return (rem_pos[0], False) if rem_pos else (None, False)


def _classify_grip_action(
    act: _ParsedAction, *, dual_arm: bool
) -> tuple[str | None, str | None, bool]:
    opening_expr, is_cf = _extract_grip_opening_info(act, dual_arm=dual_arm)
    static_kind = (
        _classify_static_opening(opening_expr, is_close_flag=is_cf)
        if opening_expr is not None
        else "gripper"
    )
    return static_kind, opening_expr, is_cf


def _build_grip_call(
    act: _ParsedAction, *, dual_arm: bool, override_open_var: str | None = None
) -> str:
    if dual_arm:
        work_pos = list(act.pos_args)
        work_kw = list(act.kw_pairs)
        if "arm" in dict(work_kw):
            work_kw = [
                (k, _normalize_arm_token(v) if k == "arm" else v) for k, v in work_kw
            ]
            open_idx = 0
        else:
            if work_pos:
                work_pos[0] = _normalize_arm_token(work_pos[0])
            open_idx = 1
    else:
        work_pos, work_kw = _strip_single_arm_for_action(
            act.pos_args, act.kw_pairs, allow_two_pos=True
        )
        open_idx = 0

    if override_open_var is not None:
        replaced = False
        new_kw: list[tuple[str, str]] = []
        for k, v in work_kw:
            if k in _OPEN_KWARG_KEYS:
                new_kw.append((k, override_open_var))
                replaced = True
            else:
                new_kw.append((k, v))
        new_pos = list(work_pos)
        if not replaced and open_idx < len(new_pos):
            new_pos[open_idx] = override_open_var
        formatted = [*new_pos, *(f"{k}={v}" for k, v in new_kw)]
        return f"robot.gripper({', '.join(formatted)})"

    formatted = [*work_pos, *(f"{k}={v}" for k, v in work_kw)]
    return f"robot.gripper({', '.join(formatted)})"


def _build_goto_call(act: _ParsedAction, *, dual_arm: bool) -> str:
    if dual_arm:
        if "arm" in dict(act.kw_pairs):
            arm_prefix: list[str] = []
            tgt_pos = list(act.pos_args)
            norm_kw = [
                (k, _normalize_arm_token(v) if k == "arm" else v) for k, v in act.kw_pairs
            ]
        else:
            arm_prefix = [_normalize_arm_token(act.pos_args[0])]
            tgt_pos = list(act.pos_args[1:])
            norm_kw = list(act.kw_pairs)
    else:
        arm_prefix = []
        rem_pos, norm_kw = _strip_single_arm_for_action(
            act.pos_args, act.kw_pairs, allow_two_pos=False
        )
        tgt_pos = rem_pos

    if len(tgt_pos) == 3:
        pos_out = [*arm_prefix, f"({tgt_pos[0]}, {tgt_pos[1]}, {tgt_pos[2]})"]
    else:
        pos_out = [*arm_prefix, *tgt_pos]
    formatted = [*pos_out, *(f"{k}={v}" for k, v in norm_kw)]
    return f"robot.goto({', '.join(formatted)})"


def _try_build_dual_arm_both(
    branches: list[list[_ParsedAction]], *, dual_arm: bool
) -> str | None:
    """When dual_arm=True and parallel branches are left+right single gotos, compile to robot.both(...)."""
    if not dual_arm or len(branches) != 2:
        return None
    if not all(len(b) == 1 and b[0].name == "goto" for b in branches):
        return None

    arm_targets: dict[str, tuple[str, dict[str, str]]] = {}
    for b in branches:
        act = b[0]
        kw_map = dict(act.kw_pairs)
        if "arm" in kw_map:
            raw_arm = _normalize_arm_token(kw_map["arm"])
            tgt_pos = list(act.pos_args)
            extra_kw = {k: v for k, v in act.kw_pairs if k != "arm"}
        else:
            raw_arm = _normalize_arm_token(act.pos_args[0])
            tgt_pos = list(act.pos_args[1:])
            extra_kw = dict(act.kw_pairs)

        if raw_arm in ("'left'", '"left"'):
            arm_key = "left"
        elif raw_arm in ("'right'", '"right"'):
            arm_key = "right"
        else:
            return None

        tgt_expr: str | None = None
        for tk in _TARGET_KWARG_KEYS:
            if tk in extra_kw:
                tgt_expr = extra_kw.pop(tk)
                break
        if tgt_expr is None:
            if len(tgt_pos) == 3:
                tgt_expr = f"({tgt_pos[0]}, {tgt_pos[1]}, {tgt_pos[2]})"
            elif len(tgt_pos) == 1:
                tgt_expr = tgt_pos[0]
            else:
                return None

        if arm_key in arm_targets:
            return None
        arm_targets[arm_key] = (tgt_expr, extra_kw)

    if set(arm_targets.keys()) != {"left", "right"}:
        return None
    left_tgt, left_extra = arm_targets["left"]
    right_tgt, right_extra = arm_targets["right"]
    if left_extra != right_extra:
        return None
    shared = [f"{k}={v}" for k, v in left_extra.items()]
    return f"robot.both({', '.join([f'left={left_tgt}', f'right={right_tgt}', *shared])})"


def _is_string_literal_expr(expr: str) -> str | None:
    try:
        val = ast.literal_eval(expr.strip())
    except Exception:
        return None
    return val if isinstance(val, str) else None


def _finish_call_and_should_guard(act: _ParsedAction) -> tuple[str, bool]:
    kw_map = dict(act.kw_pairs)
    if act.name == "done":
        sum_expr = (
            act.pos_args[0]
            if act.pos_args
            else kw_map.get("summary")
            or kw_map.get("message")
            or kw_map.get("result")
            or "''"
        )
        return f"__flashcua_finish__(True, {sum_expr})", True

    ok_expr = (
        act.pos_args[0]
        if len(act.pos_args) >= 1
        else kw_map.get("ok") or kw_map.get("success") or "True"
    )
    sum_expr = (
        act.pos_args[1]
        if len(act.pos_args) >= 2
        else kw_map.get("summary")
        or kw_map.get("message")
        or kw_map.get("result")
        or "''"
    )
    should_guard = True
    try:
        if ast.literal_eval(ok_expr.strip()) is False:
            should_guard = False
    except Exception:
        pass
    return f"__flashcua_finish__({ok_expr}, {sum_expr})", should_guard


# ---------------------------------------------------------------------------
# 4. Guard Formatting, Shadow Rebind Preservation & Preprocessing
# ---------------------------------------------------------------------------


def _guard_cond_and_msg(
    var: str,
    kind: str,
    *,
    label: str | None = None,
) -> tuple[str, str]:
    err_label = var if label is None else label
    if kind in ("find", "measure"):
        cond = (
            f'({var}.ok if hasattr({var}, "ok") else '
            f'(len({var}) > 0 if hasattr({var}, "__len__") else bool({var})))'
        )
        msg = json.dumps(f"FlashCUA guard failed: {err_label}")
    elif kind == "gripper_close":
        cond = (
            f'({var}.ok if hasattr({var}, "ok") else bool({var})) and '
            f'bool(getattr({var}, "holding", False))'
        )
        msg = json.dumps(f"FlashCUA guard failed: {err_label} not holding")
    elif kind.startswith("gripper_hold:"):
        hold_var = kind.split(":", 1)[1]
        cond = (
            f'({var}.ok if hasattr({var}, "ok") else bool({var})) and '
            f'(bool(getattr({var}, "holding", False)) if {hold_var} else True)'
        )
        msg = json.dumps(f"FlashCUA guard failed: {err_label} not holding")
    elif kind.startswith("gripper_dyn_close:"):
        close_var = kind.split(":", 1)[1]
        is_close_expr = _build_dynamic_gripper_close_expr(close_var, is_close_flag=True)
        cond = (
            f'({var}.ok if hasattr({var}, "ok") else bool({var})) and '
            f'(bool(getattr({var}, "holding", False)) if ({is_close_expr}) else True)'
        )
        msg = json.dumps(f"FlashCUA guard failed: {err_label} not holding")
    elif kind.startswith("gripper_dyn:"):
        open_var = kind.split(":", 1)[1]
        is_close_expr = _build_dynamic_gripper_close_expr(open_var, is_close_flag=False)
        cond = (
            f'({var}.ok if hasattr({var}, "ok") else bool({var})) and '
            f'(bool(getattr({var}, "holding", False)) if ({is_close_expr}) else True)'
        )
        msg = json.dumps(f"FlashCUA guard failed: {err_label} not holding")
    else:
        cond = f'({var}.ok if hasattr({var}, "ok") else bool({var}))'
        msg = json.dumps(f"FlashCUA guard failed: {err_label}")
    return cond, msg


def _format_guard(
    var: str,
    kind: str,
    indent: str,
    *,
    cond_expr: str | None = None,
    label: str | None = None,
) -> str:
    cond, msg = _guard_cond_and_msg(var, kind, label=label)
    if cond_expr:
        return f"{indent}if ({cond_expr}) and not ({cond}): raise RuntimeError({msg})"
    return f"{indent}if not ({cond}): raise RuntimeError({msg})"


def _replace_flashcua_spans_with_placeholders(
    line: str, blocks: Sequence[tuple[int, int, str]]
) -> tuple[str, list[str]]:
    """Replace «...» spans on a single line with valid Python identifier placeholders."""
    parts: list[str] = []
    ph_names: list[str] = []
    cursor = 0
    for idx, (b_start, b_end, _) in enumerate(blocks):
        ph = f"__fc_ph_{idx}__"
        parts.append(line[cursor:b_start])
        parts.append(ph)
        ph_names.append(ph)
        cursor = b_end
    parts.append(line[cursor:])
    return "".join(parts), ph_names


def _split_top_level_semicolons(line: str) -> list[str]:
    """Split a physical line on `;` outside Python strings, comments, delimiters, and «...»."""
    parts: list[str] = []
    n = len(line)
    i = 0
    start = 0
    in_quote: str | None = None
    escape = False
    delim_depth = 0
    fc_depth = 0
    while i < n:
        handled, next_i, in_quote, escape, hit_comment = _consume_string_or_comment_step(
            line, i, in_quote, escape, stop_at_comment=True
        )
        if hit_comment:
            break
        if handled:
            i = next_i
            continue
        ch = line[i]
        if ch == "«":
            fc_depth += 1
        elif ch == "»" and fc_depth > 0:
            fc_depth -= 1
        elif fc_depth == 0:
            if ch in _DELIM_PAIRS:
                delim_depth += 1
            elif ch in (")", "]", "}"):
                delim_depth = max(0, delim_depth - 1)
            elif ch == ";" and delim_depth == 0:
                seg = line[start:i].strip()
                if seg:
                    parts.append(seg)
                start = i + 1
        i += 1
    tail = line[start:].strip()
    if tail:
        parts.append(tail)
    return parts


_COMPOUND_LINE_HEAD_RE = re.compile(
    r"^(?:async\s+(?:def|for|with)|if|elif|else|for|while|with|try|except|finally|def|class)\b"
)


def _expand_suites_and_semicolons(raw_lines: Sequence[str]) -> list[str]:
    """Expand top-level `;` statements and single-line compound suites (`if cond: «...»`)."""
    out: list[str] = []
    in_quote: str | None = None
    delim_depth = 0
    for ln in raw_lines:
        if "\n" in ln and "«" in ln:
            out.append(ln)
            continue
        if delim_depth > 0 or in_quote is not None:
            delim_depth, in_quote = _delim_balance_state(ln, in_quote, initial_depth=delim_depth)
            out.append(ln)
            continue
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            out.append(ln)
            continue
        indent = ln[: len(ln) - len(ln.lstrip())]

        # Check for single-line compound suite (`if close: r = «grip!0»` / `else: r = None`).
        expanded_suite = False
        if _COMPOUND_LINE_HEAD_RE.match(stripped):
            n = len(stripped)
            i = 0
            q: str | None = None
            esc = False
            d = 0
            fc = 0
            colon_idx = -1
            while i < n:
                handled, next_i, q, esc, hit_comment = _consume_string_or_comment_step(
                    stripped, i, q, esc, stop_at_comment=True
                )
                if hit_comment:
                    break
                if handled:
                    i = next_i
                    continue
                ch = stripped[i]
                if ch == "«":
                    fc += 1
                elif ch == "»" and fc > 0:
                    fc -= 1
                elif fc == 0:
                    if ch in _DELIM_PAIRS:
                        d += 1
                    elif ch in (")", "]", "}"):
                        d = max(0, d - 1)
                    elif ch == ":" and d == 0:
                        colon_idx = i
                        break
                i += 1
            if colon_idx != -1:
                after_colon = stripped[colon_idx + 1 :].strip()
                if after_colon and not after_colon.startswith("#"):
                    header = stripped[: colon_idx + 1]
                    suite_stmts = _split_top_level_semicolons(after_colon)
                    if suite_stmts:
                        out.append(f"{indent}{header}")
                        for st in suite_stmts:
                            out.append(f"{indent}    {st}")
                        expanded_suite = True
        if expanded_suite:
            continue

        segs = _split_top_level_semicolons(stripped)
        if len(segs) > 1:
            for seg in segs:
                out.append(f"{indent}{seg}")
            continue

        delim_depth, in_quote = _delim_balance_state(ln, None, initial_depth=0)
        out.append(ln)
    return out


def _join_multiline_flashcua_blocks(raw_lines: list[str]) -> list[str]:
    """Join lines spanning a multiline «...» block OR unclosed (...) containing «...»."""
    joined: list[str] = []
    idx = 0
    n = len(raw_lines)
    in_quote: str | None = None

    while idx < n:
        ln = raw_lines[idx]
        if in_quote is not None:
            _, in_quote = _scan_flashcua_blocks_stateful(ln, in_quote, strict_unclosed=False)
            joined.append(ln)
            idx += 1
            continue
        if "«" in ln:
            try:
                _, next_quote = _scan_flashcua_blocks_stateful(ln, None, strict_unclosed=True)
                in_quote = next_quote
                d_depth, d_quote = _delim_balance_state(ln, None, initial_depth=0)
                if d_depth > 0 and d_quote is None:
                    buf = ln
                    j = idx + 1
                    cur_depth = d_depth
                    cur_q = d_quote
                    while j < n and cur_depth > 0:
                        nxt = raw_lines[j].strip()
                        buf = f"{buf} {nxt}" if nxt else buf
                        cur_depth, cur_q = _delim_balance_state(
                            raw_lines[j], cur_q, initial_depth=cur_depth
                        )
                        j += 1
                    if cur_depth == 0:
                        _, in_quote = _scan_flashcua_blocks_stateful(
                            buf, None, strict_unclosed=True
                        )
                        joined.append(buf)
                        idx = j
                        continue
                joined.append(ln)
                idx += 1
                continue
            except ValueError as exc:
                if "Unterminated FlashCUA block" not in str(exc):
                    raise
                buf = ln
                is_py_multi = "«py!" in ln.replace(" ", "") or re.search(r"«\s*py!", ln) is not None
                j = idx + 1
                closed = False
                while j < n:
                    if is_py_multi:
                        buf = f"{buf}\n{raw_lines[j]}"
                    else:
                        nxt = raw_lines[j].strip()
                        buf = f"{buf} {nxt}" if nxt else buf
                    j += 1
                    try:
                        _, next_quote = _scan_flashcua_blocks_stateful(
                            buf, None, strict_unclosed=True
                        )
                        in_quote = next_quote
                        closed = True
                        break
                    except ValueError as inner_exc:
                        if "Unterminated FlashCUA block" not in str(inner_exc):
                            raise
                if closed:
                    joined.append(buf)
                    idx = j
                    continue

        # Also join `r = (\n    «grip!0»\n)` when an unclosed `(`/ `[`/`{` wraps a subsequent `«...»`.
        d_depth, d_quote = _delim_balance_state(ln, None, initial_depth=0)
        if d_depth > 0 and d_quote is None:
            buf = ln
            j = idx + 1
            cur_depth = d_depth
            cur_q = d_quote
            saw_fc = False
            while j < n and (cur_depth > 0 or cur_q is not None):
                nxt_raw = raw_lines[j]
                if "«" in nxt_raw or "»" in nxt_raw:
                    saw_fc = True
                nxt = nxt_raw.strip()
                buf = f"{buf} {nxt}" if nxt else buf
                cur_depth, cur_q = _delim_balance_state(
                    nxt_raw, cur_q, initial_depth=cur_depth
                )
                j += 1
            if saw_fc and cur_depth == 0 and cur_q is None:
                try:
                    _, in_quote = _scan_flashcua_blocks_stateful(
                        buf, None, strict_unclosed=True
                    )
                    joined.append(buf)
                    idx = j
                    continue
                except ValueError:
                    pass

        _, in_quote = _scan_flashcua_blocks_stateful(ln, None, strict_unclosed=False)
        joined.append(ln)
        idx += 1
    return joined


def _wrap_header_for_ast(src: str) -> str:
    """Wrap continuation headers (`elif`, `else:`, `except`, `finally:`) so `ast.parse` succeeds."""
    s = src.strip()
    base = f"{s}\n    pass" if s.endswith(":") else s
    if s.startswith(("elif ", "else:")):
        return f"if False:\n    pass\n{base}"
    if s.startswith(("except:", "except ", "finally:")):
        return f"try:\n    pass\n{base}"
    return base


def _preprocess_flashcua_text(text: str) -> str:
    """Strip <think>/markdown fences and isolate Python + «...» lines from raw prose."""
    cleaned = _strip_think_tags_outside_strings(text)
    raw_lines = _expand_suites_and_semicolons(
        _join_multiline_flashcua_blocks(cleaned.splitlines())
    )

    lines_out: list[str] = []
    in_fence = False
    has_fence = any(_FENCE_RE.match(ln) for ln in raw_lines)
    in_quote: str | None = None
    py_delim_depth = 0

    for ln in raw_lines:
        if py_delim_depth > 0 or in_quote is not None:
            py_delim_depth, in_quote = _delim_balance_state(
                ln, in_quote, initial_depth=py_delim_depth
            )
            lines_out.append(ln)
            continue
        if _FENCE_RE.match(ln):
            in_fence = not in_fence
            continue
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            lines_out.append(ln)
            continue

        blocks, next_quote = _scan_flashcua_blocks_stateful(ln, None, strict_unclosed=False)
        if blocks:
            in_quote = next_quote
            ph_line, _ = _replace_flashcua_spans_with_placeholders(ln, blocks)
            parse_src = _wrap_header_for_ast(ph_line)
            valid_python_with_fc = False
            try:
                ast.parse(parse_src)
                valid_python_with_fc = True
            except SyntaxError:
                valid_python_with_fc = False

            if valid_python_with_fc:
                lines_out.append(ln)
                continue

            prefix = ln[: blocks[0][0]].strip()
            suffix = ln[blocks[-1][1] :].strip()
            if (
                prefix
                and not re.match(r"^(?:[A-Za-z_][A-Za-z0-9_]*\s*(?::[^=]+)?=\s*)+$", prefix)
                and not prefix.endswith(("=", "(", "[", "{", ",", ":"))
            ):
                indent = ln[: len(ln) - len(ln.lstrip())]
                rebuilt = " ; ".join(f"«{b[2]}»" for b in blocks)
                lines_out.append(f"{indent}{rebuilt}")
            elif suffix and not suffix.startswith(("#", ")", "]", "}", ",", ".")):
                indent = ln[: len(ln) - len(ln.lstrip())]
                lines_out.append(f"{indent}{ln[blocks[0][0] : blocks[-1][1]]}")
            else:
                lines_out.append(ln)
            continue

        py_delim_depth, in_quote = _delim_balance_state(ln, None, initial_depth=0)
        if has_fence and not in_fence:
            lines_out.append(f"# {stripped}")
            continue
        if stripped.endswith(":") and _COMPOUND_LINE_HEAD_RE.match(stripped):
            lines_out.append(ln)
            continue
        try:
            ast.parse(stripped)
            lines_out.append(ln)
        except SyntaxError:
            if py_delim_depth > 0 or in_quote is not None or stripped.startswith((")", "]", "}", ",", ".")):
                lines_out.append(ln)
            else:
                lines_out.append(f"# {stripped}")

    return "\n".join(lines_out)


# ---------------------------------------------------------------------------
# 5. Compiler-Owned Chunk Tracking & Fail-Fast Guard Injection
# ---------------------------------------------------------------------------


class _TrackedOutLines(list[str]):
    """Output line buffer preserving owning input chunk index on append/insert."""

    def __init__(self) -> None:
        super().__init__()
        self.owners: list[int] = []
        self.active_owner: int = 0

    def append(self, item: str) -> None:
        super().append(item)
        self.owners.append(self.active_owner)

    def extend(self, items: Iterable[str]) -> None:  # type: ignore[override]
        for item in items:
            self.append(item)

    def insert_owned(self, index: int, item: str, owner: int | None = None) -> None:
        super().insert(index, item)
        self.owners.insert(index, self.active_owner if owner is None else owner)


def _delim_balance_state(
    text: str,
    in_quote: str | None = None,
    *,
    initial_depth: int = 0,
) -> tuple[int, str | None]:
    depth = initial_depth
    n = len(text)
    i = 0
    escape = False
    while i < n:
        handled, next_i, in_quote, escape, hit_comment = _consume_string_or_comment_step(
            text, i, in_quote, escape, stop_at_comment=True
        )
        if hit_comment:
            break
        if handled:
            i = next_i
            continue
        ch = text[i]
        if ch in _DELIM_PAIRS:
            depth += 1
        elif ch in (")", "]", "}"):
            depth = max(0, depth - 1)
        i += 1
    if in_quote in ("'", '"') and not escape:
        in_quote = None
    return depth, in_quote


def _extract_assigned_names(stmt_code: str) -> set[str]:
    src = stmt_code.strip()
    if not src:
        return set()
    parse_src = f"{src}\n    pass" if src.endswith(":") else src
    try:
        tree = ast.parse(parse_src)
    except SyntaxError:
        return set()
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
    }


def _extract_read_names(stmt_code: str) -> set[str]:
    src = stmt_code.strip()
    if not src:
        return set()
    parse_src = f"{src}\n    pass" if src.endswith(":") else src
    try:
        tree = ast.parse(parse_src)
    except SyntaxError:
        return set()
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }


def _has_unclosed_flashcua_in_text(text: str) -> bool:
    """Return True if text has an unclosed '«' outside Python strings/comments."""
    try:
        _, _ = _scan_flashcua_blocks_stateful(text, None, strict_unclosed=True)
        return False
    except ValueError as exc:
        if "Unterminated FlashCUA block" in str(exc):
            return True
        raise


def compile_cumulative_statements(
    statements: Sequence[str],
    *,
    dual_arm: bool,
    auto_print_unbound: bool = False,
    soft_guards: bool = False,
) -> list[str]:
    """Compile cumulative statements with compiler-owned boundary tracking."""
    if not statements:
        return []
    if len(statements) == 1:
        return [
            compile_ril_or_python(
                statements[0],
                dual_arm=dual_arm,
                auto_print_unbound=auto_print_unbound,
                soft_guards=soft_guards,
            )
        ]
    cleaned_inputs = [_strip_think_tags_outside_strings(str(s)) for s in statements]
    if not any(contains_flashcua_blocks(s) for s in cleaned_inputs):
        for s in cleaned_inputs:
            if _has_unclosed_flashcua_in_text(s):
                raise ValueError(f"Unterminated FlashCUA block in statement: {s!r}")
        return [str(s) for s in statements]
    norm_chunks = [
        _preprocess_flashcua_text(s) if contains_flashcua_blocks(s) else str(s)
        for s in cleaned_inputs
    ]
    return _compile_statement_chunks(
        norm_chunks,
        dual_arm=dual_arm,
        auto_print_unbound=auto_print_unbound,
        soft_guards=soft_guards,
    )


def compile_ril_or_python(
    code_or_text: str,
    *,
    dual_arm: bool,
    auto_print_unbound: bool = False,
    soft_guards: bool = False,
) -> str:
    """Compile FlashCUA «...» action blocks (or pass pure Python unchanged)."""
    if not code_or_text:
        return code_or_text
    cleaned = _strip_think_tags_outside_strings(code_or_text)
    if not contains_flashcua_blocks(cleaned):
        if _has_unclosed_flashcua_in_text(cleaned):
            raise ValueError(f"Unterminated FlashCUA block in input: {code_or_text!r}")
        if cleaned != code_or_text and "<think>" in code_or_text.lower():
            # An unterminated or outer <think> block wrapped «...» so it was stripped cleanly.
            return cleaned
        return code_or_text

    normalized = _preprocess_flashcua_text(cleaned)
    compiled_chunks = _compile_statement_chunks(
        [normalized],
        dual_arm=dual_arm,
        auto_print_unbound=auto_print_unbound,
        soft_guards=soft_guards,
    )
    result = compiled_chunks[0] if compiled_chunks else ""
    if code_or_text.endswith("\n") and not result.endswith("\n"):
        result += "\n"
    return result


def _merge_guard_kind(outer_kind: str, new_kind: str) -> str:
    if outer_kind == new_kind:
        return outer_kind
    if new_kind.startswith(("gripper_dyn:", "gripper_dyn_close:", "gripper_hold:")):
        return new_kind
    if outer_kind.startswith(("gripper_dyn:", "gripper_dyn_close:", "gripper_hold:")):
        return outer_kind
    if outer_kind == "gripper_close" or new_kind == "gripper_close":
        return "gripper_close"
    if new_kind in ("motion", "gripper") and outer_kind in ("find", "measure", "to_world"):
        return new_kind
    return outer_kind


def _outer_open_init(outer_kind: str | None) -> str:
    """Return initial opening literal/expr matching an outer guard kind."""
    if outer_kind == "gripper_close":
        return "0"
    if outer_kind in ("gripper", "motion", "find", "measure", "to_world"):
        return "1"
    if outer_kind and outer_kind.startswith("gripper_dyn:"):
        return outer_kind.split(":", 1)[1]
    if outer_kind and outer_kind.startswith("gripper_dyn_close:"):
        cv = outer_kind.split(":", 1)[1]
        return f"(0 if ({_build_dynamic_gripper_close_expr(cv, is_close_flag=True)}) else 1)"
    if outer_kind and outer_kind.startswith("gripper_hold:"):
        hv = outer_kind.split(":", 1)[1]
        return f"(0 if {hv} else 1)"
    return "None"


def _parse_flashcua_assignment_targets(
    raw_line: str,
    blocks: Sequence[tuple[int, int, str]],
) -> list[str] | None:
    """Return assigned variable names if line is `x = «...»`, `x = («...»)`, `x: T = «...»`, or `x = y = «...»`."""
    if len(blocks) != 1:
        return None
    ph_line, ph_names = _replace_flashcua_spans_with_placeholders(raw_line, blocks)
    src = ph_line.strip()
    if not src or src.endswith(":"):
        return None
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    if len(tree.body) != 1:
        return None
    stmt = tree.body[0]
    ph_id = ph_names[0]
    if isinstance(stmt, ast.Assign):
        if not isinstance(stmt.value, ast.Name) or stmt.value.id != ph_id:
            return None
        if all(isinstance(t, ast.Name) for t in stmt.targets):
            return [t.id for t in stmt.targets]  # type: ignore[union-attr]
        return None
    if isinstance(stmt, ast.AnnAssign):
        if (
            isinstance(stmt.target, ast.Name)
            and isinstance(stmt.value, ast.Name)
            and stmt.value.id == ph_id
            and ph_id not in ast.unparse(stmt.annotation)
        ):
            return [stmt.target.id]
    return None


def _analyze_inline_flashcua_contexts(
    raw_line: str,
    blocks: Sequence[tuple[int, int, str]],
) -> dict[int, tuple[bool, bool, str]]:
    """Return per-block `(is_lazy, is_cond_test, tested_attr)` from AST of placeholder line."""
    ph_line, ph_names = _replace_flashcua_spans_with_placeholders(raw_line, blocks)
    parse_src = _wrap_header_for_ast(ph_line)
    default_ctx = {idx: (True, False, "") for idx in range(len(blocks))}
    try:
        tree = ast.parse(parse_src)
    except SyntaxError:
        return default_ctx
    if not tree.body:
        return default_ctx

    parent_map: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[id(child)] = parent

    contexts: dict[int, tuple[bool, bool, str]] = {}
    name_to_idx = {ph: idx for idx, ph in enumerate(ph_names)}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Name) or node.id not in name_to_idx:
            continue
        idx = name_to_idx[node.id]
        is_lazy = False
        is_cond_test = False
        tested_attr = ""

        p = parent_map.get(id(node))
        if isinstance(p, ast.Attribute) and p.value is node:
            tested_attr = p.attr

        cur: ast.AST = node
        while id(cur) in parent_map:
            par = parent_map[id(cur)]
            if isinstance(par, (ast.BoolOp, ast.IfExp, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                is_lazy = True
            if isinstance(par, (ast.If, ast.While, ast.IfExp)) and par.test is cur:
                is_cond_test = True
            elif isinstance(par, ast.UnaryOp) and isinstance(par.op, ast.Not):
                up = parent_map.get(id(par))
                if isinstance(up, (ast.If, ast.While, ast.IfExp)) and up.test is par:
                    is_cond_test = True
            elif isinstance(par, ast.BoolOp):
                is_cond_test = is_cond_test or any(
                    isinstance(parent_map.get(id(par)), cls) and getattr(parent_map.get(id(par)), "test", None) is par
                    for cls in (ast.If, ast.While, ast.IfExp)
                )
            cur = par
        contexts[idx] = (is_lazy, is_cond_test, tested_attr)

    for idx in range(len(blocks)):
        contexts.setdefault(idx, (False, False, ""))
    return contexts


def _normalize_world_pair_expr(expr: str) -> str:
    """Normalize flat 3-tuple pair=('cam', u, v) -> ('cam', (u, v)) for robot.to_world."""
    s = expr.strip()
    try:
        tree = ast.parse(s, mode="eval")
        node = tree.body
        if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 3:
            c_src = ast.unparse(node.elts[0])
            u_src = ast.unparse(node.elts[1])
            v_src = ast.unparse(node.elts[2])
            return f"({_normalize_cam_token(c_src)}, ({u_src}, {v_src}))"
    except Exception:
        pass
    return expr


def _inline_action_expr(
    act: _ParsedAction,
    *,
    dual_arm: bool,
    allow_ok_short_circuit: bool,
) -> str:
    """Compile one inline FlashCUA action into an expression with fail-fast runtime guard."""
    if act.name == "find":
        formatted = [*act.pos_args, *(f"{k}={v}" for k, v in act.kw_pairs)]
        call = f"robot.find({', '.join(formatted)})"
        if allow_ok_short_circuit:
            return call
        cond, msg = _guard_cond_and_msg("_fc_v", "find", label=f"find({', '.join(formatted)})")
        return f"(lambda _fc_v: _fc_v if ({cond}) else (_ for _ in ()).throw(RuntimeError({msg})))({call})"

    if act.name == "measure":
        kw_map = dict(act.kw_pairs)
        if not act.pos_args and not act.kw_pairs:
            raise ValueError("Inline bare measure! is not supported outside sequential chaining")
        if len(act.pos_args) == 1 and not act.kw_pairs:
            str_q = _is_string_literal_expr(act.pos_args[0])
            if str_q is not None:
                f_cond, f_msg = _guard_cond_and_msg("_fc_f", "find", label=f"measure {act.pos_args[0]}")
                call = (
                    f"(lambda _fc_f: robot.measure((_fc_f[0] if (hasattr(_fc_f, '__getitem__') and not hasattr(_fc_f, 'xyz')) else _fc_f)) "
                    f"if ({f_cond}) else "
                    f"(lambda _fc_f2: robot.measure((_fc_f2[0] if (hasattr(_fc_f2, '__getitem__') and not hasattr(_fc_f2, 'xyz')) else _fc_f2)) "
                    f"if ({_guard_cond_and_msg('_fc_f2', 'find', label=f'measure {act.pos_args[0]}')[0]}) "
                    f"else (_ for _ in ()).throw(RuntimeError({f_msg})))(robot.find('wrist', {act.pos_args[0]})))"
                    f"(robot.find('agentview', {act.pos_args[0]}))"
                )
            else:
                call = f"robot.measure({act.pos_args[0]})"
        elif len(act.pos_args) == 3 and not act.kw_pairs:
            call = f"robot.measure(({act.pos_args[0]}, ({act.pos_args[1]}, {act.pos_args[2]})))"
        elif len(act.pos_args) == 2 and not act.kw_pairs:
            call = f"robot.measure(({act.pos_args[0]}, {act.pos_args[1]}))"
        elif "target" in kw_map:
            call = f"robot.measure({kw_map['target']})"
        else:
            cam_expr = act.pos_args[0] if act.pos_args else kw_map.get("cam") or kw_map.get("camera")
            uv_expr = act.pos_args[1] if len(act.pos_args) >= 2 else kw_map.get("uv") or kw_map.get("xy") or kw_map.get("pixel")
            call = f"robot.measure(({cam_expr}, {uv_expr}))"
        if allow_ok_short_circuit:
            return call
        cond, msg = _guard_cond_and_msg("_fc_v", "measure", label="measure")
        return f"(lambda _fc_v: _fc_v if ({cond}) else (_ for _ in ()).throw(RuntimeError({msg})))({call})"

    if act.name == "world":
        norm_kws = [
            (k, _normalize_world_pair_expr(v) if k == "pair" else v)
            for k, v in act.kw_pairs
        ]
        if len(act.pos_args) == 3:
            extra_kw = [f"{k}={v}" for k, v in norm_kws]
            call = f"robot.to_world({', '.join([act.pos_args[0], f'({act.pos_args[1]}, {act.pos_args[2]})', *extra_kw])})"
        else:
            formatted = [*act.pos_args, *(f"{k}={v}" for k, v in norm_kws)]
            call = f"robot.to_world({', '.join(formatted)})"
        if allow_ok_short_circuit:
            return call
        cond, msg = _guard_cond_and_msg("_fc_v", "to_world", label="world")
        return f"(lambda _fc_v: _fc_v if ({cond}) else (_ for _ in ()).throw(RuntimeError({msg})))({call})"

    if act.name == "look":
        if len(act.pos_args) == 5 and not act.kw_pairs:
            call = f"robot.look({act.pos_args[0]}, ({', '.join(act.pos_args[1:])}))"
        else:
            formatted = [*act.pos_args, *(f"{k}={v}" for k, v in act.kw_pairs)]
            call = f"robot.look({', '.join(formatted)})"
        return call

    if act.name == "state":
        return "robot.state()"

    if act.name in ("cont", "abort"):
        return "None"

    if act.name == "sync":
        return "robot.wait(0)"

    if act.name == "wait":
        formatted = [*act.pos_args, *(f"{k}={v}" for k, v in act.kw_pairs)]
        return f"robot.wait({', '.join(formatted)})"

    if act.name == "home":
        pos_norm = [_normalize_arm_token(a) if _is_arm_token(a) else a for a in act.pos_args]
        kw_norm = [(k, _normalize_arm_token(v) if k == "arm" else v) for k, v in act.kw_pairs]
        formatted = [*pos_norm, *(f"{k}={v}" for k, v in kw_norm)]
        return f"robot.home({', '.join(formatted)})"

    if act.name in ("arc", "drive", "camera", "to_pixel", "push_arc", "rim_pick"):
        formatted = [*act.pos_args, *(f"{k}={v}" for k, v in act.kw_pairs)]
        return f"robot.{act.name}({', '.join(formatted)})"

    if act.name in ("finish", "done"):
        call, _ = _finish_call_and_should_guard(act)
        return call

    if act.name == "goto":
        call = _build_goto_call(act, dual_arm=dual_arm)
        if allow_ok_short_circuit:
            return call
        cond, msg = _guard_cond_and_msg("_fc_v", "motion", label="goto")
        return f"(lambda _fc_v: _fc_v if ({cond}) else (_ for _ in ()).throw(RuntimeError({msg})))({call})"

    if act.name == "grip":
        static_kind, open_expr, is_cf = _classify_grip_action(act, dual_arm=dual_arm)
        if static_kind is None and open_expr is not None:
            call = _build_grip_call(act, dual_arm=dual_arm, override_open_var="_fc_o")
            g_kind = "gripper_dyn_close:_fc_o" if is_cf else "gripper_dyn:_fc_o"
            cond, msg = _guard_cond_and_msg("_fc_v", g_kind, label="grip")
            if allow_ok_short_circuit:
                cond = f'(not bool(getattr(_fc_v, "ok", False))) or ({cond})'
            inner = f"(lambda _fc_v: _fc_v if ({cond}) else (_ for _ in ()).throw(RuntimeError({msg})))({call})"
            return f"(lambda _fc_o: {inner})({open_expr})"
        call = _build_grip_call(act, dual_arm=dual_arm)
        g_kind = static_kind or "gripper"
        cond, msg = _guard_cond_and_msg("_fc_v", g_kind, label="grip")
        if allow_ok_short_circuit:
            if g_kind == "gripper":
                return call
            cond = f'(not bool(getattr(_fc_v, "ok", False))) or ({cond})'
        return f"(lambda _fc_v: _fc_v if ({cond}) else (_ for _ in ()).throw(RuntimeError({msg})))({call})"

    raise ValueError(f"Unsupported FlashCUA action {act.name!r}")


def _compile_statement_chunks(
    chunks: Sequence[str],
    *,
    dual_arm: bool,
    auto_print_unbound: bool = False,
    soft_guards: bool = False,
) -> list[str]:
    """Compile chunks of FlashCUA/Python lines into guarded HexaShell Python."""
    lines_with_owner: list[tuple[int, str]] = []
    for chunk_idx, chunk in enumerate(chunks):
        expanded_chunk = _expand_suites_and_semicolons(
            _join_multiline_flashcua_blocks(chunk.splitlines())
        )
        for ln in expanded_chunk:
            lines_with_owner.append((chunk_idx, ln))

    out_lines = _TrackedOutLines()
    # var -> [(kind, indent_len, cond_expr_or_None)]
    pending_vars: dict[str, list[tuple[str, int, str | None]]] = {}
    guard_labels: dict[str, str] = {}
    shadowed_vars: dict[str, int] = {}
    branch_guarded: set[str] = set()
    branch_exec_flags: dict[str, str] = {}
    branch_hold_flags: dict[str, str] = {}
    branch_keep_flags: dict[str, str] = {}
    branch_open_vars: dict[tuple[str, int], tuple[str, str]] = {}
    branch_kind_history: dict[str, set[str]] = {}
    branch_initial_outer: dict[str, tuple[str, int, str | None] | None] = {}
    branch_set_locs: dict[str, list[tuple[int, int]]] = {}
    branch_close_locs: dict[str, list[tuple[int, int]]] = {}
    branch_open_update_locs: dict[str, list[tuple[int, int, str]]] = {}
    current_chain_promoted: set[str] = set()
    last_find_by_scope: dict[int, str] = {}
    branch_header_stack: list[tuple[int, int]] = []
    scope_header_stack: list[int] = []
    loop_header_stack: list[list[Any]] = []

    seen_identifiers: set[str] = set()
    generated_temp_vars: set[str] = set()
    tmp_counter = 0
    res_counter = 0
    open_counter = 0
    set_counter = 0
    hold_counter = 0
    keep_counter = 0
    par_counter = 0
    in_quote: str | None = None
    delim_depth = 0

    def _next_unique_name(prefix: str, counter: int) -> tuple[str, int]:
        idx = counter
        while True:
            cand = f"{prefix}{idx}"
            idx += 1
            if cand not in seen_identifiers:
                seen_identifiers.add(cand)
                generated_temp_vars.add(cand)
                return cand, idx

    def _current_scope_floor() -> int:
        return scope_header_stack[-1] if scope_header_stack else -1

    def _current_branch_floor() -> int:
        loop_floor = loop_header_stack[-1][0] if loop_header_stack else -1
        return max(_current_scope_floor(), loop_floor)

    def _active_branch_root(indent_len: int) -> int | None:
        branch_floor = _current_branch_floor()
        for h_ind, _ in branch_header_stack:
            if branch_floor < h_ind < indent_len:
                return h_ind
        return None

    def _clear_var_branch_state(var_name: str) -> None:
        branch_exec_flags.pop(var_name, None)
        branch_hold_flags.pop(var_name, None)
        branch_keep_flags.pop(var_name, None)
        branch_kind_history.pop(var_name, None)
        branch_initial_outer.pop(var_name, None)
        branch_set_locs.pop(var_name, None)
        branch_close_locs.pop(var_name, None)
        branch_open_update_locs.pop(var_name, None)
        for key in [k for k in branch_open_vars if k[0] == var_name]:
            del branch_open_vars[key]

    def _clear_ended_chain_state() -> None:
        current_chain_promoted.clear()
        branch_exec_flags.clear()
        branch_hold_flags.clear()
        branch_keep_flags.clear()
        branch_kind_history.clear()
        branch_initial_outer.clear()
        branch_set_locs.clear()
        branch_close_locs.clear()
        branch_open_update_locs.clear()
        branch_open_vars.clear()

    def _emit_guard(
        var: str, kind: str, ind_str: str, *, cond_expr: str | None = None
    ) -> str:
        return _format_guard(
            var, kind, ind_str, cond_expr=cond_expr, label=guard_labels.get(var)
        )

    def _shift_loc_list(locs: dict[str, list[tuple[int, int]]], insert_idx: int) -> None:
        for lst in locs.values():
            for pos, (o_idx, b_ind) in enumerate(lst):
                if o_idx >= insert_idx:
                    lst[pos] = (o_idx + 1, b_ind)

    def _shift_open_locs(locs: dict[str, list[tuple[int, int, str]]], insert_idx: int) -> None:
        for lst in locs.values():
            for pos, (o_idx, b_ind, val) in enumerate(lst):
                if o_idx >= insert_idx:
                    lst[pos] = (o_idx + 1, b_ind, val)

    def _insert_at_out_idx(insert_idx: int, line_to_insert: str) -> None:
        owner = (
            out_lines.owners[insert_idx]
            if 0 <= insert_idx < len(out_lines.owners)
            else out_lines.active_owner
        )
        out_lines.insert_owned(insert_idx, line_to_insert, owner=owner)
        for pos, (h_ind, h_idx) in enumerate(branch_header_stack):
            if h_idx >= insert_idx:
                branch_header_stack[pos] = (h_ind, h_idx + 1)
        for lp in loop_header_stack:
            if lp[3] >= insert_idx:
                lp[3] += 1
        _shift_loc_list(branch_set_locs, insert_idx)
        _shift_loc_list(branch_close_locs, insert_idx)
        _shift_open_locs(branch_open_update_locs, insert_idx)

    def _insert_before_branch_root(target_indent: int, stmt: str) -> bool:
        branch_floor = _current_branch_floor()
        for h_ind, h_idx in branch_header_stack:
            if branch_floor < h_ind < target_indent:
                _insert_at_out_idx(h_idx, f"{' ' * h_ind}{stmt}")
                return True
        return False

    def _insert_before_branch_or_loop(outer_ind: int, target_indent: int, stmt: str) -> bool:
        if _insert_before_branch_root(target_indent, stmt):
            return True
        scope_floor = _current_scope_floor()
        for lp in loop_header_stack:
            lp_ind, _, _, lp_idx = lp
            if scope_floor < lp_ind < target_indent and lp_ind >= outer_ind:
                _insert_at_out_idx(lp_idx, f"{' ' * lp_ind}{stmt}")
                return True
        return False

    def _flush_pending_for_motion(
        indent: str,
        indent_len: int,
        *,
        specific_vars: set[str] | None = None,
        into: list[str] | None = None,
        consume_all: bool = False,
    ) -> None:
        if soft_guards and specific_vars is None:
            return
        dest = out_lines if into is None else into
        in_branch_chain = bool(current_chain_promoted) and _active_branch_root(indent_len) is not None
        for var in list(pending_vars.keys()):
            if specific_vars is not None and var not in specific_vars:
                continue
            if specific_vars is None and in_branch_chain and var in current_chain_promoted:
                # Sibling branch variables promoted from earlier `if`/`elif` are mutually exclusive
                # with this `elif`/`else` branch; do not emit spurious guard inside sibling.
                continue
            stack = pending_vars[var]
            if not stack:
                continue
            kind, v_ind, cond_expr = stack[-1]
            if v_ind > indent_len:
                continue
            if specific_vars is None and kind in ("find", "measure", "to_world"):
                if not var.startswith(("_fc_tmp_", "_fc_res_", "_fc_expr_")):
                    continue
            eff_cond = cond_expr
            if var in branch_keep_flags and eff_cond is not None:
                eff_cond = f"(({eff_cond}) and {branch_keep_flags[var]})"
            dest.append(_emit_guard(var, kind, indent, cond_expr=eff_cond))
            if consume_all or indent_len <= v_ind:
                stack.pop()
                if not stack:
                    del pending_vars[var]
                    guard_labels.pop(var, None)
                    _clear_var_branch_state(var)

    def _preserve_pending_rebind(
        names_to_save: set[str],
        indent: str,
        indent_len: int,
        *,
        preserve_outer: bool = True,
    ) -> None:
        nonlocal res_counter, set_counter, keep_counter
        br_root = _active_branch_root(indent_len)
        for var_name in sorted(names_to_save):
            if var_name not in pending_vars:
                continue
            stack = pending_vars[var_name]
            if not stack:
                continue
            # Case A: reassignment at same or outer indent (normal rebind / overwriting own branch var)
            if stack[-1][1] >= indent_len:
                top_kind, top_ind, top_cond = stack[-1]
                while stack and stack[-1][1] >= indent_len:
                    p_kind, _, p_cond = stack.pop()
                    top_kind = _merge_guard_kind(top_kind, p_kind)
                    if top_cond is None or p_cond is None:
                        top_cond = None
                    elif p_cond != top_cond:
                        top_cond = f"(({top_cond}) or ({p_cond}))"
                res_var, res_counter = _next_unique_name("_fc_res_", res_counter)
                guard_labels[res_var] = guard_labels.get(var_name, var_name)
                if top_cond is None:
                    if br_root is not None and not stack:
                        _insert_before_branch_root(indent_len, f"{res_var} = None")
                    out_lines.append(f"{indent}{res_var} = {var_name}")
                    pending_vars[res_var] = [(top_kind, top_ind, None)]
                else:
                    out_lines.append(
                        f"{indent}{res_var} = ({var_name} if ({top_cond}) else None)"
                    )
                    pending_vars[res_var] = [
                        (top_kind, top_ind, f"(({top_cond}) and ({res_var} is not None))")
                    ]
                if not stack:
                    del pending_vars[var_name]
                    guard_labels.pop(var_name, None)
                    _clear_var_branch_state(var_name)
                continue

            if not preserve_outer:
                continue

            # Case B: non-RIL assignment inside a branch/loop shadowing an outer pending var (`r = None`)
            if br_root is not None and (
                var_name in branch_exec_flags
                or (var_name, br_root) in branch_open_vars
                or var_name in branch_hold_flags
                or var_name in current_chain_promoted
            ):
                # Sibling branch(es) also wrote `var_name`, and outer `r = @...` may exist!
                init_outer = branch_initial_outer.get(var_name)
                if init_outer is not None:
                    o_kind, o_ind, o_cond = init_outer
                    _insert_before_branch_root(
                        indent_len, _emit_guard(var_name, o_kind, "", cond_expr=o_cond)
                    )
                    branch_initial_outer[var_name] = None
                    # Strip unconditional outer entry from stack so post-branch relies on `_fc_set_` + `_fc_keep_`
                    while stack and stack[-1][2] is None and stack[-1][1] <= br_root:
                        stack.pop()
                    if var_name not in branch_exec_flags:
                        flag, set_counter = _next_unique_name("_fc_set_", set_counter)
                        branch_exec_flags[var_name] = flag
                        _insert_before_branch_root(indent_len, f"{flag} = False")
                        for ins_idx, ins_ind in reversed(branch_set_locs.get(var_name, [])):
                            _insert_at_out_idx(ins_idx, f"{' ' * ins_ind}{flag} = True")
                    # Ensure stack carries promoted conditional guard if popped
                    if not stack:
                        promoted_kind = (
                            f"gripper_dyn:{branch_open_vars[(var_name, br_root)][0]}"
                            if (var_name, br_root) in branch_open_vars
                            else (
                                f"gripper_hold:{branch_hold_flags[var_name]}"
                                if var_name in branch_hold_flags
                                else o_kind
                            )
                        )
                        stack.append((promoted_kind, br_root, branch_exec_flags[var_name]))
                if var_name not in branch_keep_flags:
                    k_flag, keep_counter = _next_unique_name("_fc_keep_", keep_counter)
                    branch_keep_flags[var_name] = k_flag
                    _insert_before_branch_root(indent_len, f"{k_flag} = True")
                out_lines.append(f"{indent}{branch_keep_flags[var_name]} = False")
                continue

            # Pure outer pending var shadowed inside branch/loop (`r = «goto!...»\nif cond: r = None`):
            # flush outer guard right before the branch/loop root and drop `var_name` from `pending_vars`.
            o_kind, o_ind, o_cond = stack[-1]
            flushed = _insert_before_branch_or_loop(
                o_ind, indent_len, _emit_guard(var_name, o_kind, "", cond_expr=o_cond)
            )
            if flushed:
                while stack and stack[-1][1] <= o_ind:
                    stack.pop()
                if not stack:
                    del pending_vars[var_name]
                    guard_labels.pop(var_name, None)
                    _clear_var_branch_state(var_name)
                shadowed_vars[var_name] = indent_len

    def _promote_dedented_entries(
        target_indent: int,
        *,
        loop_init: tuple[int, int] | None = None,
        in_continuation: bool = False,
    ) -> None:
        for k in list(pending_vars.keys()):
            stack = pending_vars[k]
            promoted: tuple[str, int, str | None] | None = None
            while stack and stack[-1][1] > target_indent:
                p_kind, _, p_cond = stack.pop()
                if p_cond is not None:
                    cond_expr = p_cond
                elif k.startswith(("_fc_tmp_", "_fc_res_")):
                    cond_expr = f"{k} is not None"
                elif k in branch_exec_flags:
                    cond_expr = branch_exec_flags[k]
                else:
                    cond_expr = None
                if k in branch_keep_flags and cond_expr is not None and branch_keep_flags[k] not in cond_expr:
                    cond_expr = f"(({cond_expr}) and {branch_keep_flags[k]})"
                if promoted is None:
                    promoted = (p_kind, target_indent, cond_expr)
                else:
                    promoted = (
                        _merge_guard_kind(promoted[0], p_kind),
                        target_indent,
                        promoted[2] or cond_expr,
                    )
            if promoted is not None:
                if in_continuation:
                    current_chain_promoted.add(k)
                if not stack:
                    if promoted[2] is not None:
                        if loop_init is not None and k.startswith(("_fc_tmp_", "_fc_res_")):
                            lp_ind, lp_idx = loop_init
                            _insert_at_out_idx(lp_idx, f"{' ' * lp_ind}{k} = None")
                        stack.append(promoted)
                else:
                    o_kind, o_ind, o_cond = stack[-1]
                    if in_continuation:
                        # Sibling branches should keep `branch_initial_outer` as baseline or merged cond
                        merged_cond = o_cond
                    else:
                        merged_cond = (
                            None
                            if o_cond is None
                            else (
                                o_cond
                                if promoted[2] is None or promoted[2] == o_cond
                                else f"(({o_cond}) or ({promoted[2]}))"
                            )
                        )
                    stack[-1] = (_merge_guard_kind(o_kind, promoted[0]), o_ind, merged_cond)
            if not stack:
                del pending_vars[k]
                guard_labels.pop(k, None)
                if not in_continuation:
                    _clear_var_branch_state(k)
        for s_ind in [s for s in last_find_by_scope if s > target_indent]:
            del last_find_by_scope[s_ind]

    def _flush_loop_guards(loop_ind: int, flush_ind: int, *, consume: bool) -> None:
        if consume:
            _promote_dedented_entries(flush_ind)
        flush_str = " " * flush_ind
        for k in list(pending_vars.keys()):
            stack = pending_vars[k]
            if not stack:
                continue
            kind, v_ind, cond_expr = stack[-1]
            if v_ind <= loop_ind:
                continue
            out_lines.append(_emit_guard(k, kind, flush_str, cond_expr=cond_expr))
            if consume:
                while stack and stack[-1][1] > loop_ind:
                    stack.pop()
            else:
                while stack and stack[-1][1] >= flush_ind:
                    stack.pop()
            if not stack:
                del pending_vars[k]
                guard_labels.pop(k, None)
                _clear_var_branch_state(k)

    def _register_pending(
        var_name: str,
        kind: str,
        indent: str,
        indent_len: int,
        *,
        open_val_expr: str | None = None,
    ) -> None:
        nonlocal set_counter, open_counter, hold_counter
        stack = pending_vars.setdefault(var_name, [])
        br_root = _active_branch_root(indent_len)

        # Snapshot outer entry before overwriting at deeper indent in this branch chain.
        if br_root is not None and var_name not in branch_initial_outer:
            outer_candidates = [e for e in stack if e[1] <= br_root]
            branch_initial_outer[var_name] = outer_candidates[-1] if outer_candidates else None

        while stack and stack[-1][1] >= indent_len:
            stack.pop()

        if br_root is None:
            stack.append((kind, indent_len, None))
            return

        init_outer = branch_initial_outer.get(var_name)
        has_uncond_outer = init_outer is not None and init_outer[2] is None

        if var_name.startswith("_fc_tmp_"):
            _insert_before_branch_root(indent_len, f"{var_name} = None")
        elif not has_uncond_outer:
            if var_name not in branch_exec_flags:
                flag, set_counter = _next_unique_name("_fc_set_", set_counter)
                branch_exec_flags[var_name] = flag
                _insert_before_branch_root(indent_len, f"{flag} = False")
            out_lines.append(f"{indent}{branch_exec_flags[var_name]} = True")
            if var_name in branch_keep_flags:
                out_lines.append(f"{indent}{branch_keep_flags[var_name]} = True")
        else:
            # Record where branch set-flag would go in case a later sibling assigns `r = None`.
            branch_set_locs.setdefault(var_name, []).append((len(out_lines), indent_len))

        # Reconcile mixed close/open/dynamic kinds across outer + sibling branches!
        hist = branch_kind_history.setdefault(var_name, set())
        if init_outer is not None:
            hist.add(init_outer[0])
        hist.add(kind)

        key = (var_name, br_root)
        eff_kind = kind
        is_grip_related = (
            kind == "gripper_close"
            or kind.startswith(("gripper_dyn:", "gripper_dyn_close:", "gripper"))
            or any(
                hk == "gripper_close" or hk.startswith(("gripper_dyn:", "gripper_dyn_close:"))
                for hk in hist
            )
        )

        # Case 1: Shared `_fc_open_N` when dynamic `grip!` is used OR an outer entry mixes with grip!
        needs_shared_open = (
            key in branch_open_vars
            or (
                is_grip_related
                and (
                    kind.startswith(("gripper_dyn:", "gripper_dyn_close:"))
                    or any(hk.startswith(("gripper_dyn:", "gripper_dyn_close:")) for hk in hist)
                    or (init_outer is not None and len(hist) > 1)
                )
            )
        )

        if needs_shared_open:
            if key not in branch_open_vars:
                s_open, open_counter = _next_unique_name("_fc_open_", open_counter)
                outer_k = init_outer[0] if init_outer is not None else None
                _insert_before_branch_root(indent_len, f"{s_open} = {_outer_open_init(outer_k)}")
                branch_open_vars[key] = (s_open, "gripper_dyn")
                # Backfill any earlier sibling branch that ran without `s_open` yet.
                for prev_idx, prev_ind, prev_val in reversed(branch_open_update_locs.get(var_name, [])):
                    _insert_at_out_idx(prev_idx, f"{' ' * prev_ind}{s_open} = {prev_val}")
            else:
                s_open, _ = branch_open_vars[key]

            if kind == "gripper_close":
                cur_val = "0"
            elif kind.startswith("gripper_dyn_close:"):
                cv = kind.split(":", 1)[1]
                cur_val = f"(0 if ({_build_dynamic_gripper_close_expr(cv, is_close_flag=True)}) else 1)"
            elif kind.startswith("gripper_dyn:"):
                cur_val = open_val_expr or kind.split(":", 1)[1]
            else:
                cur_val = "1"
            out_lines.append(f"{indent}{s_open} = {cur_val}")
            eff_kind = f"gripper_dyn:{s_open}"
        else:
            # Record candidate update in case a sibling later promotes this variable to `shared_open`.
            if kind == "gripper_close":
                cand_val = "0"
            elif kind.startswith("gripper_dyn_close:"):
                cv = kind.split(":", 1)[1]
                cand_val = f"(0 if ({_build_dynamic_gripper_close_expr(cv, is_close_flag=True)}) else 1)"
            elif kind.startswith("gripper_dyn:"):
                cand_val = open_val_expr or kind.split(":", 1)[1]
            else:
                cand_val = "1"
            branch_open_update_locs.setdefault(var_name, []).append(
                (len(out_lines), indent_len, cand_val)
            )

            # Case 2: No unconditional outer guard (`init_outer is None`), static mix of closing & non-closing!
            has_close = "gripper_close" in hist
            has_non_close = any(hk != "gripper_close" for hk in hist)
            if var_name in branch_hold_flags or (has_close and has_non_close):
                if var_name not in branch_hold_flags:
                    h_flag, hold_counter = _next_unique_name("_fc_hold_", hold_counter)
                    branch_hold_flags[var_name] = h_flag
                    outer_k = init_outer[0] if init_outer is not None else None
                    init_h = (
                        outer_k.split(":", 1)[1]
                        if (outer_k and outer_k.startswith("gripper_hold:"))
                        else ("True" if outer_k == "gripper_close" else "False")
                    )
                    _insert_before_branch_root(indent_len, f"{h_flag} = {init_h}")
                    for cls_idx, cls_ind in reversed(branch_close_locs.get(var_name, [])):
                        _insert_at_out_idx(cls_idx, f"{' ' * cls_ind}{h_flag} = True")
                else:
                    h_flag = branch_hold_flags[var_name]
                out_lines.append(
                    f"{indent}{h_flag} = {'True' if kind == 'gripper_close' else 'False'}"
                )
                eff_kind = f"gripper_hold:{h_flag}"
            elif kind == "gripper_close":
                branch_close_locs.setdefault(var_name, []).append((len(out_lines), indent_len))

        stack.append((eff_kind, indent_len, None))

    def _compile_single_action(
        act: _ParsedAction,
        indent: str,
        indent_len: int,
        assign_target: str | None,
        *,
        local_pending: dict[str, str] | None = None,
        dest_lines: list[str] | None = None,
        local_last_find: str | None = None,
    ) -> tuple[str | None, str | None]:
        """Compile one validated FlashCUA primitive, returning (bound_var, updated_last_find)."""
        nonlocal tmp_counter, open_counter
        dest = out_lines if dest_lines is None else dest_lines
        t_var = assign_target
        if t_var is None and act.name in ("find", "measure", "world", "goto", "grip"):
            t_var, tmp_counter = _next_unique_name("_fc_tmp_", tmp_counter)

        def _flush_before_step(req_vars: set[str] | None) -> None:
            if local_pending is not None:
                for lv in list(local_pending.keys()):
                    if req_vars is not None and lv not in req_vars:
                        continue
                    lkind = local_pending.pop(lv)
                    dest.append(_emit_guard(lv, lkind, indent))
            else:
                _flush_pending_for_motion(
                    indent,
                    indent_len,
                    specific_vars=req_vars,
                    into=dest if dest_lines is not None else None,
                )

        if act.name == "find":
            assert t_var is not None
            pos_norm = [_normalize_cam_token(act.pos_args[0]), *act.pos_args[1:]] if act.pos_args else []
            kw_norm = [(k, _normalize_cam_token(v) if k in ("cam", "camera") else v) for k, v in act.kw_pairs]
            formatted = [*pos_norm, *(f"{k}={v}" for k, v in kw_norm)]
            call_expr = f"robot.find({', '.join(formatted)})"
            if dest_lines is None and assign_target is not None:
                _preserve_pending_rebind(
                    {assign_target} - generated_temp_vars,
                    indent,
                    indent_len,
                    preserve_outer=False,
                )
            dest.append(f"{indent}{t_var} = {call_expr}")
            if auto_print_unbound and assign_target is None:
                dest.append(f"{indent}print({t_var})")
            if local_pending is not None:
                local_pending[t_var] = "find"
            else:
                _register_pending(t_var, "find", indent, indent_len)
            return t_var, t_var

        if act.name == "measure":
            assert t_var is not None
            kw_map = dict(act.kw_pairs)
            if not act.pos_args and not act.kw_pairs:
                find_ref = local_last_find or last_find_by_scope.get(indent_len) or last_find_by_scope.get(0)
                if not find_ref:
                    raise ValueError("Bare measure! requires a preceding find! result")
                _flush_before_step({find_ref})
                arg_expr = (
                    f"({find_ref}[0] if (hasattr({find_ref}, '__getitem__') "
                    f"and not hasattr({find_ref}, 'xyz')) else {find_ref})"
                )
                call_expr = f"robot.measure({arg_expr})"
            elif len(act.pos_args) == 1 and not act.kw_pairs:
                str_query = _is_string_literal_expr(act.pos_args[0])
                if str_query is not None:
                    f_tmp, tmp_counter = _next_unique_name("_fc_find_", tmp_counter)
                    cam_seq = ("head", "left_wrist", "right_wrist") if dual_arm else ("agentview", "wrist")
                    dest.append(f"{indent}{f_tmp} = robot.find({cam_seq[0]!r}, {act.pos_args[0]})")
                    f_cond, f_msg = _guard_cond_and_msg(
                        f_tmp, "find", label=f"measure {act.pos_args[0]}"
                    )
                    for fb_cam in cam_seq[1:]:
                        dest.append(
                            f"{indent}if not ({f_cond}): {f_tmp} = robot.find({fb_cam!r}, {act.pos_args[0]})"
                        )
                    call_expr = (
                        f"robot.measure(({f_tmp}[0] if (hasattr({f_tmp}, '__getitem__') "
                        f"and not hasattr({f_tmp}, 'xyz')) else {f_tmp}))"
                    )
                    if soft_guards:
                        if dest_lines is None and assign_target is not None:
                            _preserve_pending_rebind(
                                {assign_target} - generated_temp_vars,
                                indent,
                                indent_len,
                                preserve_outer=False,
                            )
                        dest.append(f"{indent}if ({f_cond}):")
                        dest.append(f"{indent}    {t_var} = {call_expr}")
                        if auto_print_unbound and assign_target is None:
                            dest.append(f"{indent}    print({t_var})")
                        dest.append(f"{indent}else:")
                        dest.append(f"{indent}    {t_var} = None")
                        if auto_print_unbound and assign_target is None:
                            dest.append(f"{indent}    print({f'Nothing found for {str_query!r}'!r})")
                        return t_var, local_last_find
                    dest.append(f"{indent}if not ({f_cond}): raise RuntimeError({f_msg})")
                else:
                    read_vs = _extract_read_names(act.pos_args[0])
                    if read_vs:
                        _flush_before_step(read_vs)
                    call_expr = f"robot.measure({act.pos_args[0]})"
            elif len(act.pos_args) == 3 and not act.kw_pairs:
                cam_tok = _normalize_cam_token(act.pos_args[0])
                call_expr = (
                    f"robot.measure(({cam_tok}, ({act.pos_args[1]}, {act.pos_args[2]})))"
                )
            elif len(act.pos_args) == 2 and not act.kw_pairs:
                cam_tok = _normalize_cam_token(act.pos_args[0])
                call_expr = f"robot.measure(({cam_tok}, {act.pos_args[1]}))"
            elif "target" in kw_map:
                read_vs = _extract_read_names(kw_map["target"])
                if read_vs:
                    _flush_before_step(read_vs)
                call_expr = f"robot.measure({kw_map['target']})"
            else:
                cam_raw = act.pos_args[0] if act.pos_args else kw_map.get("cam") or kw_map.get("camera")
                cam_expr = _normalize_cam_token(cam_raw) if cam_raw is not None else cam_raw
                uv_expr = (
                    act.pos_args[1]
                    if len(act.pos_args) >= 2
                    else kw_map.get("uv") or kw_map.get("xy") or kw_map.get("pixel")
                )
                call_expr = f"robot.measure(({cam_expr}, {uv_expr}))"

            if dest_lines is None and assign_target is not None:
                _preserve_pending_rebind(
                    {assign_target} - generated_temp_vars,
                    indent,
                    indent_len,
                    preserve_outer=False,
                )
            dest.append(f"{indent}{t_var} = {call_expr}")
            if auto_print_unbound and assign_target is None:
                dest.append(f"{indent}print({t_var})")
            if local_pending is not None:
                local_pending[t_var] = "measure"
            else:
                _register_pending(t_var, "measure", indent, indent_len)
            return t_var, local_last_find

        if act.name == "world":
            assert t_var is not None
            kw_norm = [
                (
                    k,
                    _normalize_cam_token(v)
                    if k in ("cam", "camera")
                    else (_normalize_world_pair_expr(v) if k == "pair" else v),
                )
                for k, v in act.kw_pairs
            ]
            if len(act.pos_args) == 3:
                cam_tok = _normalize_cam_token(act.pos_args[0])
                extra_kw = [f"{k}={v}" for k, v in kw_norm]
                call_expr = f"robot.to_world({', '.join([cam_tok, f'({act.pos_args[1]}, {act.pos_args[2]})', *extra_kw])})"
            else:
                pos_norm = [_normalize_cam_token(act.pos_args[0]), *act.pos_args[1:]] if act.pos_args else []
                formatted = [*pos_norm, *(f"{k}={v}" for k, v in kw_norm)]
                call_expr = f"robot.to_world({', '.join(formatted)})"
            if dest_lines is None and assign_target is not None:
                _preserve_pending_rebind(
                    {assign_target} - generated_temp_vars,
                    indent,
                    indent_len,
                    preserve_outer=False,
                )
            dest.append(f"{indent}{t_var} = {call_expr}")
            if auto_print_unbound and assign_target is None:
                dest.append(f"{indent}print({t_var})")
            if local_pending is not None:
                local_pending[t_var] = "to_world"
            else:
                _register_pending(t_var, "to_world", indent, indent_len)
            return t_var, local_last_find

        if act.name == "look":
            if len(act.pos_args) == 5 and not act.kw_pairs:
                cam_tok = _normalize_cam_token(act.pos_args[0])
                crop = f"({', '.join(act.pos_args[1:])})"
                call_expr = f"robot.look({cam_tok}, {crop})"
            else:
                pos_norm = [_normalize_cam_token(act.pos_args[0]), *act.pos_args[1:]] if act.pos_args else []
                kw_norm = [(k, _normalize_cam_token(v) if k in ("cam", "camera") else v) for k, v in act.kw_pairs]
                formatted = [*pos_norm, *(f"{k}={v}" for k, v in kw_norm)]
                call_expr = f"robot.look({', '.join(formatted)})"
            if assign_target is not None:
                if dest_lines is None:
                    _preserve_pending_rebind({assign_target} - generated_temp_vars, indent, indent_len)
                dest.append(f"{indent}{assign_target} = {call_expr}")
            else:
                dest.append(f"{indent}{call_expr}")
            return assign_target, local_last_find

        if act.name == "state":
            call_expr = "robot.state()"
            if assign_target is not None:
                if dest_lines is None:
                    _preserve_pending_rebind({assign_target} - generated_temp_vars, indent, indent_len)
                dest.append(f"{indent}{assign_target} = {call_expr}")
            else:
                dest.append(f"{indent}print({call_expr})" if auto_print_unbound else f"{indent}{call_expr}")
            return assign_target, local_last_find

        if act.name in ("cont", "abort"):
            dest.append(f"{indent}pass  # flashcua:{act.name}")
            return None, local_last_find

        if act.name == "sync":
            _flush_before_step(None)
            dest.append(f"{indent}robot.wait(0)")
            return None, local_last_find

        if act.name in ("wait", "home", "arc", "drive", "camera", "to_pixel", "push_arc", "rim_pick"):
            if act.name == "home":
                pos_norm = [_normalize_arm_token(a) if _is_arm_token(a) else a for a in act.pos_args]
                kw_norm = [(k, _normalize_arm_token(v) if k == "arm" else v) for k, v in act.kw_pairs]
                formatted = [*pos_norm, *(f"{k}={v}" for k, v in kw_norm)]
            elif act.name in ("camera", "to_pixel"):
                pos_norm = [_normalize_cam_token(act.pos_args[0]), *act.pos_args[1:]] if act.pos_args else []
                kw_norm = [(k, _normalize_cam_token(v) if k in ("cam", "camera") else v) for k, v in act.kw_pairs]
                formatted = [*pos_norm, *(f"{k}={v}" for k, v in kw_norm)]
            else:
                formatted = [*act.pos_args, *(f"{k}={v}" for k, v in act.kw_pairs)]
            call_expr = f"robot.{act.name}({', '.join(formatted)})"
            if act.name in ("home", "arc", "drive", "push_arc", "rim_pick"):
                _flush_before_step(None)
            if assign_target is not None:
                if dest_lines is None:
                    _preserve_pending_rebind({assign_target} - generated_temp_vars, indent, indent_len)
                dest.append(f"{indent}{assign_target} = {call_expr}")
            else:
                dest.append(f"{indent}print({call_expr})" if auto_print_unbound else f"{indent}{call_expr}")
            return assign_target, local_last_find

        if act.name in ("finish", "done"):
            call_expr, should_guard = _finish_call_and_should_guard(act)
            if should_guard:
                _flush_before_step(None)
            if assign_target is not None:
                dest.append(f"{indent}{assign_target} = {call_expr}")
            else:
                dest.append(f"{indent}{call_expr}")
            return assign_target, local_last_find

        if act.name == "goto":
            assert t_var is not None
            call_expr = _build_goto_call(act, dual_arm=dual_arm)
            read_vs = _extract_read_names(call_expr)
            _flush_before_step(None)
            if read_vs and local_pending is None:
                _flush_pending_for_motion(indent, indent_len, specific_vars=read_vs)
            if dest_lines is None and assign_target is not None:
                _preserve_pending_rebind(
                    {assign_target} - generated_temp_vars,
                    indent,
                    indent_len,
                    preserve_outer=False,
                )
            dest.append(f"{indent}{t_var} = {call_expr}")
            if auto_print_unbound and assign_target is None:
                dest.append(f"{indent}print({t_var})")
            if local_pending is not None:
                local_pending[t_var] = "motion"
            else:
                _register_pending(t_var, "motion", indent, indent_len)
            return t_var, local_last_find

        if act.name == "grip":
            assert t_var is not None
            static_kind, open_expr, is_cf = _classify_grip_action(act, dual_arm=dual_arm)
            _flush_before_step(None)
            if dest_lines is None and assign_target is not None:
                _preserve_pending_rebind(
                    {assign_target} - generated_temp_vars,
                    indent,
                    indent_len,
                    preserve_outer=False,
                )
            o_var: str | None = None
            if static_kind is None and open_expr is not None:
                o_var, open_counter = _next_unique_name("_fc_open_", open_counter)
                br_root = _active_branch_root(indent_len)
                # Always evaluate open_expr INSIDE the branch; initialize to None before root ONLY if no shared open var handles it.
                if br_root is not None and dest_lines is None and assign_target is None:
                    _insert_before_branch_root(indent_len, f"{o_var} = None")
                dest.append(f"{indent}{o_var} = {open_expr}")
                call_expr = _build_grip_call(act, dual_arm=dual_arm, override_open_var=o_var)
                g_kind = f"gripper_dyn_close:{o_var}" if is_cf else f"gripper_dyn:{o_var}"
            else:
                call_expr = _build_grip_call(act, dual_arm=dual_arm)
                g_kind = static_kind or "gripper"
            dest.append(f"{indent}{t_var} = {call_expr}")
            if auto_print_unbound and assign_target is None:
                dest.append(f"{indent}print({t_var})")
            if local_pending is not None:
                local_pending[t_var] = g_kind
            else:
                _register_pending(t_var, g_kind, indent, indent_len, open_val_expr=o_var)
            return t_var, local_last_find

        raise ValueError(f"Unsupported FlashCUA action {act.name!r}")

    def _emit_flashcua_block(
        body: str,
        indent: str,
        indent_len: int,
        assign_target: str | None,
        *,
        alias_targets: Sequence[str] = (),
    ) -> None:
        nonlocal par_counter, tmp_counter
        stripped_body = body.strip()
        if not stripped_body:
            raise ValueError("Empty FlashCUA «» block is not allowed")

        if _is_py_escape_body(stripped_body):
            if assign_target is not None:
                raise ValueError("Assignment to a «py!» escape block is not supported")
            _flush_pending_for_motion(indent, indent_len)
            py_code = _extract_py_escape_code(stripped_body)
            for py_ln in py_code.splitlines():
                out_lines.append(f"{indent}{py_ln}" if py_ln.strip() else "")
            return

        raw_branches = _split_top_level(stripped_body, "|")
        if any(not b for b in raw_branches):
            raise ValueError(f"Empty parallel branch in FlashCUA block «{body}»")

        parsed_branches: list[list[_ParsedAction]] = []
        for raw_br in raw_branches:
            raw_steps = _split_top_level(raw_br, ">")
            if any(not st for st in raw_steps):
                raise ValueError(f"Empty sequential step in FlashCUA block «{body}»")
            parsed_branches.append(
                [_parse_and_validate_action(st, dual_arm=dual_arm) for st in raw_steps]
            )

        if len(parsed_branches) == 1:
            steps = parsed_branches[0]
            cur_find: str | None = None
            bound: str | None = None
            for idx, act in enumerate(steps):
                tgt = assign_target if idx == len(steps) - 1 else None
                bound, cur_find = _compile_single_action(
                    act, indent, indent_len, tgt, local_last_find=cur_find
                )
                if act.name == "find" and cur_find is not None:
                    last_find_by_scope[indent_len] = cur_find
            if bound is not None and alias_targets:
                for alias in alias_targets:
                    out_lines.append(f"{indent}{alias} = {bound}")
            return

        both_call = _try_build_dual_arm_both(parsed_branches, dual_arm=dual_arm)
        if both_call is not None:
            _flush_pending_for_motion(indent, indent_len)
            t_var = assign_target
            if t_var is None:
                t_var, tmp_counter = _next_unique_name("_fc_tmp_", tmp_counter)
            else:
                _preserve_pending_rebind({t_var} - generated_temp_vars, indent, indent_len)
            out_lines.append(f"{indent}{t_var} = {both_call}")
            if auto_print_unbound and assign_target is None:
                out_lines.append(f"{indent}print({t_var})")
            _register_pending(t_var, "motion", indent, indent_len)
            for alias in alias_targets:
                out_lines.append(f"{indent}{alias} = {t_var}")
            return

        _flush_pending_for_motion(indent, indent_len)
        par_fn_names: list[str] = []
        par_id = par_counter
        par_counter += 1
        for br_idx, steps in enumerate(parsed_branches):
            fn_name, _ = _next_unique_name(f"_fc_par_{par_id}_", br_idx)
            fn_lines: list[str] = [f"{indent}def {fn_name}():"]
            br_indent = f"{indent}    "
            local_pend: dict[str, str] = {}
            cur_find = None
            last_bound: str | None = None
            for st in steps:
                last_bound, cur_find = _compile_single_action(
                    st,
                    br_indent,
                    indent_len + 4,
                    None,
                    local_pending=local_pend,
                    dest_lines=fn_lines,
                    local_last_find=cur_find,
                )
            for lv, lkind in list(local_pend.items()):
                fn_lines.append(_emit_guard(lv, lkind, br_indent))
            fn_lines.append(f"{br_indent}return {last_bound if last_bound is not None else 'None'}")
            out_lines.extend(fn_lines)
            par_fn_names.append(fn_name)

        fut_list_var, tmp_counter = _next_unique_name("_fc_futs_", tmp_counter)
        out_lines.append(f"{indent}import concurrent.futures as _fc_cf")
        out_lines.append(
            f"{indent}with _fc_cf.ThreadPoolExecutor(max_workers={len(par_fn_names)}) as _fc_pool:"
        )
        out_lines.append(
            f"{indent}    {fut_list_var} = list(map(_fc_pool.submit, ({', '.join(par_fn_names)})))"
        )
        res_tuple_expr = f"tuple(_f.result() for _f in {fut_list_var})"
        if assign_target is not None:
            _preserve_pending_rebind({assign_target} - generated_temp_vars, indent, indent_len)
            out_lines.append(f"{indent}{assign_target} = {res_tuple_expr}")
            for alias in alias_targets:
                out_lines.append(f"{indent}{alias} = {assign_target}")
        else:
            out_lines.append(f"{indent}[_f.result() for _f in {fut_list_var}]")

    def _next_code_indent(from_idx: int) -> int:
        for _, future_line in lines_with_owner[from_idx + 1 :]:
            fs = future_line.strip()
            if not fs or fs.startswith("#"):
                continue
            return len(future_line) - len(future_line.lstrip())
        return 0

    prev_owner = 0
    for line_idx, (chunk_owner, raw_line) in enumerate(lines_with_owner):
        if chunk_owner != prev_owner:
            if loop_header_stack and delim_depth == 0 and in_quote is None:
                out_lines.active_owner = prev_owner
                next_ind = _next_code_indent(line_idx - 1)
                scope_floor = _current_scope_floor()
                while loop_header_stack and loop_header_stack[-1][0] >= next_ind:
                    loop_ind, body_ind, last_is_exit, loop_out_idx = loop_header_stack.pop()
                    if loop_ind > scope_floor and body_ind is not None and not last_is_exit:
                        _flush_loop_guards(loop_ind, body_ind, consume=True)
                    elif loop_ind > scope_floor:
                        _promote_dedented_entries(next_ind, loop_init=(loop_ind, loop_out_idx))
            prev_owner = chunk_owner
        out_lines.active_owner = chunk_owner

        if delim_depth > 0 or in_quote is not None:
            delim_depth, in_quote = _delim_balance_state(
                raw_line, in_quote, initial_depth=delim_depth
            )
            out_lines.append(raw_line)
            continue

        stripped = raw_line.strip()
        indent = raw_line[: len(raw_line) - len(raw_line.lstrip())]
        indent_len = len(indent)

        if stripped and not stripped.startswith("#"):
            scope_floor = _current_scope_floor()
            while loop_header_stack and loop_header_stack[-1][0] >= indent_len:
                loop_ind, body_ind, last_is_exit, loop_out_idx = loop_header_stack.pop()
                if loop_ind > scope_floor and body_ind is not None and not last_is_exit:
                    _flush_loop_guards(loop_ind, body_ind, consume=True)
                elif loop_ind > scope_floor:
                    _promote_dedented_entries(indent_len, loop_init=(loop_ind, loop_out_idx))

            while scope_header_stack and scope_header_stack[-1] >= indent_len:
                fn_ind = scope_header_stack.pop()
                for k in list(pending_vars.keys()):
                    stack = pending_vars[k]
                    while stack and stack[-1][1] > fn_ind:
                        stack.pop()
                    if not stack:
                        del pending_vars[k]
                        guard_labels.pop(k, None)
                        _clear_var_branch_state(k)

            for sv in [sv for sv, s_ind in shadowed_vars.items() if s_ind > indent_len]:
                del shadowed_vars[sv]

            in_continuation = stripped.startswith(("elif ", "else:", "except:", "except ", "finally:"))
            while branch_header_stack and branch_header_stack[-1][0] > indent_len:
                branch_header_stack.pop()
            ended_chain = False
            if (
                branch_header_stack
                and branch_header_stack[-1][0] == indent_len
                and not in_continuation
            ):
                branch_header_stack.pop()
                ended_chain = True
            elif not branch_header_stack and not in_continuation:
                ended_chain = True
            _promote_dedented_entries(indent_len, in_continuation=in_continuation)
            if ended_chain:
                if branch_header_stack:
                    # Nested branch ended inside an outer branch: clear only vars without outer entries.
                    for bv in [
                        v
                        for v in list(branch_exec_flags.keys() | branch_hold_flags.keys() | branch_keep_flags.keys() | branch_initial_outer.keys())
                        if v not in pending_vars or all(e[1] >= indent_len for e in pending_vars[v])
                    ]:
                        _clear_var_branch_state(bv)
                    for key in [k for k in branch_open_vars if k[1] >= indent_len]:
                        del branch_open_vars[key]
                else:
                    _clear_ended_chain_state()

        if not stripped or stripped.startswith("#"):
            out_lines.append(raw_line)
            continue

        if loop_header_stack and loop_header_stack[-1][1] is None and indent_len > loop_header_stack[-1][0]:
            loop_header_stack[-1][1] = indent_len

        seen_identifiers.update(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", raw_line))
        blocks, _ = _scan_flashcua_blocks_stateful(raw_line, None, strict_unclosed=True)

        if blocks:
            # 1. Pure binding (`r = «...»`, `r = («...»)`, `r: Ann = «...»`, `r = s = «...»`).
            assign_targets = _parse_flashcua_assignment_targets(raw_line, blocks)
            if assign_targets is not None:
                _emit_flashcua_block(
                    blocks[0][2],
                    indent,
                    indent_len,
                    assign_targets[0],
                    alias_targets=assign_targets[1:],
                )
                continue

            # 2. Standalone block(s) with no surrounding Python expression.
            after_blocks = raw_line[blocks[-1][1] :].strip()
            only_comment_after = not after_blocks or after_blocks.startswith("#")
            if not raw_line[: blocks[0][0]].strip() and only_comment_after:
                # Only treat as standalone if separators between blocks are whitespace / `;`.
                between_ok = all(
                    not raw_line[blocks[k][1] : blocks[k + 1][0]].strip().strip(";")
                    for k in range(len(blocks) - 1)
                )
                if between_ok:
                    for _, _, b_body in blocks:
                        _emit_flashcua_block(b_body, indent, indent_len, None)
                    continue

            # 3. Mixed inline Python + «...» block(s) (e.g. `if «grip!0».ok:`, `elif «grip!a».ok:`, `results = [«goto!x»]`).
            is_compound_header = _COMPOUND_LINE_HEAD_RE.match(stripped) and stripped.endswith(":")
            is_no_pre_emit_header = stripped.startswith(("elif ", "while ", "except", "else:", "finally:"))
            block_contexts = _analyze_inline_flashcua_contexts(raw_line, blocks)

            # Flush any colliding temps/pending reads if safe to emit before this line.
            if not is_no_pre_emit_header:
                read_names = _extract_read_names(
                    _replace_flashcua_spans_with_placeholders(raw_line, blocks)[0]
                )
                if read_names and not stripped.startswith(("if ", "elif ", "while ", "raise", "assert ")):
                    _flush_pending_for_motion(indent, indent_len, specific_vars=read_names)

            rebuilt: list[str] = []
            cursor = 0
            for idx, (b_start, b_end, b_body) in enumerate(blocks):
                rebuilt.append(raw_line[cursor:b_start])
                is_lazy, is_cond_test, tested_attr = block_contexts.get(idx, (False, False, ""))
                preceding_chunk = raw_line[:b_start].strip()
                has_prior_python_call = "(" in preceding_chunk and not is_compound_header

                raw_branches = _split_top_level(b_body.strip(), "|")
                is_single_action = len(raw_branches) == 1 and len(_split_top_level(raw_branches[0], ">")) == 1

                can_hoist = (
                    not is_no_pre_emit_header
                    and not is_lazy
                    and not has_prior_python_call
                )

                if can_hoist:
                    tmp_res, tmp_counter = _next_unique_name("_fc_expr_", tmp_counter)
                    _emit_flashcua_block(b_body, indent, indent_len, tmp_res)
                    # P0-05: `if «grip!0».ok:` tests `.ok`, so keep closing/dynamic grip pending for body/after!
                    # Only skip immediate flush when inside `if ...` AND checking `.ok`/`.holding`/`len` on non-closing,
                    # OR `.holding` on closing (`if «grip!0».holding:` downgrades to `.ok` only).
                    if tmp_res in pending_vars:
                        cur_kind = pending_vars[tmp_res][-1][0]
                        is_closing_kind = cur_kind == "gripper_close" or cur_kind.startswith(
                            ("gripper_dyn:", "gripper_dyn_close:", "gripper_hold:")
                        )
                        if is_cond_test and tested_attr == "holding" and is_closing_kind:
                            # Checked `.holding` in `if`, keep `.ok` pending!
                            pending_vars[tmp_res][-1] = ("motion", indent_len, None)
                        elif is_cond_test and tested_attr == "ok" and is_closing_kind:
                            # P0-05: keep `gripper_close` pending inside `if` so motion checks `.holding`!
                            pass
                        elif is_cond_test and tested_attr == "ok" and not is_closing_kind:
                            # Non-closing `.ok` tested in `if`: pop pending so `if` branch decides cleanly.
                            pending_vars.pop(tmp_res, None)
                            guard_labels.pop(tmp_res, None)
                            _clear_var_branch_state(tmp_res)
                        else:
                            _flush_pending_for_motion(indent, indent_len, specific_vars={tmp_res})
                    rebuilt.append(tmp_res)
                elif is_single_action:
                    act = _parse_and_validate_action(raw_branches[0].strip(), dual_arm=dual_arm)
                    if is_no_pre_emit_header and act.name in ("goto", "grip", "measure") and pending_vars:
                        # Hoist strictly outer-scope guards above `if` root before `elif`/`while` executes motion.
                        for pv in list(pending_vars.keys()):
                            if pv in current_chain_promoted:
                                continue
                            pst = pending_vars[pv]
                            if not pst:
                                continue
                            pk, p_ind, p_cond = pst[-1]
                            if p_ind <= indent_len and pk not in ("find", "measure", "to_world"):
                                if _insert_before_branch_root(indent_len + 4, _emit_guard(pv, pk, "", cond_expr=p_cond)):
                                    pst.pop()
                                    if not pst:
                                        del pending_vars[pv]
                                        guard_labels.pop(pv, None)
                    allow_ok_sc = bool(is_cond_test and tested_attr == "ok")
                    rebuilt.append(
                        _inline_action_expr(
                            act,
                            dual_arm=dual_arm,
                            allow_ok_short_circuit=allow_ok_sc,
                        )
                    )
                else:
                    # Multi-step lazy expression (`>` or `|`) -> wrap in lazy helper `def _fc_lazy_N(): ...`
                    lazy_fn, tmp_counter = _next_unique_name("_fc_lazy_", tmp_counter)
                    fn_lines: list[str] = [f"def {lazy_fn}():"]
                    local_pend: dict[str, str] = {}
                    for st in _split_top_level(raw_branches[0], ">"):
                        act = _parse_and_validate_action(st, dual_arm=dual_arm)
                        last_b, _ = _compile_single_action(
                            act, "    ", 4, None, local_pending=local_pend, dest_lines=fn_lines
                        )
                    for lv, lkind in list(local_pend.items()):
                        fn_lines.append(_emit_guard(lv, lkind, "    "))
                    fn_lines.append(f"    return {last_b if last_b is not None else 'None'}")
                    for fn_ln in fn_lines:
                        if is_no_pre_emit_header:
                            _insert_before_branch_root(indent_len + 4, fn_ln)
                        else:
                            out_lines.append(f"{indent}{fn_ln}")
                    rebuilt.append(f"{lazy_fn}()")
                cursor = b_end

            rebuilt.append(raw_line[cursor:])
            emitted_py = "".join(rebuilt)
            header_out_idx = len(out_lines)
            out_lines.append(emitted_py)
            if is_compound_header and not is_no_pre_emit_header:
                branch_header_stack.append((indent_len, header_out_idx))
                if stripped.startswith(("for ", "while ", "async for ")):
                    loop_header_stack.append([indent_len, None, False, header_out_idx])
            continue

        # Standard Python line (track headers, pending reads, motions, temp collisions, and reassignments).
        if stripped.startswith(("def ", "async def ", "class ")) and stripped.endswith(":"):
            scope_header_stack.append(indent_len)
        elif (
            stripped.startswith(("if ", "for ", "while ", "with ", "try:", "async for ", "async with "))
            and stripped.endswith(":")
        ):
            branch_header_stack.append((indent_len, len(out_lines)))
            if stripped.startswith(("for ", "while ", "async for ")):
                loop_header_stack.append([indent_len, None, False, len(out_lines)])

        if stripped in ("continue", "break") and loop_header_stack:
            loop_ind, body_ind, _, _ = loop_header_stack[-1]
            if body_ind is not None and indent_len > loop_ind:
                _flush_loop_guards(loop_ind, indent_len, consume=(indent_len == body_ind))

        line_delim_depth, line_end_quote = _delim_balance_state(raw_line, None)
        is_multiline = line_delim_depth > 0 or line_end_quote is not None
        stmt_src = raw_line
        if is_multiline:
            stmt_parts = [raw_line]
            d_cur, q_cur = line_delim_depth, line_end_quote
            for _, nxt_raw in lines_with_owner[line_idx + 1 :]:
                stmt_parts.append(nxt_raw)
                d_cur, q_cur = _delim_balance_state(nxt_raw, q_cur, initial_depth=d_cur)
                if d_cur == 0 and q_cur is None:
                    break
            stmt_src = "\n".join(stmt_parts)

        if pending_vars and not stripped.startswith(("elif ", "else:", "except", "finally:")):
            read_names = _extract_read_names(stmt_src)
            if read_names and not stripped.startswith(("if ", "elif ", "while ", "raise", "assert ")):
                _flush_pending_for_motion(indent, indent_len, specific_vars=read_names)

        if re.search(r"\brobot\.(?:measure|goto|gripper|both|arc)\s*\(", stmt_src):
            _flush_pending_for_motion(indent, indent_len)

        assigned = _extract_assigned_names(stmt_src)
        if assigned:
            # Flush active guards on any compiler-generated temp (`_fc_tmp_0 = 3`) before user overwrites it!
            colliding_temps = assigned & generated_temp_vars
            if colliding_temps:
                to_flush: set[str] = set()
                for g_var, g_stack in pending_vars.items():
                    if g_var in colliding_temps:
                        to_flush.add(g_var)
                        continue
                    for g_kind, _, g_cond in g_stack:
                        if any(
                            g_kind.endswith(f":{t}") or (g_cond and t in g_cond)
                            for t in colliding_temps
                        ):
                            to_flush.add(g_var)
                            break
                if to_flush:
                    _flush_pending_for_motion(indent, indent_len, specific_vars=to_flush, consume_all=True)
            _preserve_pending_rebind(assigned - generated_temp_vars, indent, indent_len)

        out_lines.append(raw_line)
        if is_multiline:
            delim_depth, in_quote = line_delim_depth, line_end_quote
        if loop_header_stack and indent_len == loop_header_stack[-1][1] and not is_multiline:
            loop_header_stack[-1][2] = bool(re.match(r"^(?:break|return|raise)\b", stripped))

    scope_floor = _current_scope_floor()
    while loop_header_stack:
        loop_ind, body_ind, last_is_exit, loop_out_idx = loop_header_stack.pop()
        if loop_ind > scope_floor and body_ind is not None and not last_is_exit:
            _flush_loop_guards(loop_ind, body_ind, consume=True)
        elif loop_ind > scope_floor:
            _promote_dedented_entries(loop_ind, loop_init=(loop_ind, loop_out_idx))

    result_buckets: list[list[str]] = [[] for _ in chunks]
    for owner, ln in zip(out_lines.owners, out_lines):
        if 0 <= owner < len(result_buckets):
            result_buckets[owner].append(ln)
    return ["\n".join(bucket) for bucket in result_buckets]


# ---------------------------------------------------------------------------
# 6. Compact System Prompt Builder (FlashCUA Raw «...» Actions)
# ---------------------------------------------------------------------------

_SPEC_KEEP_RE = re.compile(
    r"(?:"
    r"\b(?:coordinate|frame|world|base|camera|origin|axis|axes|euler|quat|rpy|yaw|pitch|roll)\b"
    r"|[+\-][xyz]\b"
    r"|\b(?:agentview|wrist|eye_in_hand|front|overhead|left_wrist|right_wrist|cameras?)\b"
    r"|\b(?:robot\.(?:find|measure|goto|gripper|both|look|to_world|state|arc))\b"
    r"|\bPICTURES_PER_TURN\b"
    r"|\b(?:safety|constraint|constraints|rule|rules|warning|bounds?|limits?|workspace|forbidden|prohibited|must|never|avoid|abort|timeout|retry|collision|table|height|depth|range|min|max|units?|meters?|mm|cm|rad|radians?|deg|degrees?)\b"
    r"|do\s+not\b|don't\b"
    r"|(?:<=|>=|<|>)"
    r"|^(?:api|cameras?|frames?|constraints?|rules?|safety|workspace|limits?|bounds?|warning|note)\s*:"
    r")",
    re.IGNORECASE,
)
_OPTIONAL_PROSE_HEADER_RE = re.compile(
    r"^(?:#+\s*)?(?:welcome|optional\s+(?:tutorial|examples?|background)|"
    r"conversational\s+notes?|tone\s*&?\s*style)\s*:?$",
    re.IGNORECASE,
)
_CONVERSATIONAL_FLUFF_RE = re.compile(
    r"(?:\bwelcome\b|\btutorial\b|\bconversational\s+filler\b|\bfor\s+humans\b|"
    r"\bsuper\s+polite\b|\blong\s+essays\b|\byour\s+feelings\b|"
    r"\bblah(?:\s+blah)+\b|\bnice\s+robotics\b|\bhappy\s+to\s+help\b|"
    r"\bfeel\s+free\s+to\b|\bas\s+an\s+ai\b)",
    re.IGNORECASE,
)


_RAW_MODE_STRIP_TOOL_RE = re.compile(
    r"(?:"
    r"\b(?:python\s*\(|call\s+the\s+python\s+tool|tool_call|finish\s*\(|persistent\s+python|"
    r"python\s+session|python\s+action|python\s+code|python\s+tool|sandboxed|numpy|math,\s*cv2|"
    r"variables,\s*functions\s+and\s+imports|import\s+\w+|from\s+\w+\s+import|print\s*\(|"
    r"def\s+\w+\s*\(|for\s+\w+\s+in\b|isinstance\s*\(|hasattr\s*\(|try:|except\b)\b"
    r"|</?tool_call>|`python`"
    r")",
    re.IGNORECASE,
)

_RAW_LEGACY_API_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"`?robot\.find\([^)]*\)`?"), "`find!cam,query`"),
    (re.compile(r"`?robot\.measure\([^)]*\)`?"), "`measure!target`"),
    (re.compile(r"`?robot\.to_world\([^)]*\)`?"), "`world!cam,u,v`"),
    (re.compile(r"`?robot\.look\([^)]*\)`?"), "`look!cam`"),
    (re.compile(r"`?robot\.goto\([^)]*\)`?"), "`goto!...`"),
    (re.compile(r"`?robot\.gripper\([^)]*\)`?"), "`grip!0|1`"),
    (re.compile(r"`?robot\.both\([^)]*\)`?"), "`goto!left,... | goto!right,...`"),
    (re.compile(r"`?robot\.arc\([^)]*\)`?"), "`arc!...`"),
    (re.compile(r"`?robot\.drive\([^)]*\)`?"), "`drive!...`"),
    (re.compile(r"`?robot\.home\([^)]*\)`?"), "`home!`"),
    (re.compile(r"`?robot\.wait\([^)]*\)`?"), "`wait!steps`"),
    (re.compile(r"`?robot\.state\(\)(?:\.[a-z0-9_.<>]+)*`?", re.IGNORECASE), "`state!`"),
    (re.compile(r"\brobot\.[a-z_][a-z0-9_]*", re.IGNORECASE), "action"),
    (re.compile(r"\bgrip\s*=\s*['\"]open['\"]", re.IGNORECASE), "grip=1"),
    (re.compile(r"\bgrip\s*=\s*['\"]close['\"]", re.IGNORECASE), "grip=0"),
    (re.compile(r"\bPython\b", re.IGNORECASE), "FlashCUA"),
)


def _sanitize_raw_prompt_line(line: str) -> str:
    out = line
    for pat, repl in _RAW_LEGACY_API_REWRITES:
        out = pat.sub(repl, out)
    return out


def _ril_legend(*, dual_arm: bool, raw_only: bool = False) -> str:
    if raw_only:
        if dual_arm:
            return (
                "STRICT OUTPUT FORMAT (FlashCUA-RUA v3 «...» protocol, zero JSON/XML/tool wrappers):\n"
                "Every turn, output 1 causal state line `<state>t=N; phase=...; hold=L,R; ok=0|1; budget=fast|normal|deep</state>` "
                "followed by ONE raw `«...»` action block. Operators: `!` = call, `>` = sequential fail-fast chain, `|` = parallel dual-arm.\n"
                "Gripper convention everywhere: `0` = close, `1` = open, or float `0..1` (never `'open'`/`'close'`).\n"
                "Primitives: find!cam,query | measure!\"obj\" or measure!cam,u,v | world!cam,u,v[,z=...] | "
                "look!cam[,crop=...,zoom=...,tile=True,grid=True] | camera!... | to_pixel!... | goto!arm,x,y,z[,by=(dx,dy,dz),pitch=...,yaw=...,roll=...,grip=0|1,path=\"line\"] | "
                "grip!arm,0 (close) | grip!arm,1 (open) | arc!arm,... | push_arc!... | rim_pick!... | wait!steps | home![arm] | state! | "
                "cont! (duplex continue in-flight chunk) | abort! > ... (duplex preempt & replan) | sync! (settle barrier) | finish!True,\"summary\"\n"
                "Hybrid escape hatch (use ONLY when spatial math, loops, branching, or complex recovery is required): «py!\\n...\\n»\n"
                "Examples:\n"
                "<state>t=0; phase=init; hold=0,0; ok=1; budget=normal</state>\n"
                "«find!\"head\",\"red cup\" > measure! > look!\"head\",grid=True»\n"
                "<state>t=2; phase=move; hold=0,0; ok=1; budget=fast</state>\n"
                "«goto!left,0.35,0.18,0.12,pitch=90,yaw=0,grip=1 | goto!right,0.35,-0.18,0.12,pitch=90,yaw=0,grip=1»\n"
                "<state>t=3; phase=grasp; hold=0,0; ok=1; budget=fast</state>\n"
                "«goto!left,0.35,0.18,0.05,path=\"line\" > grip!left,0 > goto!left,0.35,0.18,0.22»"
            )
        return (
            "STRICT OUTPUT FORMAT (FlashCUA-RUA v3 «...» protocol, zero JSON/XML/tool wrappers):\n"
            "Every turn, output 1 causal state line `<state>t=N; phase=...; hold=0|1; ok=0|1; budget=fast|normal|deep</state>` "
            "followed by ONE raw `«...»` action block. Operators: `!` = call, `>` = sequential fail-fast chain.\n"
            "Gripper convention everywhere: `0` = close, `1` = open, or float `0..1` (never `'open'`/`'close'`).\n"
            "Primitives: find!cam,query | measure!\"obj\" or measure!cam,u,v | world!cam,u,v[,z=...] | "
            "look!cam[,crop=...,zoom=...,tile=True,grid=True] | camera!... | to_pixel!... | goto!x,y,z[,by=(dx,dy,dz),pitch=...,yaw=...,roll=...,grip=0|1,speed=...,path=\"line\"] | "
            "grip!0 (close) | grip!1 (open) | arc!... | drive!... | push_arc!... | rim_pick!... | wait!steps | home! | state! | "
            "cont! (duplex continue in-flight chunk) | abort! > ... (duplex preempt & replan) | sync! (settle barrier) | finish!True,\"summary\"\n"
            "Hybrid escape hatch (use ONLY when spatial math, loops, branching, or complex recovery is required): «py!\\n...\\n»\n"
            "Examples:\n"
            "<state>t=0; phase=init; hold=0; ok=1; budget=normal</state>\n"
            "«find!\"agentview\",\"book\" > measure! > look!\"agentview\",grid=True»\n"
            "<state>t=2; phase=grasp; hold=0; ok=1; budget=fast</state>\n"
            "«goto!0.42,-0.11,0.22,pitch=90,yaw=0,grip=1 > goto!0.42,-0.11,0.14 > grip!0 > goto!0.42,-0.11,0.28»\n"
            "<state>t=5; phase=done; hold=0; ok=1; budget=fast</state>\n"
            "«finish!True,\"placed book on target\"»"
        )
    if dual_arm:
        return (
            "FlashCUA shortcuts (usable inside python(code) or raw text; !=call, >=then, |=parallel; "
            "batch safe goto+grip or simultaneous dual-arm | steps in 1 turn): "
            '«find!"agentview","cup"» | «measure!m[0]» or «measure!"wrist",(320,240)» | '
            '«world!"wrist",320,240» | «look!"wrist"» | «goto!left,0.35,0.18,0.12» | '
            '«grip!left,0» | «goto!left,0.35,0.18,0.12 | goto!right,0.35,-0.18,0.12»'
        )
    return (
        "FlashCUA shortcuts (usable inside python(code) or raw text; !=call, >=then, |=parallel; "
        "batch safe multi-step sequences in 1 turn, e.g. «find!\"wrist\",\"book\" > measure! > "
        "goto!0.42,-0.11,0.18 > grip!0» or sequential robot.goto(...); robot.gripper(...) in one python() call): "
        '«find!"wrist","book"» | «measure!m[0]» or «measure!"wrist",(320,240)» | '
        '«world!"wrist",320,240» | «look!"wrist"» | «goto!0.42,-0.11,0.18 > grip!0»'
    )


def build_compact_system_prompt(base_prompt: str, cfg: HarnessConfig) -> str:
    """Compact optional fluff while preserving API constraints and FlashCUA syntax."""
    raw_only = bool(cfg.enable_ril_dsl and cfg.raw_flashcua_no_tools)
    if not cfg.compact_prompt:
        if cfg.enable_ril_dsl and "FlashCUA" not in base_prompt:
            sep = "\n\n" if base_prompt and not base_prompt.endswith("\n") else "\n"
            return f"{base_prompt}{sep}{_ril_legend(dual_arm=cfg.dual_arm, raw_only=raw_only)}"
        return base_prompt

    preserved_lines: list[str] = []
    in_code_fence = False
    in_optional_prose = False
    for raw_line in base_prompt.splitlines():
        rstripped = raw_line.rstrip()
        stripped = rstripped.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            if not raw_only:
                preserved_lines.append(rstripped)
            continue
        if in_code_fence:
            if not raw_only:
                preserved_lines.append(rstripped)
            continue
        if not stripped:
            if preserved_lines and preserved_lines[-1] != "":
                preserved_lines.append("")
            continue
        if _OPTIONAL_PROSE_HEADER_RE.match(stripped):
            in_optional_prose = True
            continue
        if in_optional_prose:
            if stripped.startswith("#") or stripped.endswith(":"):
                in_optional_prose = False
            elif not _SPEC_KEEP_RE.search(stripped):
                continue
        if _CONVERSATIONAL_FLUFF_RE.search(stripped) and not _SPEC_KEEP_RE.search(stripped):
            continue
        if raw_only:
            if _RAW_MODE_STRIP_TOOL_RE.search(stripped):
                continue
            cleaned = _sanitize_raw_prompt_line(rstripped)
            if cleaned.strip():
                preserved_lines.append(cleaned)
            continue
        preserved_lines.append(rstripped)

    while preserved_lines and preserved_lines[-1] == "":
        preserved_lines.pop()

    api_ground_truth = (
        "Constraints: pixel coords (u,v) must be ints in 0..511 (512x512 images); "
        "robot.find(cam, text) -> list[Mask] where each Mask has .box, .score, .area, .id "
        "(no .center or .bbox), and robot.things is a list (not dict); pass m[0] to robot.measure(m[0])."
    )
    if raw_only:
        role_line = (
            "Role: Real-time Robot-Use Agent. Emit raw «...» FlashCUA actions directly "
            "(!=call, >=then, |=parallel); zero JSON/XML or tool-call wrappers."
        )
        if cfg.dual_arm:
            api_block = (
                "Actions (dual-arm, 512x512 px ints 0..511, gripper 0=close 1=open): "
                "find!cam,query | measure!\"obj\" or measure!cam,u,v | "
                "world!cam,u,v | look!cam | goto!arm,x,y,z[,grip=0|1,...] | "
                "grip!arm,0 | grip!arm,1 | arc!arm,... | wait!steps | home![arm] | state! | cont! | abort! | sync! | finish!ok,summary"
            )
        else:
            api_block = (
                "Actions (single-arm, 512x512 px ints 0..511, gripper 0=close 1=open): "
                "find!cam,query | measure!\"obj\" or measure!cam,u,v | "
                "world!cam,u,v | look!cam | goto!x,y,z[,grip=0|1,...] | "
                "grip!0 | grip!1 | arc!... | drive!... | wait!steps | home! | state! | cont! | abort! | sync! | finish!ok,summary"
            )
    else:
        if cfg.enable_ril_dsl:
            dual_hint = " or parallel dual-arm |" if cfg.dual_arm else ""
            role_line = (
                "Role: Real-time Robot-Use Agent. Call python(code) (accepting standard Python or "
                f"«...» FlashCUA chains) and finish(success, summary); batch safe consecutive actions "
                f"(e.g. goto+grip{dual_hint}) into one turn and verify detections before motion."
            )
        else:
            role_line = (
                "Role: Real-time Robot-Use Agent. Emit minimal valid python(code) and "
                "finish(success, summary) tool calls; verify detections before motion."
            )
        if cfg.dual_arm:
            api_sigs = (
                "API (dual-arm): "
                "robot.find(cam, text) | robot.measure(mask | ((cam, (u,v)))) | "
                "robot.goto(arm, (x,y,z), ...) | robot.gripper(arm, opening) | "
                "robot.both(...) | robot.look(...) | robot.to_world(cam, (u,v)) | robot.state()"
            )
        else:
            api_sigs = (
                "API (single-arm): "
                "robot.find(cam, text) | robot.measure(mask | ((cam, (u,v)))) | "
                "robot.goto((x,y,z), ...) | robot.gripper(opening) | "
                "robot.look(...) | robot.to_world(cam, (u,v)) | robot.state()"
            )
        api_block = f"{api_sigs}\n{api_ground_truth}"

    parts: list[str] = [role_line, api_block]
    if preserved_lines:
        parts.append("Frames & Constraints:\n" + "\n".join(preserved_lines))
    if cfg.enable_ril_dsl:
        parts.append(_ril_legend(dual_arm=cfg.dual_arm, raw_only=raw_only))
    return "\n".join(parts)
