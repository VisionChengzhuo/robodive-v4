"""Incremental SSE tool-argument / FlashCUA ``«...»`` parser and fail-fast streaming execution pipeline.

Supports:
1. Real-time streaming extraction of FlashCUA ``«...»`` action blocks (``!``, ``>``, ``|``)
   from SSE ``delta.content`` while ignoring ``<think>...</think>`` reasoning spans and
   respecting quoted strings inside ``«...»``; executes each block immediately upon closing
   ``»`` (dispatching safe read-only perception calls via ``perception_fn`` or compiled
   statements via ``executor_fn``) with zero EOF re-execution and strict fail-fast cancellation.
2. Streaming OpenAI-style SSE ``delta.tool_calls[].function.arguments`` JSON string
   unescaping (including split escape sequences and UTF-16 surrogate pairs across chunks)
   with AST-validated top-level statement boundary detection for structured ``python(code)``
   turns (``A0..A2`` when ``enable_ril_dsl=False``, or ``python(code)`` containing ``«...»``).
3. Sequential single-execution dispatch into a persistent kernel with immediate fail-fast
   abort and SSE stream cancellation on the first error.
"""

from __future__ import annotations

import ast
import inspect
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .action_dsl import (
    compile_cumulative_statements as _compile_cumulative_statements,
    compile_ril_or_python as _compile_ril_or_python,
    contains_flashcua_blocks as _contains_flashcua_blocks,
    count_flashcua_actions as _count_flashcua_actions,
    extract_flashcua_blocks as _extract_flashcua_blocks,
)
from .config import (
    DISALLOWED_PYTHON_CODE_ALIASES as _DISALLOWED_CODE_ALIASES,
    is_tool_error_output as _is_tool_error_output,
    strict_json_loads as _strict_json_loads,
)

_SAFE_PERCEPTION_OPS = frozenset({"find", "look", "world", "to_world", "measure"})
_PERCEPTION_OP_CANON = {
    "find": "find",
    "look": "look",
    "world": "to_world",
    "to_world": "to_world",
    "measure": "measure",
}
_STRICT_PERCEPTION_ATTRS = frozenset({"xyz", "center", "bbox"})
_ROBOT_OBJ_NAMES = frozenset({"robot", "left_robot", "right_robot"})
_PROTECTED_OR_DANGEROUS_NAMES = _ROBOT_OBJ_NAMES | _SAFE_PERCEPTION_OPS | frozenset(
    {"getattr", "setattr", "delattr", "eval", "exec", "globals", "locals", "vars", "__import__", "open", "compile"}
)
_ACCEPTED_TERMINAL_FINISH_REASONS = frozenset({"stop", "tool_calls", "function_call"})


def _is_strict_constant_literal(node: ast.AST) -> bool:
    """True ONLY for constant literals and pure nested containers of constant literals."""
    if isinstance(node, ast.Constant):
        return True
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_strict_constant_literal(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return (
            all(k is not None and _is_strict_constant_literal(k) for k in node.keys)
            and all(_is_strict_constant_literal(v) for v in node.values)
        )
    return False


def _eval_strict_literal_node(node: ast.AST) -> Any:
    if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
        val = node.operand.value
        return -val if isinstance(node.op, ast.USub) else +val
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Tuple):
        return tuple(_eval_strict_literal_node(e) for e in node.elts)
    if isinstance(node, ast.List):
        return [_eval_strict_literal_node(e) for e in node.elts]
    if isinstance(node, ast.Set):
        return {_eval_strict_literal_node(e) for e in node.elts}
    if isinstance(node, ast.Dict):
        return {
            _eval_strict_literal_node(k): _eval_strict_literal_node(v)
            for k, v in zip(node.keys, node.values)
            if k is not None
        }
    raise ValueError("Unsafe non-literal argument for immutable perception dispatch")


def _parse_single_flashcua_perception(
    stmt: str,
) -> tuple[bool, tuple[str, str | None, tuple[Any, ...], dict[str, Any]] | None]:
    """Match a standalone single-op read-only FlashCUA block (`find`/`look`/`world`/`measure`)."""
    stripped = stmt.strip()
    if not (stripped.startswith("«") and stripped.endswith("»")):
        return False, None
    inner = stripped[1:-1].strip()
    if not inner:
        return False, None

    # Reject compound sequences (`>` / `|`) outside string quotes & brackets.
    in_str: str | None = None
    bs = False
    depth = 0
    bang_pos = -1
    for i, ch in enumerate(inner):
        if in_str is not None:
            if bs:
                bs = False
            elif ch == "\\":
                bs = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ("'", '"'):
            in_str = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0:
            if ch in (">", "|"):
                return False, None
            if ch == "!" and bang_pos == -1:
                bang_pos = i

    if bang_pos <= 0:
        return False, None
    op_raw = inner[:bang_pos].strip()
    canon_op = _PERCEPTION_OP_CANON.get(op_raw)
    if canon_op is None:
        return False, None
    arg_str = inner[bang_pos + 1 :].strip()
    try:
        call_ast = ast.parse(f"_fn({arg_str})", mode="eval").body
    except SyntaxError:
        return False, None
    if not isinstance(call_ast, ast.Call):
        return False, None
    if any(isinstance(k, ast.keyword) and k.arg is None for k in call_ast.keywords):
        return False, None
    if not (
        all(_is_strict_constant_literal(a) for a in call_ast.args)
        and all(_is_strict_constant_literal(k.value) for k in call_ast.keywords)
    ):
        return False, None
    try:
        eval_args = tuple(_eval_strict_literal_node(a) for a in call_ast.args)
        eval_kwargs = {
            str(k.arg): _eval_strict_literal_node(k.value)
            for k in call_ast.keywords
            if k.arg is not None
        }
    except Exception:
        return False, None
    # Zero-arg `measure!` relies on stateful `last_find_by_scope` inside kernel; run via executor_fn.
    if canon_op == "measure" and not eval_args and not eval_kwargs:
        return False, None
    # Normalize FlashCUA flattened camera+pixel coordinates to match HexaShell signatures:
    #   robot.measure((cam, (u, v)))  (single 2-tuple target argument)
    #   robot.to_world(cam, (u, v), **kw)
    if canon_op == "measure" and not eval_kwargs:
        if len(eval_args) == 3 and isinstance(eval_args[0], str):
            eval_args = ((eval_args[0], (eval_args[1], eval_args[2])),)
        elif len(eval_args) == 2 and isinstance(eval_args[0], str):
            eval_args = ((eval_args[0], eval_args[1]),)
    elif canon_op == "to_world":
        if len(eval_args) == 3 and isinstance(eval_args[0], str):
            eval_args = (eval_args[0], (eval_args[1], eval_args[2]))
    return True, (canon_op, None, eval_args, eval_kwargs)


def _extract_immutable_perception_spec(
    stmt: str,
    bound_objs: dict[str, Any],
) -> tuple[bool, tuple[str, str | None, tuple[Any, ...], dict[str, Any]] | None]:
    """Match ONLY pure ``pass``/constant literal bindings or read-only ``«find|look|world|measure!...»`` blocks."""
    del bound_objs
    stripped = stmt.strip()
    if _contains_flashcua_blocks(stripped):
        blocks = _extract_flashcua_blocks(stripped)
        if len(blocks) == 1 and stripped == f"«{blocks[0]}»":
            return _parse_single_flashcua_perception(stripped)
        return False, None

    try:
        tree = ast.parse(stmt)
    except Exception:
        return False, None
    if not tree.body:
        return False, None
    for node in tree.body:
        if isinstance(node, ast.Pass):
            continue
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id not in _PROTECTED_OR_DANGEROUS_NAMES
            and _is_strict_constant_literal(node.value)
        ):
            continue
        return False, None
    return True, None


_CONTINUATION_HEADER_RE = re.compile(r"^(?:elif|else|except|finally|case)\b")
_DECORATOR_TARGET_RE = re.compile(r"^(?:@|def\b|async\s+def\b|class\b)")


def _is_compound_node(node: ast.stmt) -> bool:
    return isinstance(
        node,
        (
            ast.If,
            ast.For,
            ast.AsyncFor,
            ast.While,
            ast.With,
            ast.AsyncWith,
            ast.Try,
            ast.FunctionDef,
            ast.AsyncFunctionDef,
            ast.ClassDef,
        ),
    ) or (hasattr(ast, "Match") and isinstance(node, getattr(ast, "Match")))


def _advance_python_lexical_state(
    text: str,
    depth: int,
    in_string: str | None,
) -> tuple[int, str | None, bool]:
    """Advance ``(bracket_depth, in_string_quote, trailing_backslash)`` across ``text``."""
    i = 0
    n = len(text)
    in_comment = False

    while i < n:
        ch = text[i]
        if in_comment:
            if ch == "\n":
                in_comment = False
            i += 1
            continue

        if in_string is not None:
            if ch == "\\":
                i += 2
                continue
            if len(in_string) == 3:
                if text.startswith(in_string, i):
                    in_string = None
                    i += 3
                    continue
            else:
                if ch == in_string or ch == "\n":
                    in_string = None
            i += 1
            continue

        if ch == "#":
            in_comment = True
            i += 1
            continue
        if ch in ("'", '"'):
            if text.startswith(ch * 3, i):
                in_string = ch * 3
                i += 3
            else:
                in_string = ch
                i += 1
            continue
        if ch in ("(", "[", "{"):
            depth += 1
        elif ch in (")", "]", "}"):
            depth = max(0, depth - 1)
        i += 1

    trailing_backslash = False
    if text and in_string is None:
        last_line = text.rsplit("\n", 1)[-1]
        in_comment2 = False
        quote2: str | None = None
        j = 0
        while j < len(last_line):
            c = last_line[j]
            if in_comment2:
                break
            if quote2 is not None:
                if c == "\\":
                    j += 2
                    continue
                if last_line.startswith(quote2, j):
                    j += len(quote2)
                    quote2 = None
                    continue
                j += 1
                continue
            if c == "#":
                in_comment2 = True
                break
            if c in ("'", '"'):
                if last_line.startswith(c * 3, j):
                    quote2 = c * 3
                    j += 3
                else:
                    quote2 = c
                    j += 1
                continue
            j += 1
        if not in_comment2 and last_line.rstrip(" \t\r").endswith("\\"):
            stripped = last_line.rstrip(" \t\r")
            bs_count = len(stripped) - len(stripped.rstrip("\\"))
            trailing_backslash = (bs_count % 2) == 1

    return depth, in_string, trailing_backslash


def _scan_python_lexical_state(text: str) -> tuple[int, bool, bool]:
    """Return ``(bracket_depth, in_string, trailing_backslash)`` at the end of ``text``."""
    depth, in_str, trailing_bs = _advance_python_lexical_state(text, 0, None)
    return depth, in_str is not None, trailing_bs


class IncrementalToolArgsParser:
    """Incrementally extract SSE ``«...»`` action blocks or JSON ``python(code)`` statements."""

    def __init__(
        self,
        *,
        raw_text: bool = False,
        enable_ril_dsl: bool = True,
        split_midblock_perception: bool = False,
    ) -> None:
        self.raw_text = raw_text
        self.enable_ril_dsl = bool(enable_ril_dsl)
        self.split_midblock_perception = bool(split_midblock_perception)
        self._reset_json_state()
        self._code_buf = ""
        self._think_buf = ""
        self._in_think = False
        self._fc_in_block = False
        self._fc_buf = ""
        self._fc_in_str: str | None = None
        self._fc_bs = False
        self._fc_in_comment = False
        self._fc_depth = 0
        self._midblock_flags: list[bool] = []
        self.ambiguous_code_args: bool = False
        self.raw_abort_reason: str | None = None
        self.raw_tool_calls: list[dict[str, Any]] = []
        self._emitted_count = 0

    def pop_midblock_flags(self, count: int) -> list[bool]:
        out = self._midblock_flags[:count]
        del self._midblock_flags[:count]
        if len(out) < count:
            out.extend([False] * (count - len(out)))
        return out

    def _reset_json_state(self) -> None:
        self._json_state = "RAW" if self.raw_text else "SEEK_OBJ"
        self._escape_pending = False
        self._unicode_buf: str | None = None
        self._pending_high_surrogate: int | None = None
        self._key_buf: list[str] = []
        self._current_key: str = ""
        self._locked_target_key: str | None = None
        self._skip_depth = 0
        self._skip_in_str = False
        self._target_string_closed = False
        self._seen_keys: set[str] = set()
        self.ambiguous_code_args = False
        self.invalid_args_reason: str | None = None

    @property
    def is_complete(self) -> bool:
        if self.raw_text or self.ambiguous_code_args:
            return False
        return self._json_state == "DONE"

    def is_complete_at_eof(self) -> bool:
        return self.is_complete

    def feed(self, delta_str: str) -> list[str]:
        """Feed an SSE delta chunk and return newly completed blocks / top-level statements."""
        if not delta_str:
            return []
        if self.raw_text:
            return self._feed_raw_text(delta_str)
        self._consume_json_chunk(delta_str)
        return self._drain_complete_statements(final=(self._json_state == "DONE"))

    def flush(self) -> list[str]:
        """Flush any trailing statement or finalize unclosed ``«...»`` state at EOF."""
        if self.raw_text:
            return self._flush_raw_text()
        if self._pending_high_surrogate is not None:
            self._code_buf += chr(self._pending_high_surrogate)
            self._pending_high_surrogate = None
        if self._unicode_buf is not None:
            self._code_buf += "\\u" + self._unicode_buf
            self._unicode_buf = None
        if self._escape_pending:
            self._code_buf += "\\"
            self._escape_pending = False
        return self._drain_complete_statements(final=True)

    # ------------------------------------------------------------------
    # Incremental JSON string unescaping
    # ------------------------------------------------------------------

    def _unescape_step(self, ch: str, target: list[str]) -> str:
        """Process one character inside a JSON string."""
        if self._unicode_buf is not None:
            if len(self._unicode_buf) < 4 and ch in "0123456789abcdefABCDEF":
                self._unicode_buf += ch
                if len(self._unicode_buf) == 4:
                    codepoint = int(self._unicode_buf, 16)
                    self._unicode_buf = None
                    if 0xD800 <= codepoint <= 0xDBFF:
                        if self._pending_high_surrogate is not None:
                            target.append(chr(self._pending_high_surrogate))
                        self._pending_high_surrogate = codepoint
                    elif 0xDC00 <= codepoint <= 0xDFFF and self._pending_high_surrogate is not None:
                        combined = 0x10000 + ((self._pending_high_surrogate - 0xD800) << 10) + (codepoint - 0xDC00)
                        target.append(chr(combined))
                        self._pending_high_surrogate = None
                    else:
                        if self._pending_high_surrogate is not None:
                            target.append(chr(self._pending_high_surrogate))
                            self._pending_high_surrogate = None
                        target.append(chr(codepoint))
                return "char"
            if self._pending_high_surrogate is not None:
                target.append(chr(self._pending_high_surrogate))
                self._pending_high_surrogate = None
            target.append("\\u" + self._unicode_buf)
            self._unicode_buf = None

        if self._escape_pending:
            self._escape_pending = False
            if ch == "u":
                self._unicode_buf = ""
                return "char"
            if self._pending_high_surrogate is not None:
                target.append(chr(self._pending_high_surrogate))
                self._pending_high_surrogate = None
            if ch == "n":
                target.append("\n")
            elif ch == "r":
                target.append("\r")
            elif ch == "t":
                target.append("\t")
            elif ch == "b":
                target.append("\b")
            elif ch == "f":
                target.append("\f")
            elif ch in ('"', "\\", "/"):
                target.append(ch)
            else:
                target.append("\\" + ch)
            return "char"

        if self._pending_high_surrogate is not None and ch != "\\":
            target.append(chr(self._pending_high_surrogate))
            self._pending_high_surrogate = None

        if ch == "\\":
            self._escape_pending = True
            return "char"

        if ch == '"':
            if self._pending_high_surrogate is not None:
                target.append(chr(self._pending_high_surrogate))
                self._pending_high_surrogate = None
            return "end"

        target.append(ch)
        return "char"

    def _consume_json_chunk(self, delta_str: str) -> None:
        out_chars: list[str] = []
        i = 0
        n = len(delta_str)
        while i < n:
            ch = delta_str[i]
            state = self._json_state

            if state == "SEEK_OBJ":
                if ch.isspace():
                    i += 1
                    continue
                if ch == "{":
                    self._json_state = "SEEK_KEY"
                    i += 1
                    continue
                self.ambiguous_code_args = True
                self.invalid_args_reason = "non_json_object_tool_args"
                self._json_state = "INVALID"
                i += 1
                continue

            if state == "SEEK_KEY":
                if ch.isspace() or ch == ",":
                    i += 1
                    continue
                if ch == "}":
                    self._json_state = "DONE"
                    i += 1
                    continue
                if ch == '"':
                    self._key_buf.clear()
                    self._json_state = "IN_KEY"
                    i += 1
                    continue
                self._json_state = "INVALID"
                i += 1
                continue

            if state == "IN_KEY":
                res = self._unescape_step(ch, self._key_buf)
                if res == "end":
                    self._current_key = "".join(self._key_buf)
                    if not self._current_key:
                        self.ambiguous_code_args = True
                        self.invalid_args_reason = "empty_json_key"
                        self._json_state = "INVALID"
                    elif self._current_key in self._seen_keys:
                        self.ambiguous_code_args = True
                        self.invalid_args_reason = "duplicate_json_key"
                        self._json_state = "INVALID"
                    elif self._current_key in _DISALLOWED_CODE_ALIASES:
                        self.ambiguous_code_args = True
                        self.invalid_args_reason = f"disallowed_code_alias:{self._current_key}"
                        self._json_state = "INVALID"
                    else:
                        self._seen_keys.add(self._current_key)
                        self._json_state = "SEEK_COLON"
                i += 1
                continue

            if state == "SEEK_COLON":
                if ch.isspace():
                    i += 1
                    continue
                if ch == ":":
                    self._json_state = "SEEK_VAL"
                    i += 1
                    continue
                self._json_state = "INVALID"
                i += 1
                continue

            if state == "SEEK_VAL":
                if ch.isspace():
                    i += 1
                    continue
                if self._current_key == "code" and self._locked_target_key is None and ch == '"':
                    self._locked_target_key = self._current_key
                    self._json_state = "IN_TARGET_STR"
                    i += 1
                    continue
                if ch == '"':
                    self._json_state = "IN_SKIP_STR"
                    i += 1
                    continue
                if ch in "{[":
                    self._skip_depth = 1
                    self._skip_in_str = False
                    self._json_state = "IN_SKIP_COMPOUND"
                    i += 1
                    continue
                self._json_state = "IN_SKIP_PRIMITIVE"
                i += 1
                continue

            if state == "IN_TARGET_STR":
                res = self._unescape_step(ch, out_chars)
                if res == "end":
                    self._target_string_closed = True
                    self._json_state = "SEEK_KEY"
                i += 1
                continue

            if state == "IN_SKIP_STR":
                dummy: list[str] = []
                res = self._unescape_step(ch, dummy)
                if res == "end":
                    self._json_state = "SEEK_KEY"
                i += 1
                continue

            if state == "IN_SKIP_COMPOUND":
                if self._skip_in_str:
                    dummy = []
                    if self._unescape_step(ch, dummy) == "end":
                        self._skip_in_str = False
                else:
                    if ch == '"':
                        self._skip_in_str = True
                    elif ch in "{[":
                        self._skip_depth += 1
                    elif ch in "}]":
                        self._skip_depth -= 1
                        if self._skip_depth <= 0:
                            self._json_state = "SEEK_KEY"
                i += 1
                continue

            if state == "IN_SKIP_PRIMITIVE":
                if ch == ",":
                    self._json_state = "SEEK_KEY"
                elif ch == "}":
                    self._json_state = "DONE"
                i += 1
                continue

            if state == "DONE":
                if not ch.isspace():
                    self.ambiguous_code_args = True
                    self.invalid_args_reason = "trailing_data_after_json_object"
                i += 1
                continue

            if state == "INVALID":
                i += 1
                continue

        if out_chars:
            self._code_buf += "".join(out_chars)

    # ------------------------------------------------------------------
    # Incremental FlashCUA «...» streaming scanner (raw delta.content)
    # ------------------------------------------------------------------

    def _strip_think_incremental(self, chunk: str, *, final: bool = False) -> str:
        """Incrementally strip ``<think>...</think>`` spans across arbitrary chunk splits."""
        self._think_buf += chunk
        visible_parts: list[str] = []
        open_tag = "<think>"
        close_tag = "</think>"

        while self._think_buf:
            if self._in_think:
                end_idx = self._think_buf.find(close_tag)
                if end_idx != -1:
                    self._think_buf = self._think_buf[end_idx + len(close_tag) :]
                    self._in_think = False
                    continue
                if final:
                    self._think_buf = ""
                else:
                    keep = len(close_tag) - 1
                    if len(self._think_buf) > keep:
                        self._think_buf = self._think_buf[-keep:]
                break

            start_idx = self._think_buf.find(open_tag)
            if start_idx != -1:
                if start_idx > 0:
                    visible_parts.append(self._think_buf[:start_idx])
                self._think_buf = self._think_buf[start_idx + len(open_tag) :]
                self._in_think = True
                continue

            if final:
                visible_parts.append(self._think_buf)
                self._think_buf = ""
                break

            hold = 0
            max_prefix = min(len(open_tag) - 1, len(self._think_buf))
            for k in range(max_prefix, 0, -1):
                if open_tag.startswith(self._think_buf[-k:]):
                    hold = k
                    break
            if hold > 0:
                if len(self._think_buf) > hold:
                    visible_parts.append(self._think_buf[:-hold])
                    self._think_buf = self._think_buf[-hold:]
            else:
                visible_parts.append(self._think_buf)
                self._think_buf = ""
            break

        return "".join(visible_parts)

    def _feed_raw_text(self, chunk: str, *, final: bool = False) -> list[str]:
        if self.raw_abort_reason is not None:
            return []
        visible = self._strip_think_incremental(chunk, final=final)
        emitted: list[str] = []
        for ch in visible:
            if not self._fc_in_block:
                if ch == "«":
                    self._fc_in_block = True
                    self._fc_buf = "«"
                    self._fc_in_str = None
                    self._fc_bs = False
                    self._fc_in_comment = False
                    self._fc_depth = 0
                continue

            self._fc_buf += ch
            is_py_blk = self._fc_buf[1:].lstrip().startswith("py!")
            if is_py_blk and self._fc_in_comment:
                if ch == "\n":
                    self._fc_in_comment = False
                continue
            if self._fc_in_str is not None:
                if self._fc_bs:
                    self._fc_bs = False
                elif ch == "\\":
                    self._fc_bs = True
                elif ch == self._fc_in_str:
                    self._fc_in_str = None
                continue

            if is_py_blk and ch == "#":
                self._fc_in_comment = True
            elif ch in ("'", '"'):
                self._fc_in_str = ch
            elif ch in "([{":
                self._fc_depth += 1
            elif ch in ")]}":
                self._fc_depth = max(0, self._fc_depth - 1)
            elif ch == "«":
                self.raw_abort_reason = "malformed_flashcua_block"
                self._fc_in_block = False
                self._fc_buf = ""
                self._fc_in_str = None
                self._fc_bs = False
                self._fc_in_comment = False
                self._fc_depth = 0
                return emitted
            elif (
                ch == ">"
                and not is_py_blk
                and self._fc_depth == 0
                and self.enable_ril_dsl
                and self.split_midblock_perception
            ):
                prefix_inner = self._fc_buf[1:-1].strip()
                if prefix_inner:
                    cand_blk = f"«{prefix_inner}»"
                    ok_imm, _ = _parse_single_flashcua_perception(cand_blk)
                    if ok_imm:
                        self._emitted_count += 1
                        self._midblock_flags.append(True)
                        emitted.append(cand_blk)
                        self._fc_buf = "«"
                        self._fc_in_str = None
                        self._fc_bs = False
                        self._fc_in_comment = False
                        self._fc_depth = 0
            elif ch == "»" and self._fc_depth == 0:
                blk = self._fc_buf
                self._fc_in_block = False
                self._fc_buf = ""
                self._fc_in_str = None
                self._fc_bs = False
                self._fc_in_comment = False
                self._fc_depth = 0
                if not blk[1:-1].strip():
                    self.raw_abort_reason = "empty_flashcua_block"
                    return emitted
                if self.enable_ril_dsl:
                    self._emitted_count += 1
                    self._midblock_flags.append(False)
                    emitted.append(blk)

        return emitted

    def _flush_raw_text(self) -> list[str]:
        emitted = self._feed_raw_text("", final=True)
        if self._fc_in_block:
            if self.raw_abort_reason is None:
                self.raw_abort_reason = "truncated_flashcua_block"
            self._fc_in_block = False
            self._fc_buf = ""
            self._fc_in_str = None
            self._fc_bs = False
        return emitted

    # ------------------------------------------------------------------
    # AST-validated top-level statement boundary detection (structured code)
    # ------------------------------------------------------------------

    def _drain_complete_statements(self, *, final: bool) -> list[str]:
        emitted: list[str] = []
        while self._code_buf:
            self._last_pop_midblock = False
            stmt, rest = self._pop_next_statement(self._code_buf, final=final)
            if stmt is None:
                break
            self._code_buf = rest
            if stmt.strip():
                self._emitted_count += 1
                self._midblock_flags.append(bool(self._last_pop_midblock))
                emitted.append(stmt)
        return emitted

    def _pop_next_statement(self, buf: str, *, final: bool) -> tuple[str | None, str]:
        if not buf.strip():
            return (None, "") if final else (None, buf)

        lines = buf.splitlines(keepends=True)
        lead = 0
        while lead < len(lines) and not lines[lead].strip():
            lead += 1
        if lead > 0:
            buf = "".join(lines[lead:])
            lines = lines[lead:]
            if not lines:
                return None, ""

        # Fast-path FlashCUA «...» block embedded inside structured python(code).
        if self.enable_ril_dsl and lines[0].lstrip().startswith("«"):
            in_str: str | None = None
            bs = False
            fc_depth = 0
            acc_chars: list[str] = []
            started = False
            open_pos = -1
            for idx_ch, ch in enumerate(buf):
                acc_chars.append(ch)
                if not started:
                    if ch == "«":
                        started = True
                        open_pos = len(acc_chars)
                    continue
                if in_str is not None:
                    if bs:
                        bs = False
                    elif ch == "\\":
                        bs = True
                    elif ch == in_str:
                        in_str = None
                    continue
                if ch in ("'", '"'):
                    in_str = ch
                elif ch in "([{":
                    fc_depth += 1
                elif ch in ")]}":
                    fc_depth = max(0, fc_depth - 1)
                elif ch == ">" and fc_depth == 0 and self.split_midblock_perception:
                    prefix_inner = "".join(acc_chars[open_pos:-1]).strip()
                    if prefix_inner:
                        cand_blk = f"«{prefix_inner}»"
                        ok_imm, _ = _parse_single_flashcua_perception(cand_blk)
                        if ok_imm:
                            self._last_pop_midblock = True
                            rest_after = "«" + buf[idx_ch + 1 :]
                            return cand_blk, rest_after
                elif ch == "»":
                    rest_after = buf[idx_ch + 1 :]
                    return "".join(acc_chars).strip(), rest_after
            if final:
                return buf.rstrip("\r\n"), ""
            return None, buf

        acc = ""
        in_compound_or_decorator = False
        pending_decorator = False
        last_valid_compound_end: int | None = None

        for idx, line in enumerate(lines):
            stripped = line.strip()
            prev_depth, prev_in_str, prev_bs = _scan_python_lexical_state(acc) if acc else (0, False, False)

            if (
                in_compound_or_decorator
                and last_valid_compound_end is not None
                and prev_depth == 0
                and not prev_in_str
                and not prev_bs
                and (line.endswith("\n") or final)
                and stripped
                and not stripped.startswith("#")
                and not line[0].isspace()
            ):
                between = "".join(lines[last_valid_compound_end:idx])
                between_has_code = any(
                    ln.strip() and not ln.strip().startswith("#") for ln in between.splitlines()
                )
                if not between_has_code:
                    if pending_decorator and _DECORATOR_TARGET_RE.match(stripped):
                        pass
                    elif not _CONTINUATION_HEADER_RE.match(stripped):
                        candidate = "".join(lines[:last_valid_compound_end]).rstrip("\r\n")
                        rest = "".join(lines[last_valid_compound_end:])
                        return candidate, rest

            acc += line
            ends_with_nl = line.endswith("\n")
            if not ends_with_nl and not final:
                break

            depth, in_str, trailing_bs = _scan_python_lexical_state(acc)
            if depth != 0 or in_str or trailing_bs:
                continue

            if not acc.strip():
                continue

            non_comment = [ln for ln in acc.splitlines() if ln.strip() and not ln.strip().startswith("#")]
            if not non_comment:
                if final:
                    return acc.rstrip("\r\n"), "".join(lines[idx + 1 :])
                continue

            last_non_comment = non_comment[-1].lstrip()
            if last_non_comment.startswith("@"):
                in_compound_or_decorator = True
                pending_decorator = True
                continue

            try:
                parse_src = (
                    _compile_ril_or_python(acc, dual_arm=False)
                    if (self.enable_ril_dsl and _compile_ril_or_python is not None and _contains_flashcua_blocks(acc))
                    else acc
                )
                tree = ast.parse(parse_src)
            except (SyntaxError, UnicodeEncodeError, ValueError):
                continue

            if not tree.body:
                continue

            if len(tree.body) == 1 and not _is_compound_node(tree.body[0]):
                if not in_compound_or_decorator:
                    return acc.rstrip("\r\n"), "".join(lines[idx + 1 :])
                last_valid_compound_end = idx + 1
                pending_decorator = False
            else:
                in_compound_or_decorator = True
                pending_decorator = False
                last_valid_compound_end = idx + 1

        if final:
            candidate = buf.rstrip("\r\n")
            if candidate.strip():
                return candidate, ""
            return None, ""

        return None, buf


@dataclass
class StreamTurnResult:
    assistant_text: str = ""
    assistant_reasoning: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    consumed_call_ids: set[str] = field(default_factory=set)
    tool_output: str = ""
    pictures: list[Any] = field(default_factory=list)
    aborted_early: bool = False
    abort_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    ttft_s: float = 0.0
    total_s: float = 0.0
    dispatched_statements: int = 0
    executed_calls: dict[int, list[str]] = field(default_factory=dict)
    call_outputs_by_id: dict[str, str] = field(default_factory=dict)
    call_lifecycles: dict[int, str] = field(default_factory=dict)
    turn_compiler: Any = None
    confirmed_ril_macro_count: int = 0


def _extract_exec_outcome(raw_res: Any) -> tuple[bool, str, list[Any], str | None]:
    """Normalize executor_fn return value into ``(ok, output_text, pictures, error_reason)``."""
    if raw_res is None:
        return True, "", [], None

    if isinstance(raw_res, tuple):
        if len(raw_res) == 3 and isinstance(raw_res[0], bool):
            ok, out, pics = raw_res
            text = "" if out is None else str(out)
            err = None if ok else (text or "execution error")
            return ok, text, list(pics or []), err
        if len(raw_res) == 2:
            out, pics = raw_res
            text = "" if out is None else str(out)
            err = text if _is_tool_error_output(text) else None
            return err is None, text, list(pics or []), err

    if isinstance(raw_res, dict):
        text = str(raw_res.get("output") or raw_res.get("text") or raw_res.get("tool_output") or "")
        pics = list(raw_res.get("pictures") or [])
        halt = raw_res.get("halt") or raw_res.get("status")
        if raw_res.get("ok") is False or halt in ("NotExecuted", "Blocked", "Dropped") or raw_res.get("error"):
            reason = str(raw_res.get("error") or halt or text or "execution error")
            return False, text or reason, pics, reason
        if _is_tool_error_output(text):
            return False, text, pics, text.splitlines()[0][:200]
        return True, text, pics, None

    if hasattr(raw_res, "ok") or hasattr(raw_res, "halt") or hasattr(raw_res, "error"):
        text = str(getattr(raw_res, "output", None) or getattr(raw_res, "text", "") or "")
        pics = list(getattr(raw_res, "pictures", None) or [])
        halt = getattr(raw_res, "halt", None)
        err_attr = getattr(raw_res, "error", None)
        ok_attr = getattr(raw_res, "ok", True)
        if ok_attr is False or halt in ("NotExecuted", "Blocked", "Dropped") or err_attr:
            reason = str(err_attr or halt or text or "execution error")
            return False, text or reason, pics, reason
        if _is_tool_error_output(text):
            return False, text, pics, text.splitlines()[0][:200]
        return True, text, pics, None

    text = str(raw_res)
    if _is_tool_error_output(text):
        return False, text, [], text.splitlines()[0][:200]
    return True, text, [], None


def _is_finished_exec_result(raw_res: Any) -> bool:
    if isinstance(raw_res, dict):
        return bool(raw_res.get("finished"))
    return bool(getattr(raw_res, "finished", False))


def _close_stream(stream: Any) -> None:
    if stream is None:
        return
    close_fn = getattr(stream, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


_SSE_DONE = object()


def _parse_sse_chunk(raw_item: Any) -> Any:
    if raw_item is None:
        return None
    if isinstance(raw_item, dict):
        return raw_item
    if isinstance(raw_item, bytes):
        raw_item = raw_item.decode("utf-8", "replace")
    if isinstance(raw_item, str):
        s = raw_item.strip()
        if not s or s.startswith(":") or s.startswith(("event:", "id:", "retry:")):
            return None
        if s.startswith("data:"):
            s = s[5:].strip()
        if not s:
            return None
        if s == "[DONE]":
            return _SSE_DONE
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise ValueError("expected JSON object in SSE data event")
        return obj
    return None


def compile_cumulative_statement(
    cum_raw_stmts: list[str],
    *,
    dual_arm: bool = False,
    auto_print_unbound: bool = False,
    soft_guards: bool = False,
) -> str:
    """Compile the last statement in ``cum_raw_stmts`` via compiler-owned boundary tracking."""
    if not cum_raw_stmts:
        return ""
    latest = cum_raw_stmts[-1]
    if _compile_cumulative_statements is not None:
        compiled_list = _compile_cumulative_statements(
            cum_raw_stmts,
            dual_arm=dual_arm,
            auto_print_unbound=auto_print_unbound,
            soft_guards=soft_guards,
        )
        return compiled_list[-1] if compiled_list else latest
    if _compile_ril_or_python is None:
        return latest
    return _compile_ril_or_python(
        latest,
        dual_arm=dual_arm,
        auto_print_unbound=auto_print_unbound,
        soft_guards=soft_guards,
    )


class CumulativeRILCompiler:
    """Stateful per-turn cumulative FlashCUA compiler preserving cross-block guards."""

    def __init__(
        self,
        *,
        dual_arm: bool = False,
        enable_ril_dsl: bool = True,
        auto_print_unbound: bool = False,
        soft_guards: bool = False,
    ) -> None:
        self.dual_arm = bool(dual_arm)
        self.enable_ril_dsl = bool(enable_ril_dsl)
        self.auto_print_unbound = bool(auto_print_unbound)
        self.soft_guards = bool(soft_guards)
        self.history: list[str] = []
        self._tracked_vars: set[str] = set()
        self._seen_internal_idents: set[str] = set()

    @staticmethod
    def _is_pure_passthrough(stmt: str, tracked_vars: set[str]) -> bool:
        if _contains_flashcua_blocks(stmt) or "robot." in stmt:
            return False
        stripped = stmt.lstrip()
        if stripped != stmt or "\n" in stmt or stmt.rstrip().endswith(":"):
            return False
        if stripped.startswith(
            (
                "if ",
                "elif ",
                "else:",
                "for ",
                "async for ",
                "while ",
                "try:",
                "except",
                "finally:",
                "with ",
                "async with ",
                "def ",
                "async def ",
                "class ",
                "assert ",
                "continue",
                "break",
            )
        ):
            return False
        if tracked_vars:
            idents = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", stmt))
            if idents & tracked_vars:
                return False
        return True

    def compile_next(self, stmt: str) -> str:
        if not self.enable_ril_dsl:
            return stmt
        if self._is_pure_passthrough(stmt, self._tracked_vars):
            for ident in re.findall(r"\b_(?:ril|fc)_[A-Za-z0-9_]*\b", stmt):
                if ident not in self._seen_internal_idents:
                    self._seen_internal_idents.add(ident)
                    self.history.append(f"# {ident}")
            return stmt

        candidate = self.history + [stmt]
        compiled = compile_cumulative_statement(
            candidate,
            dual_arm=self.dual_arm,
            auto_print_unbound=self.auto_print_unbound,
            soft_guards=self.soft_guards,
        )
        self.history.append(stmt)
        for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=\n]+)?=(?!=)", stmt):
            self._tracked_vars.add(m.group(1))
        return compiled

    def clone(self) -> CumulativeRILCompiler:
        c = CumulativeRILCompiler(
            dual_arm=self.dual_arm,
            enable_ril_dsl=self.enable_ril_dsl,
            auto_print_unbound=self.auto_print_unbound,
            soft_guards=self.soft_guards,
        )
        c.history = list(self.history)
        c._tracked_vars = set(self._tracked_vars)
        c._seen_internal_idents = set(self._seen_internal_idents)
        return c

    def copy_state_from(self, other: CumulativeRILCompiler) -> None:
        self.history = list(other.history)
        self._tracked_vars = set(other._tracked_vars)
        self._seen_internal_idents = set(other._seen_internal_idents)


class StreamPipeline:
    """Streams SSE chunks, executing ``«...»`` blocks on ``»`` or tool arguments fail-fast."""

    def __init__(
        self,
        *,
        enable_ril_dsl: bool = False,
        dual_arm: bool = False,
        compile_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.enable_ril_dsl = enable_ril_dsl
        self.dual_arm = dual_arm
        self.compile_fn = compile_fn

    def run_streaming_turn(
        self,
        gateway_stream_fn: Callable[..., Iterable[Any]],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        executor_fn: Callable[[str], Any],
        *,
        on_preencode_hook: Callable[[StreamTurnResult], Any] | None = None,
        deadline: float | None = None,
        enable_ril_dsl: bool | None = None,
        on_statement_executed: Callable[[int | None, str, Any], None] | None = None,
        on_call_reconcile: Callable[[int, str], None] | None = None,
        turn_compiler: CumulativeRILCompiler | None = None,
        perception_fn: Callable[..., Any] | None = None,
    ) -> StreamTurnResult:
        t0 = time.monotonic()
        use_ril = self.enable_ril_dsl if enable_ril_dsl is None else bool(enable_ril_dsl)
        result = StreamTurnResult()
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        outputs: list[str] = []
        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        seen_call_ids: dict[str, int] = {}
        explicit_id_by_idx: dict[int, str] = {}
        explicit_empty_id_idxs: set[int] = set()
        parsers_by_idx: dict[int, IncrementalToolArgsParser] = {}
        pending_args_by_idx: dict[int, list[str]] = {}
        queued_stmts_by_idx: dict[int, list[str]] = {}
        queued_midblock_by_idx: dict[int, list[bool]] = {}
        deferred_actuation_by_idx: dict[int, list[str]] = {}
        perception_objs_by_idx: dict[int, dict[str, Any]] = {}
        executed_indices: set[int] = set()
        executed_stmts_by_idx: dict[int, list[str]] = {}
        outputs_by_idx: dict[int, list[str]] = {}
        call_lifecycle_by_idx: dict[int, str] = {}
        raw_stmts: list[str] = []
        raw_failed_stmts: list[str] = []
        raw_outputs: list[str] = []
        active_turn_compiler = (
            turn_compiler
            if turn_compiler is not None
            else CumulativeRILCompiler(dual_arm=self.dual_arm, enable_ril_dsl=use_ril)
        )
        result.turn_compiler = active_turn_compiler
        split_midblock = perception_fn is not None and use_ril
        raw_text_parser = IncrementalToolArgsParser(
            raw_text=True,
            enable_ril_dsl=use_ril,
            split_midblock_perception=split_midblock,
        )
        next_exec_idx = 0
        streaming_halted_at_non_python = False
        raw_finished = False
        ttft_recorded = False
        last_finish_reason: str | None = None
        saw_done_sentinel = False

        perception_accepts_target_var = False
        perception_accepts_compiled = False
        if perception_fn is not None:
            try:
                sig = inspect.signature(perception_fn)
                has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                perception_accepts_target_var = "target_var" in sig.parameters or has_var_kw
                perception_accepts_compiled = "compiled" in sig.parameters
            except Exception:
                perception_accepts_target_var = False
                perception_accepts_compiled = False

        stream = gateway_stream_fn(messages, tools)
        stream_cm = stream if hasattr(stream, "__enter__") and hasattr(stream, "__exit__") else None
        if stream_cm is not None:
            stream_iter_obj = stream_cm.__enter__()
        else:
            stream_iter_obj = stream

        def _compile_with_history(stmt: str, call_idx: int | None) -> str:
            if self.compile_fn is not None:
                return self.compile_fn(stmt)
            del call_idx
            return active_turn_compiler.compile_next(stmt)

        def _validate_block_compilation(block: str) -> bool:
            """Dry-compile and syntax-check a complete ``«...»`` block before execution."""
            try:
                if self.compile_fn is not None:
                    comp = self.compile_fn(block)
                else:
                    dry_compiler = active_turn_compiler.clone()
                    comp = dry_compiler.compile_next(block)
                ast.parse(comp, mode="exec")
                return True
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                outputs.append(err_msg)
                raw_outputs.append(err_msg)
                raw_failed_stmts.append(block)
                if on_statement_executed is not None:
                    on_statement_executed(None, block, {"ok": False, "error": err_msg, "output": err_msg})
                result.aborted_early = True
                result.abort_reason = err_msg
                return False

        def _dispatch_perception(
            stmt: str,
            call_idx: int | None,
            op_spec: tuple[str, str | None, tuple[Any, ...], dict[str, Any]] | None,
        ) -> bool:
            if deadline is not None and time.monotonic() > deadline:
                err_msg = "deadline exceeded"
                outputs.append(err_msg)
                if call_idx is not None:
                    outputs_by_idx.setdefault(call_idx, []).append(err_msg)
                else:
                    raw_outputs.append(err_msg)
                result.aborted_early = True
                result.abort_reason = err_msg
                return False
            if op_spec is None:
                return True
            assert perception_fn is not None
            op_name, target_var, eval_args, eval_kwargs = op_spec
            try:
                dry_compiler = active_turn_compiler.clone() if self.compile_fn is None else None
                compiled = (
                    self.compile_fn(stmt)
                    if self.compile_fn is not None
                    else dry_compiler.compile_next(stmt)  # type: ignore[union-attr]
                )
                comp_tree = ast.parse(compiled, mode="exec")
                # Allow either single statement or `[var = call, print(var)]` from auto_print_unbound.
                is_assign_plus_print = (
                    len(comp_tree.body) == 2
                    and isinstance(comp_tree.body[0], ast.Assign)
                    and len(comp_tree.body[0].targets) == 1
                    and isinstance(comp_tree.body[0].targets[0], ast.Name)
                    and isinstance(comp_tree.body[1], ast.Expr)
                    and isinstance(comp_tree.body[1].value, ast.Call)
                    and isinstance(comp_tree.body[1].value.func, ast.Name)
                    and comp_tree.body[1].value.func.id == "print"
                    and len(comp_tree.body[1].value.args) == 1
                    and isinstance(comp_tree.body[1].value.args[0], ast.Name)
                    and comp_tree.body[1].value.args[0].id == comp_tree.body[0].targets[0].id
                )
                # If compilation produced multi-statement guard code, let executor_fn execute it safely.
                if len(comp_tree.body) != 1 and not is_assign_plus_print:
                    return _dispatch_statement(stmt, call_idx)
                eff_target_var = target_var
                if (
                    eff_target_var is None
                    and isinstance(comp_tree.body[0], ast.Assign)
                    and len(comp_tree.body[0].targets) == 1
                    and isinstance(comp_tree.body[0].targets[0], ast.Name)
                ):
                    eff_target_var = comp_tree.body[0].targets[0].id
                if dry_compiler is not None:
                    active_turn_compiler.copy_state_from(dry_compiler)

                result.dispatched_statements += 1
                if use_ril:
                    result.confirmed_ril_macro_count += _count_flashcua_actions(stmt)
                if call_idx is not None:
                    executed_indices.add(call_idx)
                    executed_stmts_by_idx.setdefault(call_idx, []).append(compiled)
                else:
                    raw_stmts.append(compiled)
                if perception_accepts_compiled and perception_accepts_target_var:
                    exec_res = perception_fn(
                        op_name,
                        eval_args,
                        eval_kwargs,
                        target_var=eff_target_var,
                        compiled=compiled,
                    )
                elif perception_accepts_compiled:
                    exec_res = perception_fn(
                        op_name,
                        eval_args,
                        eval_kwargs,
                        compiled=compiled,
                    )
                elif perception_accepts_target_var:
                    exec_res = perception_fn(op_name, eval_args, eval_kwargs, target_var=eff_target_var)
                else:
                    exec_res = perception_fn(op_name, eval_args, eval_kwargs)
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                outputs.append(err_msg)
                if call_idx is not None:
                    executed_indices.add(call_idx)
                    outputs_by_idx.setdefault(call_idx, []).append(err_msg)
                else:
                    raw_outputs.append(err_msg)
                if on_statement_executed is not None:
                    on_statement_executed(call_idx, stmt, {"ok": False, "error": err_msg, "output": err_msg})
                result.aborted_early = True
                result.abort_reason = err_msg
                return False

            if target_var and call_idx is not None:
                val_obj = exec_res.get("value", exec_res) if isinstance(exec_res, dict) else exec_res
                perception_objs_by_idx.setdefault(call_idx, {})[target_var] = val_obj
            if on_statement_executed is not None:
                on_statement_executed(call_idx, stmt, exec_res)
            ok, out_text, out_pics, err_reason = _extract_exec_outcome(exec_res)
            if out_text:
                outputs.append(out_text)
                if call_idx is not None:
                    outputs_by_idx.setdefault(call_idx, []).append(out_text)
                else:
                    raw_outputs.append(out_text)
            if out_pics:
                result.pictures.extend(out_pics)
            if not ok:
                result.aborted_early = True
                result.abort_reason = err_reason or out_text or "execution error"
                return False
            return True

        def _dispatch_statement(
            stmt: str,
            call_idx: int | None,
            *,
            precompiled: str | None = None,
        ) -> bool:
            nonlocal raw_finished
            if deadline is not None and time.monotonic() > deadline:
                err_msg = "deadline exceeded"
                outputs.append(err_msg)
                if call_idx is not None:
                    outputs_by_idx.setdefault(call_idx, []).append(err_msg)
                else:
                    raw_outputs.append(err_msg)
                result.aborted_early = True
                result.abort_reason = err_msg
                return False

            compiled = stmt
            compiled_ok = False
            try:
                compiled = precompiled if precompiled is not None else _compile_with_history(stmt, call_idx)
                compiled_ok = True
                result.dispatched_statements += 1
                if use_ril:
                    result.confirmed_ril_macro_count += _count_flashcua_actions(stmt)
                if call_idx is not None:
                    executed_indices.add(call_idx)
                    executed_stmts_by_idx.setdefault(call_idx, []).append(compiled)
                else:
                    raw_stmts.append(compiled)
                exec_res = executor_fn(compiled)
            except Exception as exc:
                err_name = type(exc).__name__
                err_msg = f"{err_name}: {exc}"
                outputs.append(err_msg)
                if call_idx is not None:
                    executed_indices.add(call_idx)
                    outputs_by_idx.setdefault(call_idx, []).append(err_msg)
                else:
                    raw_outputs.append(err_msg)
                    if not compiled_ok:
                        raw_failed_stmts.append(stmt)
                if on_statement_executed is not None:
                    on_statement_executed(call_idx, compiled, {"ok": False, "error": err_msg, "output": err_msg})
                result.aborted_early = True
                result.abort_reason = err_msg
                return False

            if on_statement_executed is not None:
                on_statement_executed(call_idx, compiled, exec_res)

            ok, out_text, out_pics, err_reason = _extract_exec_outcome(exec_res)
            if out_text:
                outputs.append(out_text)
                if call_idx is not None:
                    outputs_by_idx.setdefault(call_idx, []).append(out_text)
                else:
                    raw_outputs.append(out_text)
            if out_pics:
                result.pictures.extend(out_pics)
            if not ok:
                result.aborted_early = True
                result.abort_reason = err_reason or out_text or "execution error"
                return False
            if call_idx is None and _is_finished_exec_result(exec_res):
                raw_finished = True
            return True

        def _dispatch_raw_flashcua_blocks(blocks: list[str]) -> bool:
            for block in blocks:
                if raw_finished:
                    msg = "Not run: finish was called earlier in this reply."
                    outputs.append(msg)
                    raw_outputs.append(msg)
                    continue
                if not _validate_block_compilation(block):
                    return False
                if perception_fn is not None:
                    ok_imm, op_spec = _extract_immutable_perception_spec(block, {})
                    if ok_imm and op_spec is not None:
                        if not _dispatch_perception(block, None, op_spec):
                            return False
                        continue
                if not _dispatch_statement(block, None):
                    return False
            return True

        def _is_confirmed_non_python(idx_check: int, *, at_eof: bool) -> bool:
            e = tool_calls_by_idx[idx_check]
            fn_name_c = e["function"]["name"]
            if not fn_name_c or fn_name_c == "python":
                return False
            if not "python".startswith(fn_name_c):
                return True
            return any(k > idx_check for k in tool_calls_by_idx) or at_eof

        def _drain_contiguous(*, at_eof: bool = False) -> bool:
            nonlocal next_exec_idx, streaming_halted_at_non_python
            while not streaming_halted_at_non_python:
                if next_exec_idx not in tool_calls_by_idx:
                    if at_eof and any(i > next_exec_idx for i in tool_calls_by_idx):
                        err_msg = f"missing_tool_call_index_{next_exec_idx}"
                        outputs.append(err_msg)
                        result.aborted_early = True
                        result.abort_reason = err_msg
                        streaming_halted_at_non_python = True
                        return False
                    break
                entry = tool_calls_by_idx[next_exec_idx]
                fn_name = entry["function"]["name"]
                if fn_name == "" or (fn_name != "python" and not _is_confirmed_non_python(next_exec_idx, at_eof=at_eof)):
                    break
                if fn_name != "python":
                    streaming_halted_at_non_python = True
                    break

                c_parser = parsers_by_idx.get(next_exec_idx)
                if c_parser is None:
                    if at_eof and not entry["function"]["arguments"]:
                        err_msg = "empty_python_tool_args"
                        outputs.append(err_msg)
                        outputs_by_idx.setdefault(next_exec_idx, []).append(err_msg)
                        result.aborted_early = True
                        result.abort_reason = err_msg
                        streaming_halted_at_non_python = True
                        return False
                    break

                if c_parser.ambiguous_code_args:
                    queued_stmts_by_idx.pop(next_exec_idx, None)
                    deferred_actuation_by_idx.pop(next_exec_idx, None)
                    err_msg = "ambiguous_or_invalid_python_tool_args"
                    outputs.append(err_msg)
                    outputs_by_idx.setdefault(next_exec_idx, []).append(err_msg)
                    result.aborted_early = True
                    result.abort_reason = err_msg
                    streaming_halted_at_non_python = True
                    return False

                ready_to_finalize = c_parser.is_complete
                queued = queued_stmts_by_idx.pop(next_exec_idx, [])
                queued_mid = queued_midblock_by_idx.pop(next_exec_idx, [])
                if not ready_to_finalize:
                    call_lifecycle_by_idx.setdefault(next_exec_idx, "COLLECTING")
                    deferred = deferred_actuation_by_idx.setdefault(next_exec_idx, [])
                    if perception_fn is None or not use_ril:
                        deferred.extend(queued)
                    else:
                        bound_objs = perception_objs_by_idx.setdefault(next_exec_idx, {})
                        for q_idx, q_stmt in enumerate(queued):
                            is_mid = queued_mid[q_idx] if q_idx < len(queued_mid) else False
                            if deferred:
                                deferred.append(q_stmt)
                                continue
                            ok_imm, op_spec = _extract_immutable_perception_spec(q_stmt, bound_objs)
                            if not ok_imm or op_spec is None:
                                deferred.append(q_stmt)
                                continue
                            if not _dispatch_perception(q_stmt, next_exec_idx, op_spec):
                                return False
                else:
                    perception_objs_by_idx.pop(next_exec_idx, None)
                    deferred_all = deferred_actuation_by_idx.pop(next_exec_idx, []) + queued
                    try:
                        parsed_args = _strict_json_loads(entry["function"]["arguments"])
                    except Exception:
                        err_msg = "ambiguous_or_invalid_python_tool_args"
                        outputs.append(err_msg)
                        outputs_by_idx.setdefault(next_exec_idx, []).append(err_msg)
                        result.aborted_early = True
                        result.abort_reason = err_msg
                        streaming_halted_at_non_python = True
                        return False
                    if (
                        not isinstance(parsed_args, dict)
                        or any((not k) or (k in _DISALLOWED_CODE_ALIASES) for k in parsed_args)
                        or ("code" in parsed_args and not isinstance(parsed_args.get("code"), str))
                    ):
                        err_msg = "ambiguous_or_invalid_python_tool_args"
                        outputs.append(err_msg)
                        outputs_by_idx.setdefault(next_exec_idx, []).append(err_msg)
                        result.aborted_early = True
                        result.abort_reason = err_msg
                        streaming_halted_at_non_python = True
                        return False
                    if not isinstance(parsed_args.get("code"), str) or not parsed_args["code"].strip():
                        err_msg = "empty_python_tool_args"
                        outputs.append(err_msg)
                        outputs_by_idx.setdefault(next_exec_idx, []).append(err_msg)
                        result.aborted_early = True
                        result.abort_reason = err_msg
                        streaming_halted_at_non_python = True
                        return False
                    call_lifecycle_by_idx[next_exec_idx] = "VALIDATED"
                    full_code = parsed_args["code"]
                    try:
                        if use_ril and _compile_ril_or_python is not None:
                            compiled_full = _compile_ril_or_python(full_code, dual_arm=self.dual_arm)
                            ast.parse(compiled_full, mode="exec")
                        else:
                            ast.parse(full_code, mode="exec")
                    except Exception as exc:
                        err_msg = f"{type(exc).__name__}: {exc}"
                        outputs.append(err_msg)
                        outputs_by_idx.setdefault(next_exec_idx, []).append(err_msg)
                        result.aborted_early = True
                        result.abort_reason = err_msg
                        streaming_halted_at_non_python = True
                        return False
                    flushed_stmts = c_parser.flush()
                    all_to_run = deferred_all + flushed_stmts
                    if not all_to_run and not executed_stmts_by_idx.get(next_exec_idx):
                        err_msg = "empty_python_tool_args"
                        outputs.append(err_msg)
                        outputs_by_idx.setdefault(next_exec_idx, []).append(err_msg)
                        result.aborted_early = True
                        result.abort_reason = err_msg
                        streaming_halted_at_non_python = True
                        return False
                    for f_stmt in all_to_run:
                        if not _dispatch_statement(f_stmt, next_exec_idx):
                            return False
                    call_lifecycle_by_idx[next_exec_idx] = "EXECUTED"
                    next_exec_idx += 1
                    continue

                if at_eof:
                    queued_stmts_by_idx.pop(next_exec_idx, None)
                    deferred_actuation_by_idx.pop(next_exec_idx, None)
                    result.aborted_early = True
                    result.abort_reason = "truncated_tool_call"
                    return False

                break
            if at_eof and not result.aborted_early and tool_calls_by_idx:
                max_idx = max(tool_calls_by_idx)
                for missing_idx in range(max_idx):
                    if missing_idx not in tool_calls_by_idx:
                        err_msg = f"missing_tool_call_index_{missing_idx}"
                        outputs.append(err_msg)
                        result.aborted_early = True
                        result.abort_reason = err_msg
                        streaming_halted_at_non_python = True
                        return False
            return True

        try:
            for raw_item in stream_iter_obj:
                if deadline is not None and time.monotonic() > deadline:
                    result.aborted_early = True
                    result.abort_reason = "deadline exceeded"
                    _close_stream(stream_iter_obj)
                    _close_stream(stream)
                    break

                try:
                    chunk = _parse_sse_chunk(raw_item)
                except (json.JSONDecodeError, ValueError) as exc:
                    err_msg = f"malformed_sse_json: {exc}"
                    outputs.append(err_msg)
                    result.aborted_early = True
                    result.abort_reason = err_msg
                    _close_stream(stream_iter_obj)
                    _close_stream(stream)
                    break
                if chunk is _SSE_DONE:
                    saw_done_sentinel = True
                    _close_stream(stream_iter_obj)
                    _close_stream(stream)
                    break
                if chunk is None:
                    continue

                if isinstance(chunk, dict) and chunk.get("error") is not None and not chunk.get("choices"):
                    err_val = chunk["error"]
                    _close_stream(stream_iter_obj)
                    _close_stream(stream)
                    if executed_indices or raw_stmts:
                        err_msg = f"sse_error_envelope: {err_val}"
                        outputs.append(err_msg)
                        result.aborted_early = True
                        result.abort_reason = err_msg
                        break
                    raise RuntimeError(f"SSE error envelope: {err_val}")

                if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                    result.usage = dict(chunk["usage"])

                choices = chunk.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                fr = choices[0].get("finish_reason")
                if isinstance(fr, str) and fr:
                    last_finish_reason = fr
                delta = choices[0].get("delta") or {}

                r_delta = delta.get("reasoning_content")
                if not isinstance(r_delta, str) or not r_delta:
                    r_delta = delta.get("reasoning")
                has_reasoning_delta = isinstance(r_delta, str) and bool(r_delta)
                if has_reasoning_delta:
                    reasoning_parts.append(r_delta)

                content_delta = delta.get("content")
                has_content_delta = isinstance(content_delta, str) and bool(content_delta)
                if has_content_delta:
                    text_parts.append(content_delta)

                tc_deltas = delta.get("tool_calls")
                has_tc_token_delta = False
                if isinstance(tc_deltas, list):
                    for tc in tc_deltas:
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function") or {}
                        if fn.get("name") or (isinstance(fn.get("arguments"), str) and fn.get("arguments")):
                            has_tc_token_delta = True
                            break

                if not ttft_recorded and (has_reasoning_delta or has_content_delta or has_tc_token_delta):
                    result.ttft_s = max(0.0, time.monotonic() - t0)
                    ttft_recorded = True

                if isinstance(tc_deltas, list) and tc_deltas:
                    if raw_stmts or raw_failed_stmts:
                        err_msg = "conflicting_raw_and_tool_calls"
                        outputs.append(err_msg)
                        result.aborted_early = True
                        result.abort_reason = err_msg
                        _close_stream(stream_iter_obj)
                        _close_stream(stream)
                        break

                    for tc in tc_deltas:
                        if not isinstance(tc, dict):
                            continue
                        raw_idx = 0 if "index" not in tc else tc["index"]
                        if (
                            isinstance(raw_idx, bool)
                            or not isinstance(raw_idx, int)
                            or raw_idx < 0
                            or raw_idx > 1024
                        ):
                            err_msg = f"invalid_tool_call_index: {raw_idx!r}"
                            outputs.append(err_msg)
                            result.aborted_early = True
                            result.abort_reason = err_msg
                            _close_stream(stream_iter_obj)
                            _close_stream(stream)
                            break
                        idx = raw_idx
                        has_id_key = "id" in tc
                        raw_cid = tc.get("id")
                        if isinstance(raw_cid, str) and raw_cid:
                            prev_owner = seen_call_ids.get(raw_cid)
                            prev_explicit = explicit_id_by_idx.get(idx)
                            synthetic_conflict = (
                                raw_cid.startswith("call_")
                                and raw_cid[5:].isdigit()
                                and int(raw_cid[5:]) != idx
                                and int(raw_cid[5:]) in tool_calls_by_idx
                            )
                            if (
                                (prev_owner is not None and prev_owner != idx)
                                or (prev_explicit is not None and prev_explicit != raw_cid)
                                or synthetic_conflict
                            ):
                                err_msg = "duplicate_tool_call_id"
                                outputs.append(err_msg)
                                outputs_by_idx.setdefault(idx, []).append(err_msg)
                                result.aborted_early = True
                                result.abort_reason = err_msg
                                streaming_halted_at_non_python = True
                                _close_stream(stream_iter_obj)
                                _close_stream(stream)
                                break
                            seen_call_ids[raw_cid] = idx
                            explicit_id_by_idx[idx] = raw_cid
                        elif has_id_key:
                            explicit_empty_id_idxs.add(idx)

                        default_cid = f"call_{idx}"
                        entry = tool_calls_by_idx.setdefault(
                            idx,
                            {
                                "id": default_cid,
                                "type": tc.get("type") or "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        fn = tc.get("function") or {}
                        fn_delta = fn.get("name")
                        arg_delta = fn.get("arguments")
                        if call_lifecycle_by_idx.get(idx) == "EXECUTED" and (
                            (isinstance(arg_delta, str) and arg_delta.strip())
                            or (isinstance(fn_delta, str) and fn_delta)
                        ):
                            err_msg = "late_fragment_after_execution"
                            outputs.append(err_msg)
                            outputs_by_idx.setdefault(idx, []).append(err_msg)
                            result.aborted_early = True
                            result.abort_reason = err_msg
                            streaming_halted_at_non_python = True
                            _close_stream(stream_iter_obj)
                            _close_stream(stream)
                            break
                        if isinstance(raw_cid, str) and raw_cid:
                            entry["id"] = raw_cid
                        if fn_delta:
                            entry["function"]["name"] += fn_delta
                        if isinstance(arg_delta, str) and arg_delta:
                            entry["function"]["arguments"] += arg_delta

                        fn_name = entry["function"]["name"]
                        if fn_name == "":
                            if isinstance(arg_delta, str) and arg_delta:
                                pending_args_by_idx.setdefault(idx, []).append(arg_delta)
                            continue
                        if fn_name != "python":
                            if "python".startswith(fn_name):
                                if isinstance(arg_delta, str) and arg_delta:
                                    pending_args_by_idx.setdefault(idx, []).append(arg_delta)
                                continue
                            pending_args_by_idx.pop(idx, None)
                            if not _drain_contiguous(at_eof=False):
                                _close_stream(stream_iter_obj)
                                _close_stream(stream)
                                break
                            continue

                        parser = parsers_by_idx.setdefault(
                            idx,
                            IncrementalToolArgsParser(
                                raw_text=False,
                                enable_ril_dsl=use_ril,
                                split_midblock_perception=split_midblock,
                            ),
                        )
                        chunks_to_feed: list[str] = []
                        if idx in pending_args_by_idx:
                            chunks_to_feed.extend(pending_args_by_idx.pop(idx))
                        if isinstance(arg_delta, str) and arg_delta:
                            chunks_to_feed.append(arg_delta)

                        new_stmts: list[str] = []
                        for piece in chunks_to_feed:
                            new_stmts.extend(parser.feed(piece))
                        new_mid = parser.pop_midblock_flags(len(new_stmts))
                        if parser.ambiguous_code_args:
                            queued_stmts_by_idx.pop(idx, None)
                            queued_midblock_by_idx.pop(idx, None)
                        elif new_stmts:
                            queued_stmts_by_idx.setdefault(idx, []).extend(new_stmts)
                            queued_midblock_by_idx.setdefault(idx, []).extend(new_mid)

                        if not _drain_contiguous(at_eof=False):
                            _close_stream(stream_iter_obj)
                            _close_stream(stream)
                            break

                elif has_content_delta and use_ril and not tool_calls_by_idx:
                    blocks_ready = raw_text_parser.feed(content_delta)
                    if raw_text_parser.raw_abort_reason:
                        err_msg = raw_text_parser.raw_abort_reason
                        outputs.append(err_msg)
                        raw_outputs.append(err_msg)
                        result.aborted_early = True
                        result.abort_reason = err_msg
                        _close_stream(stream_iter_obj)
                        _close_stream(stream)
                        break
                    if blocks_ready and not _dispatch_raw_flashcua_blocks(blocks_ready):
                        _close_stream(stream_iter_obj)
                        _close_stream(stream)
                        break

                if last_finish_reason == "length":
                    # Flush raw parser first so truncated_flashcua_block takes precedence if unclosed «.
                    if not tool_calls_by_idx and use_ril:
                        raw_text_parser.flush()
                    err_msg = (
                        raw_text_parser.raw_abort_reason
                        if raw_text_parser.raw_abort_reason
                        else "finish_reason_length"
                    )
                    outputs.append(err_msg)
                    if not tool_calls_by_idx:
                        raw_outputs.append(err_msg)
                    result.aborted_early = True
                    result.abort_reason = err_msg
                    _close_stream(stream_iter_obj)
                    _close_stream(stream)
                    break

                if result.aborted_early:
                    break

            if not result.aborted_early:
                has_explicit_completion = saw_done_sentinel or (
                    isinstance(last_finish_reason, str)
                    and last_finish_reason in _ACCEPTED_TERMINAL_FINISH_REASONS
                )
                if tool_calls_by_idx:
                    _drain_contiguous(at_eof=True)
                    if not result.aborted_early and not has_explicit_completion:
                        if isinstance(last_finish_reason, str) and last_finish_reason:
                            err_msg = f"abnormal_finish_reason:{last_finish_reason}"
                        else:
                            err_msg = "incomplete_stream_without_finish"
                        outputs.append(err_msg)
                        result.aborted_early = True
                        result.abort_reason = err_msg
                elif use_ril:
                    trailing_blocks = raw_text_parser.flush()
                    if raw_text_parser.raw_abort_reason:
                        err_msg = raw_text_parser.raw_abort_reason
                        outputs.append(err_msg)
                        raw_outputs.append(err_msg)
                        result.aborted_early = True
                        result.abort_reason = err_msg
                    elif trailing_blocks:
                        _dispatch_raw_flashcua_blocks(trailing_blocks)
                    if (
                        not result.aborted_early
                        and (raw_stmts or raw_failed_stmts)
                        and not has_explicit_completion
                    ):
                        if isinstance(last_finish_reason, str) and last_finish_reason:
                            err_msg = f"abnormal_finish_reason:{last_finish_reason}"
                        else:
                            err_msg = "incomplete_stream_without_finish"
                        outputs.append(err_msg)
                        raw_outputs.append(err_msg)
                        result.aborted_early = True
                        result.abort_reason = err_msg
        except Exception as exc:
            if executed_indices or raw_stmts:
                err_msg = f"stream_transport_error: {type(exc).__name__}: {exc}"
                outputs.append(err_msg)
                result.aborted_early = True
                result.abort_reason = err_msg
            else:
                raise
        finally:
            if stream_cm is not None:
                try:
                    stream_cm.__exit__(None, None, None)
                except Exception:
                    pass
            else:
                _close_stream(stream)

        reconciled_ids: set[str] = set()
        call_outputs_by_id: dict[str, str] = {}
        for idx in sorted(executed_indices):
            final_cid = str(tool_calls_by_idx[idx].get("id") or "")
            if (idx in explicit_empty_id_idxs) or (not final_cid) or (final_cid in reconciled_ids):
                err_msg = "duplicate_tool_call_id"
                if not result.aborted_early:
                    outputs.append(err_msg)
                    result.aborted_early = True
                    result.abort_reason = err_msg
                fallback_key = f"__invalid_id_idx_{idx}__"
                call_outputs_by_id[fallback_key] = "\n".join(outputs_by_idx.get(idx, []))
                call_lifecycle_by_idx[idx] = "EXECUTED"
                continue
            reconciled_ids.add(final_cid)
            call_outputs_by_id[final_cid] = "\n".join(outputs_by_idx.get(idx, []))
            if on_call_reconcile is not None:
                on_call_reconcile(idx, final_cid)
            call_lifecycle_by_idx[idx] = "FINALIZED" if not result.aborted_early else "RECONCILED"

        raw_code_stmts = raw_stmts + raw_failed_stmts
        if raw_code_stmts and not tool_calls_by_idx:
            raw_cid = "raw_flashcua_1"
            reconciled_ids.add(raw_cid)
            call_outputs_by_id[raw_cid] = "\n".join(raw_outputs)

        result.assistant_text = "".join(text_parts)
        result.assistant_reasoning = "".join(reasoning_parts) if reasoning_parts else None
        if tool_calls_by_idx:
            result.tool_calls = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
        else:
            result.tool_calls = []
        result.consumed_call_ids = reconciled_ids
        result.executed_calls = {idx: list(stmts) for idx, stmts in sorted(executed_stmts_by_idx.items())}
        result.call_outputs_by_id = call_outputs_by_id
        result.call_lifecycles = dict(call_lifecycle_by_idx)
        result.tool_output = "\n".join(outputs)
        result.total_s = max(0.0, time.monotonic() - t0)

        if on_preencode_hook is not None and not result.aborted_early:
            on_preencode_hook(result)

        return result
