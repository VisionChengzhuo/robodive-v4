"""Black-box behavioral tests for IncrementalToolArgsParser and StreamPipeline."""

from __future__ import annotations

import json
from typing import Any, Iterator

import pytest

from flashcua_rua.stream_pipeline import IncrementalToolArgsParser, StreamPipeline


class _ClosableSSEStream:
    """Mock SSE stream tracking close() calls and stopping yield after close()."""

    def __init__(self, chunks: list[Any]) -> None:
        self._chunks = list(chunks)
        self.closed = False
        self.yielded_count = 0

    def __iter__(self) -> Iterator[Any]:
        for ch in self._chunks:
            if self.closed:
                break
            self.yielded_count += 1
            yield ch

    def close(self) -> None:
        self.closed = True


def _tool_delta_chunk(
    arg_delta: str,
    *,
    call_id: str | None = None,
    name: str | None = None,
    index: int = 0,
) -> str:
    fn: dict[str, Any] = {"arguments": arg_delta}
    if name is not None:
        fn["name"] = name
    tc: dict[str, Any] = {"index": index, "type": "function", "function": fn}
    if call_id is not None:
        tc["id"] = call_id
    payload = {"choices": [{"delta": {"tool_calls": [tc]}}]}
    return f"data: {json.dumps(payload)}\n"


# ---------------------------------------------------------------------------
# IncrementalToolArgsParser tests
# ---------------------------------------------------------------------------


def test_incremental_json_unescaping_split_escapes_and_surrogates() -> None:
    parser = IncrementalToolArgsParser(raw_text=False)
    # Feed JSON string with split escapes (\n, \", \\, \t, \u0041, UTF-16 surrogate \uD83D\uDE00)
    # and an ignored leading metadata key.
    raw_json = (
        '{"meta": {"note": "skip\\nme"}, "code": '
        '"x = \\"hi\\\\t\\tA=\\u0041 \\uD83D\\uDE00\\"\\n'
        'y = 2\\n"'
        "}"
    )
    # Split awkwardly at 3-char boundaries so escapes & surrogates cross chunks.
    stmts: list[str] = []
    for i in range(0, len(raw_json), 3):
        stmts.extend(parser.feed(raw_json[i : i + 3]))
    stmts.extend(parser.flush())

    assert len(stmts) == 2
    assert stmts[0] == 'x = "hi\\t\tA=A 😀"'
    assert stmts[1] == "y = 2"


def test_incremental_ast_statement_boundaries_never_split_compound_blocks() -> None:
    parser = IncrementalToolArgsParser(raw_text=False)
    code_lines = [
        "a = 1\n",
        "if a > 0:\n",
        "    b = a + 1\n",
        "else:\n",
        "    b = 0\n",
        "for i in range(2):\n",
        "    a += i\n",
        "try:\n",
        "    risky()\n",
        "except RuntimeError:\n",
        "    recover()\n",
        "with ctx() as c:\n",
        "    c.step()\n",
        "def helper(z):\n",
        "    return z * 2\n",
        "class Box:\n",
        "    val = 1\n",
        "done = helper(b)\n",
    ]

    # Prefix JSON header.
    assert parser.feed('{"code": "') == []

    emitted_at_step: list[tuple[int, list[str]]] = []
    for idx, line in enumerate(code_lines):
        escaped = json.dumps(line)[1:-1]
        out = parser.feed(escaped)
        if out:
            emitted_at_step.append((idx, out))

    tail = parser.feed('"}') + parser.flush()
    all_stmts = [s for _, batch in emitted_at_step for s in batch] + tail

    # Simple statement `a = 1` should have streamed immediately at line 0.
    assert emitted_at_step[0] == (0, ["a = 1"])

    # Compound blocks must never be split mid-block.
    assert all_stmts == [
        "a = 1",
        "if a > 0:\n    b = a + 1\nelse:\n    b = 0",
        "for i in range(2):\n    a += i",
        "try:\n    risky()\nexcept RuntimeError:\n    recover()",
        "with ctx() as c:\n    c.step()",
        "def helper(z):\n    return z * 2",
        "class Box:\n    val = 1",
        "done = helper(b)",
    ]


def test_incremental_ril_macro_statements_stream_immediately() -> None:
    parser = IncrementalToolArgsParser(raw_text=False)
    assert parser.feed('{"code": "') == []
    out1 = parser.feed('«find!\\"agentview\\",\\"red mug\\"»\\n')
    assert out1 == ['«find!"agentview","red mug"»']
    out2 = parser.feed("«goto!0.1,0.2,0.3»\\n")
    assert out2 == ["«goto!0.1,0.2,0.3»"]
    assert parser.feed('"}') + parser.flush() == []


def test_raw_text_tool_call_and_ril_fallback() -> None:
    parser = IncrementalToolArgsParser(raw_text=True)
    chunks = [
        "<think>thinking about «goto!9,9,9» and mug</think>\n",
        'Prose ignored «find!"agentview","mug «1» »"» trailing text\n',
        '<tool_call>{"name": "python", "arguments": {"code": "ignored()"}}</tool_call>\n',
        "«goto!0.1,0.2,0.3»",
    ]
    emitted: list[str] = []
    for ch in chunks:
        emitted.extend(parser.feed(ch))
    emitted.extend(parser.flush())

    assert emitted == [
        '«find!"agentview","mug «1» »"»',
        "«goto!0.1,0.2,0.3»",
    ]
    assert parser.raw_abort_reason is None

    # Verify abort states on invalid/incomplete raw «...» blocks.
    p_trunc = IncrementalToolArgsParser(raw_text=True)
    assert p_trunc.feed("«goto!0.1,0.2") == []
    assert p_trunc.flush() == []
    assert p_trunc.raw_abort_reason == "truncated_flashcua_block"

    p_mal = IncrementalToolArgsParser(raw_text=True)
    assert p_mal.feed("«goto!0.1,«0.2»") == []
    assert p_mal.raw_abort_reason == "malformed_flashcua_block"

    p_empty = IncrementalToolArgsParser(raw_text=True)
    assert p_empty.feed("«   »") == []
    assert p_empty.raw_abort_reason == "empty_flashcua_block"


# ---------------------------------------------------------------------------
# StreamPipeline single-execution & fail-fast abort tests
# ---------------------------------------------------------------------------


def test_stream_pipeline_executes_sequentially_while_streaming() -> None:
    import types

    pipeline = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    events: list[str] = []

    def sse_gen() -> Iterator[str]:
        events.append("yield_1")
        yield _tool_delta_chunk('{"code": "«find!\\"agentview\\",\\"cup\\"»\\n', call_id="call_1", name="python")
        events.append("yield_2")
        yield _tool_delta_chunk('«goto!0.1,0.2,0.3»\\n"}')
        yield 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":100,"completion_tokens":20}}\n'
        yield "data: [DONE]\n"

    executed: list[str] = []

    def perception_fn(op: str, args: tuple[Any, ...], kwargs: dict[str, Any], target_var: str | None = None) -> dict[str, Any]:
        events.append(f"exec:{len(executed)}")
        stmt = f"{target_var} = robot.{op}{args!r}" if target_var else f"robot.{op}{args!r}"
        executed.append(stmt)
        return {"ok": True, "output": f"ok_{len(executed)}", "value": types.SimpleNamespace(xyz=[0.1, 0.2, 0.3], ok=True)}

    def executor_fn(stmt: str) -> dict[str, Any]:
        events.append(f"exec:{len(executed)}")
        executed.append(stmt)
        return {"ok": True, "output": f"ok_{len(executed)}", "pictures": []}

    res = pipeline.run_streaming_turn(lambda m, t: sse_gen(), [], [], executor_fn, perception_fn=perception_fn)

    assert not res.aborted_early
    assert res.dispatched_statements == 2
    assert res.consumed_call_ids == {"call_1"}
    assert "robot.find('agentview', 'cup')" in executed[0]
    assert "robot.goto((0.1, 0.2, 0.3))" in executed[1]
    assert res.usage == {"prompt_tokens": 100, "completion_tokens": 20}
    # Statement 1 must execute before chunk 2 is even yielded (true overlap).
    assert events.index("exec:0") < events.index("yield_2")


@pytest.mark.parametrize(
    ("error_kind", "exec_return"),
    [
        ("NotExecuted", {"ok": False, "halt": "NotExecuted", "output": "NotExecuted: unreachable"}),
        ("Blocked", {"ok": False, "halt": "Blocked", "output": "Blocked: collision"}),
        ("Dropped", {"ok": False, "halt": "Dropped", "output": "Dropped: object slipped"}),
        ("PythonException", RuntimeError("boom in sandbox")),
    ],
)
def test_stream_pipeline_fail_fast_aborts_and_closes_stream(
    error_kind: str, exec_return: Any
) -> None:
    pipeline = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    chunks = [
        _tool_delta_chunk('{"code": "«find!\\"agentview\\",\\"a\\"»\\n', call_id="call_abort", name="python"),
        _tool_delta_chunk('«find!\\"agentview\\",\\"b_fails\\"»\\n'),
        _tool_delta_chunk('«find!\\"agentview\\",\\"c_skip\\"»\\n'),
        _tool_delta_chunk('«find!\\"agentview\\",\\"d_skip\\"»\\n"}'),
    ]
    stream = _ClosableSSEStream(chunks)
    executed: list[str] = []

    def perception_fn(op: str, args: tuple[Any, ...], kwargs: dict[str, Any], target_var: str | None = None) -> Any:
        stmt = f"robot.{op}({', '.join(repr(a) for a in args)})"
        executed.append(stmt)
        if "b_fails" in stmt:
            if isinstance(exec_return, Exception):
                raise exec_return
            return exec_return
        return {"ok": True, "output": "step1_ok"}

    hook_called = False

    def on_hook(_res: Any) -> None:
        nonlocal hook_called
        hook_called = True

    res = pipeline.run_streaming_turn(
        lambda m, t: stream,
        [],
        [],
        lambda s: {"ok": True},
        perception_fn=perception_fn,
        on_preencode_hook=on_hook,
    )

    assert res.aborted_early is True
    assert stream.closed is True
    assert stream.yielded_count == 2  # trailing chunks 3 & 4 never consumed
    assert executed == ["robot.find('agentview', 'a')", "robot.find('agentview', 'b_fails')"]
    assert res.dispatched_statements == 2
    assert res.consumed_call_ids == {"call_abort"}
    assert res.abort_reason is not None
    assert hook_called is False
    if error_kind == "PythonException":
        assert "RuntimeError: boom in sandbox" in res.tool_output
    else:
        assert error_kind in res.tool_output


def test_raw_text_ignores_tool_call_inside_think_block_even_across_chunks() -> None:
    parser = IncrementalToolArgsParser(raw_text=True)
    chunks = [
        "<think>For example: <tool_call>",
        '{"name":"python","arguments":{"code":"example()"}}',
        "</tool_call>\n«goto!0,0,0»</think>\n",
        '«find!"agentview","cube"»\n',
    ]
    emitted: list[str] = []
    for ch in chunks:
        emitted.extend(parser.feed(ch))
    emitted.extend(parser.flush())
    assert emitted == ['«find!"agentview","cube"»']

    # Also verify full StreamPipeline does NOT execute blocks inside <think> and executes post-</think> «...» once.
    pipeline = StreamPipeline(enable_ril_dsl=True)
    executed: list[str] = []

    def sse() -> Iterator[dict[str, Any]]:
        yield {"choices": [{"delta": {"content": "<think>«goto!0,0,0»<tool_call>"}}]}
        yield {"choices": [{"delta": {"content": '{"name":"python","arguments":{"code":"example()"}}'}}]}
        yield {"choices": [{"delta": {"content": "</tool_call></think>\n"}}]}
        yield {"choices": [{"delta": {"content": "«goto!0.1,0.2,0.3»"}}]}
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

    res = pipeline.run_streaming_turn(lambda m, t: sse(), [], [], lambda s: executed.append(s) or {"ok": True})
    assert not any("example" in stmt or "0, 0, 0" in stmt for stmt in executed)
    assert len(executed) == 1
    assert executed[0].endswith("robot.goto((0.1, 0.2, 0.3))")
    assert res.dispatched_statements == 1
    assert res.tool_calls == []
    assert res.consumed_call_ids == {"raw_flashcua_1"}
    assert res.confirmed_ril_macro_count == 1


def test_stream_pipeline_executes_two_python_calls_strictly_in_order() -> None:
    pipeline = StreamPipeline(enable_ril_dsl=False)
    # Call 0 (`first()`, no trailing newline) completes only on flush/close; Call 1 (`second()\n`)
    # arrives while Call 0 is still open -> must execute strictly `first()` then `second()`.
    chunks = [
        _tool_delta_chunk('{"code": "first()', call_id="call_0", name="python", index=0),
        _tool_delta_chunk('"}', index=0),
        _tool_delta_chunk('{"code": "second()\\n"}', call_id="call_1", name="python", index=1),
    ]
    executed: list[str] = []
    res = pipeline.run_streaming_turn(
        lambda m, t: iter(chunks),
        [],
        [],
        lambda s: executed.append(s) or {"ok": True},
    )
    assert executed == ["first()", "second()"]
    assert res.consumed_call_ids == {"call_0", "call_1"}


def test_stream_pipeline_skips_non_python_tool_call_with_code_arg() -> None:
    pipeline = StreamPipeline(enable_ril_dsl=False)
    # 1. Non-python call (`finish`) at index 0 defers python at index 1 to preserve call ordering.
    chunks_finish_first = [
        _tool_delta_chunk('{"code": "should_not_exec()\\n", "success": true}', call_id="call_finish", name="finish", index=0),
        _tool_delta_chunk('{"code": "deferred_python()\\n"}', call_id="call_py", name="python", index=1),
    ]
    executed_1: list[str] = []
    res_1 = pipeline.run_streaming_turn(
        lambda m, t: iter(chunks_finish_first),
        [],
        [],
        lambda s: executed_1.append(s) or {"ok": True},
    )
    assert executed_1 == []
    assert res_1.consumed_call_ids == set()
    assert [tc["id"] for tc in res_1.tool_calls] == ["call_finish", "call_py"]

    # 2. Python at index 0 executes cleanly while trailing `finish` at index 1 is deferred to _answer().
    chunks_py_first = [
        _tool_delta_chunk('{"code": "real_python()\\n"}', call_id="call_py", name="python", index=0),
        _tool_delta_chunk('{"code": "should_not_exec()\\n", "success": true}', call_id="call_finish", name="finish", index=1),
    ]
    executed_2: list[str] = []
    res_2 = pipeline.run_streaming_turn(
        lambda m, t: iter(chunks_py_first),
        [],
        [],
        lambda s: executed_2.append(s) or {"ok": True},
    )
    assert executed_2 == ["real_python()"]
    assert res_2.consumed_call_ids == {"call_py"}
    assert "call_finish" not in res_2.consumed_call_ids
    assert [tc["id"] for tc in res_2.tool_calls] == ["call_py", "call_finish"]


def test_stream_pipeline_late_call_id_reconciliation() -> None:
    pipeline = StreamPipeline(enable_ril_dsl=False)
    chunks = [
        _tool_delta_chunk('{"code": "step1()\\n', call_id=None, name="python", index=0),
        _tool_delta_chunk('step2()\\n"}', call_id="late_real_id_99", index=0),
    ]
    executed: list[str] = []
    reconciled: list[tuple[int, str]] = []
    res = pipeline.run_streaming_turn(
        lambda m, t: iter(chunks),
        [],
        [],
        lambda s: executed.append(s) or {"ok": True},
        on_call_reconcile=lambda idx, cid: reconciled.append((idx, cid)),
    )
    assert executed == ["step1()", "step2()"]
    assert res.consumed_call_ids == {"late_real_id_99"}
    assert reconciled == [(0, "late_real_id_99")]


def test_stream_pipeline_out_of_order_index_waits_for_idx_zero() -> None:
    pipeline = StreamPipeline(enable_ril_dsl=False)
    chunks = [
        _tool_delta_chunk('{"code": "second_call()\\n"}', call_id="c1", name="python", index=1),
        _tool_delta_chunk('{"code": "first_call()\\n"}', call_id="c0", name="python", index=0),
    ]
    executed: list[str] = []
    res = pipeline.run_streaming_turn(
        lambda m, t: iter(chunks),
        [],
        [],
        lambda s: executed.append(s) or {"ok": True},
    )
    assert executed == ["first_call()", "second_call()"]
    assert res.consumed_call_ids == {"c0", "c1"}


def test_stream_pipeline_truncated_eof_records_completed_stmt_without_reexec_and_aborts() -> None:
    pipeline = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    # Complete FlashCUA perception block followed by truncated unclosed `if guard` at EOF.
    chunks = [
        _tool_delta_chunk('{"code": "«find!\\"agentview\\",\\"cup\\"»\\nif guard', call_id="c_trunc", name="python", index=0),
    ]
    executed: list[str] = []
    res = pipeline.run_streaming_turn(
        lambda m, t: iter(chunks),
        [],
        [],
        lambda s: executed.append(s) or {"ok": True},
        perception_fn=lambda op, args, kw, target_var=None: executed.append(f"robot.{op}({', '.join(repr(a) for a in args)})") or {"ok": True},
    )
    assert executed == ["robot.find('agentview', 'cup')"]
    assert res.executed_calls == {0: ['_fc_tmp_0 = robot.find("agentview", "cup")']}
    assert res.consumed_call_ids == {"c_trunc"}
    assert res.aborted_early is True
    assert res.abort_reason == "truncated_tool_call"


def test_stream_pipeline_enable_ril_dsl_false_suppresses_raw_macro() -> None:
    pipeline = StreamPipeline(enable_ril_dsl=False)
    chunks = [
        {"choices": [{"delta": {"content": "«goto!0.1,0.2,0.3»\n"}}]},
    ]
    executed: list[str] = []
    res = pipeline.run_streaming_turn(
        lambda m, t: iter(chunks),
        [],
        [],
        lambda s: executed.append(s) or {"ok": True},
    )
    assert executed == []
    assert res.dispatched_statements == 0
    assert res.consumed_call_ids == set()


def test_raw_text_split_triple_quoted_string_does_not_dispatch_ril() -> None:
    pipeline = StreamPipeline(enable_ril_dsl=True)
    executed: list[str] = []
    # Prose and legacy @macro / <tool_call> outside «...» never execute; only real «...» blocks dispatch.
    chunks = [
        {"choices": [{"delta": {"content": "I can check @g([0.1, 0.2, 0.3]) and "}}]},
        {"choices": [{"delta": {"content": '<tool_call>{"name":"python","arguments":{"code":"ignored()"}}</tool_call>\n'}}]},
        {"choices": [{"delta": {"content": '«find!"agentview","mug «red»"»\n'}}]},
        {"choices": [{"delta": {"content": "«goto!0.4,0.5,0.6»"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    res = pipeline.run_streaming_turn(
        lambda m, t: iter(chunks),
        [],
        [],
        lambda s: executed.append(s) or {"ok": True},
    )
    assert len(executed) == 2
    assert 'robot.find("agentview", "mug «red»")' in executed[0]
    assert "robot.goto((0.4, 0.5, 0.6))" in executed[1]
    assert res.dispatched_statements == 2
    assert res.tool_calls == []
    assert res.consumed_call_ids == {"raw_flashcua_1"}
    assert res.confirmed_ril_macro_count == 2


def test_stream_pipeline_malformed_ril_aborts_cleanly_preserving_prior_stmt() -> None:
    pipeline = StreamPipeline(enable_ril_dsl=True, dual_arm=True)
    executed: list[str] = []
    # First statement is safe FlashCUA perception (runs mid-stream via perception_fn), second is malformed dual-arm «goto!» missing arm/coords.
    chunks = [
        _tool_delta_chunk('{"code": "«find!\\"agentview\\",\\"cube\\"»\\n', call_id="c_ril_err", name="python", index=0),
        _tool_delta_chunk('«goto!»\\n"}', index=0),
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    stream = _ClosableSSEStream(chunks)
    res = pipeline.run_streaming_turn(
        lambda m, t: stream,
        [],
        [],
        lambda s: executed.append(s) or {"ok": True},
        perception_fn=lambda op, args, kw, target_var=None: executed.append(f"robot.{op}({', '.join(repr(a) for a in args)})") or {"ok": True},
    )
    assert executed == ["robot.find('agentview', 'cube')"]
    assert res.aborted_early is True
    assert stream.closed is True
    assert res.consumed_call_ids == {"c_ril_err"}
    assert "ValueError" in (res.abort_reason or "")
    assert "ValueError" in res.tool_output


def test_stream_pipeline_mixed_raw_and_structured_runs_structured_once() -> None:
    pipeline = StreamPipeline(enable_ril_dsl=True)
    executed: list[str] = []
    # Raw «...» dispatch followed by structured delta.tool_calls aborts with conflicting_raw_and_tool_calls.
    chunks = [
        {"choices": [{"delta": {"content": "«goto!0.1,0.2,0.3»"}}]},
        _tool_delta_chunk('{"code": "«goto!0.1,0.2,0.3»\\n"}', call_id="c_struct", name="python", index=0),
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    res = pipeline.run_streaming_turn(
        lambda m, t: iter(chunks),
        [],
        [],
        lambda s: executed.append(s) or {"ok": True},
    )
    assert len(executed) == 1
    assert res.aborted_early is True
    assert res.abort_reason == "conflicting_raw_and_tool_calls"


def test_stream_pipeline_transport_error_after_exec_reconciles_call() -> None:
    pipeline = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    executed: list[str] = []

    def failing_stream() -> Iterator[str]:
        yield _tool_delta_chunk('{"code": "«find!\\"agentview\\",\\"cup\\"»\\n', call_id="c_err", name="python", index=0)
        raise ConnectionResetError("socket dropped")

    res = pipeline.run_streaming_turn(
        lambda m, t: failing_stream(),
        [],
        [],
        lambda s: executed.append(s) or {"ok": True},
        perception_fn=lambda op, args, kw, target_var=None: executed.append(f"robot.{op}({', '.join(repr(a) for a in args)})") or {"ok": True},
    )
    assert executed == ["robot.find('agentview', 'cup')"]
    assert res.executed_calls == {0: ['_fc_tmp_0 = robot.find("agentview", "cup")']}
    assert res.consumed_call_ids == {"c_err"}
    assert res.aborted_early is True
    assert "ConnectionResetError" in (res.abort_reason or "")


def test_raw_text_preserves_assert_and_assignment_preconditions_in_order() -> None:
    pipeline = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    events: list[str] = []
    stream_items = [
        {"choices": [{"delta": {"content": '«find!"wrist","book"»'}}]},
        {"choices": [{"delta": {"content": " «measure!»"}}]},
        {"choices": [{"delta": {"content": " «goto!0.42,-0.11,0.18 > grip!0»"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]

    def sse_iter() -> Iterator[dict[str, Any]]:
        for idx, item in enumerate(stream_items):
            events.append(f"yield_{idx}")
            yield item

    executed: list[str] = []

    def p_fn(op: str, args: tuple[Any, ...], kw: dict[str, Any], target_var: str | None = None) -> dict[str, Any]:
        events.append(f"p:{op}")
        executed.append(f"p:{op}")
        return {"ok": True, "output": f"{op}_ok"}

    def e_fn(stmt: str) -> dict[str, Any]:
        events.append("e:exec")
        executed.append(stmt)
        return {"ok": True, "output": "exec_ok"}

    res = pipeline.run_streaming_turn(lambda m, t: sse_iter(), [], [], e_fn, perception_fn=p_fn)
    assert not res.aborted_early
    assert len(executed) == 3
    assert executed[0] == "p:find"
    assert "robot.measure" in executed[1] and "_fc_tmp_0" in executed[1]
    assert "robot.goto((0.42, -0.11, 0.18))" in executed[2]
    assert "robot.gripper(0)" in executed[2]
    assert res.tool_calls == []
    assert res.consumed_call_ids == {"raw_flashcua_1"}
    assert res.confirmed_ril_macro_count == 4
    # Blocks executed immediately upon `»` before later chunks yielded (no EOF re-execution).
    assert events.index("p:find") < events.index("yield_1")
    assert events.index("e:exec") < events.index("yield_2")


def test_raw_text_dedup_semicolon_retains_later_deps_and_fails_closed_on_intervening_prose() -> None:
    # Raw `«...»` stream enforces cross-block holding guard (`«grip!0»` -> `«goto!...»`)
    # and fail-fast aborts closing the SSE stream on error without running trailing blocks.
    class _GripRes:
        ok = True
        holding = False

    class _SpyRobot:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def gripper(self, *args: Any, **kwargs: Any) -> _GripRes:
            self.calls.append("gripper")
            return _GripRes()

        def goto(self, *args: Any, **kwargs: Any) -> None:
            self.calls.append("goto")

    robot = _SpyRobot()
    ns: dict[str, Any] = {"robot": robot}
    pipeline = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    stream = _ClosableSSEStream(
        [
            {"choices": [{"delta": {"content": "«grip!0»"}}]},
            {"choices": [{"delta": {"content": "«goto!0.1,0.2,0.3»"}}]},
            {"choices": [{"delta": {"content": "«goto!0.4,0.5,0.6»"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]
    )
    res = pipeline.run_streaming_turn(
        lambda m, t: stream,
        [],
        [],
        lambda s: exec(s, ns) or {"ok": True},
    )
    assert res.aborted_early is True
    assert stream.closed is True
    assert stream.yielded_count == 2
    assert robot.calls == ["gripper"]
    assert "not holding" in (res.abort_reason or "")
    assert res.tool_calls == []
    assert res.consumed_call_ids == {"raw_flashcua_1"}


def test_raw_text_preserves_rebound_assignment_source_order() -> None:
    # Unquoted nested « -> malformed_flashcua_block; empty «» -> empty_flashcua_block; unclosed « -> truncated_flashcua_block.
    for raw_txt, exp_reason in (
        ("«goto!0.1,«0.2»", "malformed_flashcua_block"),
        ("«»", "empty_flashcua_block"),
        ("«   »", "empty_flashcua_block"),
        ("«goto!0.1,0.2", "truncated_flashcua_block"),
    ):
        pipe = StreamPipeline(enable_ril_dsl=True)
        ex: list[str] = []
        res = pipe.run_streaming_turn(
            lambda m, t, rt=raw_txt: iter([{"choices": [{"delta": {"content": rt}}]}, {"choices": [{"delta": {}, "finish_reason": "stop"}]}]),
            [],
            [],
            lambda s: ex.append(s) or {"ok": True},
        )
        assert ex == []
        assert res.aborted_early is True
        assert res.abort_reason == exp_reason


def test_default_stream_pipeline_enforces_cross_statement_holding_guard() -> None:
    pipeline = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    executed: list[str] = []
    chunks = [
        _tool_delta_chunk('{"code": "«grip!0»\\n«goto!0.1,0.2,0.3»\\n"}', call_id="c_guard", name="python"),
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    res = pipeline.run_streaming_turn(
        lambda m, t: iter(chunks),
        [],
        [],
        lambda s: executed.append(s) or {"ok": True},
    )
    assert not res.aborted_early
    assert len(executed) == 2
    assert "robot.gripper(0)" in executed[0]
    assert 'holding' in executed[1]
    assert "robot.goto((0.1, 0.2, 0.3))" in executed[1]


def test_stream_pipeline_unclosed_json_object_aborts_without_executing() -> None:
    pipeline = StreamPipeline(enable_ril_dsl=False)
    executed: list[str] = []
    # Code string closed `"move()"`, but enclosing JSON object is missing `}`!
    chunks = [
        _tool_delta_chunk('{"code": "move()"', call_id="c_open_obj", name="python"),
    ]
    res = pipeline.run_streaming_turn(
        lambda m, t: iter(chunks),
        [],
        [],
        lambda s: executed.append(s) or {"ok": True},
    )
    assert executed == []
    assert res.aborted_early is True
    assert res.abort_reason == "truncated_tool_call"


def test_stream_pipeline_malformed_sse_data_aborts_preserving_executed() -> None:
    pipeline = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    executed: list[str] = []
    chunks = [
        _tool_delta_chunk('{"code": "«find!\\"agentview\\",\\"step1\\"»\\n', call_id="c_mal_sse", name="python"),
        "data: {bad_json\n",
        _tool_delta_chunk('step2()\\n"}'),
    ]
    stream = _ClosableSSEStream(chunks)
    res = pipeline.run_streaming_turn(
        lambda m, t: stream,
        [],
        [],
        lambda s: executed.append(s) or {"ok": True},
        perception_fn=lambda op, args, kw, target_var=None: executed.append(f"robot.{op}({', '.join(repr(a) for a in args)})") or {"ok": True},
    )
    assert executed == ["robot.find('agentview', 'step1')"]
    assert res.consumed_call_ids == {"c_mal_sse"}
    assert res.aborted_early is True
    assert stream.closed is True
    assert (res.abort_reason or "").startswith("malformed_sse_json")


def test_raw_text_preserves_augassign_conditional_precondition_before_tool_call_and_trailing_compound() -> None:
    # Raw prose / legacy <tool_call> / Python outside «...» NEVER executes, while «...» at EOF executes cleanly.
    pipeline = StreamPipeline(enable_ril_dsl=True)
    ex_prose: list[str] = []
    res_prose = pipeline.run_streaming_turn(
        lambda m, t: iter([
            {"choices": [{"delta": {"content": 'x = 1\nassert safe\n<tool_call>{"name":"python","arguments":{"code":"boom()"}}</tool_call>\n'}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]),
        [],
        [],
        lambda s: ex_prose.append(s) or {"ok": True},
    )
    assert ex_prose == []
    assert res_prose.dispatched_statements == 0

    ex_eof: list[str] = []
    res_eof = pipeline.run_streaming_turn(
        lambda m, t: iter([
            {"choices": [{"delta": {"content": "«goto!0.1,0.2,0.3»"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]),
        [],
        [],
        lambda s: ex_eof.append(s) or {"ok": True},
    )
    assert len(ex_eof) == 1
    assert "robot.goto((0.1, 0.2, 0.3))" in ex_eof[0]
    assert res_eof.dispatched_statements == 1


def test_raw_text_stops_at_non_python_tool_call_preserves_tool_augassign_and_chained_assign() -> None:
    # Raw «finish!True,"done"» halts subsequent «goto!...» in the same reply.
    pipeline = StreamPipeline(enable_ril_dsl=True)
    executed: list[str] = []

    def _exec(stmt: str) -> dict[str, Any]:
        executed.append(stmt)
        if "__flashcua_finish__" in stmt:
            return {"ok": True, "finished": True, "output": "done"}
        return {"ok": True}

    res = pipeline.run_streaming_turn(
        lambda m, t: iter([
            {"choices": [{"delta": {"content": '«finish!True,"done"»\n«goto!0.1,0.2,0.3»'}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]),
        [],
        [],
        _exec,
    )
    assert len(executed) == 1
    assert '__flashcua_finish__(True, "done")' in executed[0]
    assert "Not run: finish was called earlier in this reply." in res.tool_output
    assert res.consumed_call_ids == {"raw_flashcua_1"}


def test_raw_xml_non_code_finish_halts_subsequent_python_preserving_preceding_assert() -> None:
    # Raw `<tool_call>` XML in delta.content is NOT parsed as tool calls; no action executes.
    pipeline = StreamPipeline(enable_ril_dsl=True)
    executed: list[str] = []
    chunks = [
        {
            "choices": [
                {
                    "delta": {
                        "content": (
                            "assert safe\n"
                            "<tool_call><function=finish><parameter=success>true</parameter></function></tool_call>\n"
                            "<tool_call><function=python><parameter=code>@g([0.1, 0.2, 0.3])</parameter></function></tool_call>\n"
                        )
                    }
                }
            ]
        },
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    res = pipeline.run_streaming_turn(
        lambda m, t: iter(chunks),
        [],
        [],
        lambda s: executed.append(s) or {"ok": True},
    )
    assert executed == []
    assert res.tool_calls == []


def test_raw_finish_preserved_in_tool_calls_multi_code_key_and_bare_python_eof() -> None:
    # 1. Raw `«done!"task complete"»` executes `__flashcua_finish__` and blocks subsequent «goto».
    pipe1 = StreamPipeline(enable_ril_dsl=True)
    ex1: list[str] = []
    res1 = pipe1.run_streaming_turn(
        lambda m, t: iter([
            {"choices": [{"delta": {"content": '«done!"task complete"» «goto!0.1,0.2,0.3»'}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]),
        [],
        [],
        lambda s: ex1.append(s) or ({"ok": True, "finished": True} if "__flashcua_finish__" in s else {"ok": True}),
    )
    assert len(ex1) == 1 and '__flashcua_finish__(True, "task complete")' in ex1[0]
    assert res1.tool_calls == []
    assert res1.consumed_call_ids == {"raw_flashcua_1"}

    # 2. `{"code":"x=1","source":"2"}` is rejected as ambiguous under single-canonical-field rule.
    pipe2 = StreamPipeline(enable_ril_dsl=False)
    ex2: list[str] = []
    chunks2 = [
        _tool_delta_chunk('{"code":"x=1","source":"2"}', call_id="c_multi_key", name="python"),
    ]
    res2 = pipe2.run_streaming_turn(lambda m, t: iter(chunks2), [], [], lambda s: ex2.append(s) or {"ok": True})
    assert ex2 == []
    assert res2.aborted_early is True
    assert res2.abort_reason == "ambiguous_or_invalid_python_tool_args"

    # 3. Bare-Python fallback in structured tool args is rejected cleanly under P0-5.
    pipe3 = StreamPipeline(enable_ril_dsl=False)
    ex3: list[str] = []
    chunks3 = [
        _tool_delta_chunk("x = 1\nprint(x)", call_id="c_bare", name="python"),
    ]
    res3 = pipe3.run_streaming_turn(lambda m, t: iter(chunks3), [], [], lambda s: ex3.append(s) or {"ok": True})
    assert ex3 == []
    assert res3.aborted_early is True
    assert res3.abort_reason == "ambiguous_or_invalid_python_tool_args"


def test_split_bare_python_no_premature_flush_and_reasoning_content_capture() -> None:
    # 1. Split bare-Python structured tool args (`x = 1` + `2\nprint(x)`) are rejected under P0-5 (canonical JSON only).
    pipe = StreamPipeline(enable_ril_dsl=False)
    ex: list[str] = []
    chunks = [
        _tool_delta_chunk("x = 1", call_id="c_split_bare", name="python", index=0),
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "2\nprint(x)"}}]}}]},
    ]
    res = pipe.run_streaming_turn(lambda m, t: iter(chunks), [], [], lambda s: ex.append(s) or {"ok": True})
    assert ex == []
    assert res.aborted_early is True
    assert res.abort_reason == "ambiguous_or_invalid_python_tool_args"

    # 2. `assistant_reasoning` captured from `delta.reasoning_content`.
    pipe_r = StreamPipeline(enable_ril_dsl=False)
    chunks_r = [
        {"choices": [{"delta": {"reasoning_content": "step A; "}}]},
        {"choices": [{"delta": {"reasoning_content": "step B"}}]},
        _tool_delta_chunk('{"code": "ok()\\n"}', call_id="c_reas", name="python"),
    ]
    res_r = pipe_r.run_streaming_turn(lambda m, t: iter(chunks_r), [], [], lambda s: {"ok": True})
    assert res_r.assistant_reasoning == "step A; step B"


def test_in_band_sse_error_envelope_reconciles_partial_or_raises_when_empty() -> None:
    # 1. Partial turn: SSE error after safe FlashCUA perception ran aborts cleanly & preserves `consumed_call_ids`.
    pipe = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    executed: list[str] = []
    chunks_partial = [
        _tool_delta_chunk('{"code": "«find!\\"agentview\\",\\"step1\\"»\\n', call_id="c_partial_err", name="python"),
        {"error": {"message": "vLLM internal error", "code": 500}},
    ]
    stream = _ClosableSSEStream(chunks_partial)
    res = pipe.run_streaming_turn(
        lambda m, t: stream,
        [],
        [],
        lambda s: executed.append(s) or {"ok": True},
        perception_fn=lambda op, args, kw, target_var=None: executed.append(f"robot.{op}({', '.join(repr(a) for a in args)})") or {"ok": True},
    )
    assert executed == ["robot.find('agentview', 'step1')"]
    assert res.consumed_call_ids == {"c_partial_err"}
    assert res.aborted_early is True
    assert stream.closed is True
    assert "sse_error_envelope" in (res.abort_reason or "")

    # 2. Empty turn: SSE error before any execution raises RuntimeError.
    pipe2 = StreamPipeline(enable_ril_dsl=False)
    chunks_empty = [{"error": {"message": "bad request", "code": 400}}]
    with pytest.raises(RuntimeError, match="SSE error envelope"):
        pipe2.run_streaming_turn(lambda m, t: iter(chunks_empty), [], [], lambda s: {"ok": True})


def test_raw_text_preserves_independent_semicolon_assignment_when_sibling_superseded() -> None:
    # Unclosed « after completed block + finish_reason="length" aborts with truncated_flashcua_block without re-running block 0.
    pipeline = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    executed: list[str] = []
    chunks = [
        {"choices": [{"delta": {"content": '«find!"agentview","ok"»\n«goto!0.1,0.2'}}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
    ]
    res = pipeline.run_streaming_turn(
        lambda m, t: iter(chunks), [], [], lambda s: executed.append(s) or {"ok": True}
    )
    assert len(executed) == 1 and 'robot.find("agentview", "ok")' in executed[0]
    assert res.aborted_early is True
    assert res.abort_reason == "truncated_flashcua_block"
    assert res.consumed_call_ids == {"raw_flashcua_1"}


def test_ttft_skips_empty_role_metadata_chunks_until_first_token_delta() -> None:
    import time

    pipe = StreamPipeline(enable_ril_dsl=False)

    def _delayed_stream() -> Any:
        yield {"choices": [{"delta": {"role": "assistant"}}]}
        time.sleep(0.06)
        yield {"choices": [{"delta": {"content": ""}}]}
        time.sleep(0.06)
        yield {"choices": [{"delta": {"content": "hello"}}]}
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5}}

    res = pipe.run_streaming_turn(lambda m, t: _delayed_stream(), [], [], lambda s: {"ok": True})
    assert res.assistant_text == "hello"
    assert res.ttft_s >= 0.10


def test_interleaved_bare_python_tool_calls_wait_for_completion_boundary() -> None:
    pipe = StreamPipeline(enable_ril_dsl=False)
    executed: list[str] = []
    chunks = [
        _tool_delta_chunk('{"code": "x=1', call_id="c0", name="python", index=0),
        _tool_delta_chunk('{"code": "print(x)\\n"}', call_id="c1", name="python", index=1),
        _tool_delta_chunk('2\\n"}', index=0),
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    res = pipe.run_streaming_turn(
        lambda m, t: iter(chunks), [], [], lambda s: executed.append(s) or {"ok": True}
    )
    assert executed == ["x=12", "print(x)"]
    assert not res.aborted_early


def test_raw_ril_first_statement_compile_error_emits_synthetic_call_with_diagnostic() -> None:
    pipe = StreamPipeline(enable_ril_dsl=True)
    chunks = [
        {"choices": [{"delta": {"content": "«goto!»\n"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    res = pipe.run_streaming_turn(lambda m, t: iter(chunks), [], [], lambda s: {"ok": True})
    assert res.aborted_early is True
    assert "raw_flashcua_1" in res.consumed_call_ids
    assert res.tool_calls == []
    assert "ValueError" in res.tool_output


def test_raw_tool_call_malformed_quoted_and_empty_python_call_barrier() -> None:
    # 1. Raw `<tool_call>` with malformed JSON in delta.content is NOT parsed/executed; prose only.
    pipe1 = StreamPipeline(enable_ril_dsl=True)
    exec1: list[str] = []
    chunks1 = [
        {"choices": [{"delta": {"content": '<tool_call>{"name":"finish","arguments":oops}</tool_call>\n«goto!0.1,0.2,0.3»\n'}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    res1 = pipe1.run_streaming_turn(lambda m, t: iter(chunks1), [], [], lambda s: exec1.append(s) or {"ok": True})
    assert len(exec1) == 1 and "robot.goto((0.1, 0.2, 0.3))" in exec1[0]
    assert not res1.aborted_early

    # 2. Raw `<tool_call>` inside delta.content when enable_ril_dsl=False is completely ignored.
    pipe2 = StreamPipeline(enable_ril_dsl=False)
    exec2: list[str] = []
    quoted_stmt = 'print(\'<tool_call>{"name":"python","arguments":{"code":"robot.goto(p)"}}</tool_call>\')\n'
    chunks2 = [
        {"choices": [{"delta": {"content": quoted_stmt}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    res2 = pipe2.run_streaming_turn(lambda m, t: iter(chunks2), [], [], lambda s: exec2.append(s) or {"ok": True})
    assert exec2 == []
    assert not res2.aborted_early

    # 3. Structured python call index=0 with `{}` args aborts (`empty_python_tool_args`) and blocks index=1.
    pipe3 = StreamPipeline(enable_ril_dsl=False)
    exec3: list[str] = []
    chunks3 = [
        _tool_delta_chunk("{}", call_id="c0_empty", name="python", index=0),
        _tool_delta_chunk('{"code": "robot.goto([0.1, 0.2, 0.3])\\n"}', call_id="c1_after", name="python", index=1),
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    res3 = pipe3.run_streaming_turn(lambda m, t: iter(chunks3), [], [], lambda s: exec3.append(s) or {"ok": True})
    assert exec3 == []
    assert res3.aborted_early is True
    assert "empty_python_tool_args" in (res3.abort_reason or "")


def test_missing_tool_call_index_gap_at_eof_sets_aborted_and_blocks_later_index() -> None:
    pipe = StreamPipeline(enable_ril_dsl=False)
    executed: list[str] = []
    chunks = [
        _tool_delta_chunk('{"code": "step0()\\n"}', call_id="c0", name="python", index=0),
        _tool_delta_chunk('{"code": "step2()\\n"}', call_id="c2", name="python", index=2),
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    res = pipe.run_streaming_turn(
        lambda m, t: iter(chunks), [], [], lambda s: executed.append(s) or {"ok": True}
    )
    assert executed == ["step0()"]
    assert res.aborted_early is True
    assert res.abort_reason == "missing_tool_call_index_1"
    assert "c2" not in res.consumed_call_ids


def test_round31_shared_turn_guard_empty_raw_python_and_gap_after_non_python() -> None:
    # 1. Sequential Python calls in one turn share turn-level CumulativeRILCompiler:
    # Call 0 `r = @gr(0)` (holding=False) aborts Call 1 `@g([1, 2, 3])` before `robot.goto` executes!
    class _FakeGripRes:
        ok = True
        holding = False

    class _SpyRobot:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def gripper(self, *args: Any, **kwargs: Any) -> _FakeGripRes:
            self.calls.append("gripper")
            return _FakeGripRes()

        def goto(self, *args: Any, **kwargs: Any) -> None:
            self.calls.append("goto")

    robot = _SpyRobot()
    ns: dict[str, Any] = {"robot": robot}
    pipe1 = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    chunks1 = [
        _tool_delta_chunk('{"code": "«grip!0»\\n"}', call_id="c0_gr", name="python", index=0),
        _tool_delta_chunk('{"code": "«goto!1,2,3»\\n"}', call_id="c1_go", name="python", index=1),
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]

    def _exec_real(stmt: str) -> dict[str, Any]:
        exec(stmt, ns)
        return {"ok": True}

    res1 = pipe1.run_streaming_turn(lambda m, t: iter(chunks1), [], [], _exec_real)
    assert res1.aborted_early is True
    assert "not holding" in (res1.abort_reason or "")
    assert robot.calls == ["gripper"]

    # 2. Empty/malformed raw «» blocks abort BEFORE trailing «goto!...» executes.
    for raw_empty in (
        "«»\n«goto!0.1,0.2,0.3»\n",
        "«   »\n«goto!0.1,0.2,0.3»\n",
        "«goto!0.1,«0.2»\n«goto!0.1,0.2,0.3»\n",
    ):
        pipe_raw = StreamPipeline(enable_ril_dsl=True)
        exec_raw: list[str] = []
        res_raw = pipe_raw.run_streaming_turn(
            lambda m, t, re_txt=raw_empty: iter([{"choices": [{"delta": {"content": re_txt}}]}]),
            [],
            [],
            lambda s: exec_raw.append(s) or {"ok": True},
        )
        assert exec_raw == []
        assert res_raw.aborted_early is True

    # 3. EOF index gap after non-Python frontier (`finish` at index 0 + `python` at index 2 missing 1).
    pipe_gap = StreamPipeline(enable_ril_dsl=False)
    exec_gap: list[str] = []
    chunks_gap = [
        _tool_delta_chunk('{"success": true}', call_id="c0_fin", name="finish", index=0),
        _tool_delta_chunk('{"code": "step2()\\n"}', call_id="c2_py", name="python", index=2),
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    res_gap = pipe_gap.run_streaming_turn(
        lambda m, t: iter(chunks_gap), [], [], lambda s: exec_gap.append(s) or {"ok": True}
    )
    assert exec_gap == []
    assert res_gap.aborted_early is True
    assert res_gap.abort_reason == "missing_tool_call_index_1"


def test_round32_sse_stops_at_done_and_finish_reason_length_aborts_cleanly() -> None:
    # 1. Stream stops immediately at `data: [DONE]` without executing trailing chunks.
    pipe_done = StreamPipeline(enable_ril_dsl=False)
    exec_done: list[str] = []
    chunks_done = [
        _tool_delta_chunk('{"code": "ok0()\\n"}', call_id="c0", name="python", index=0),
        "data: [DONE]",
        _tool_delta_chunk('{"code": "after_done()\\n"}', call_id="c1", name="python", index=1),
    ]
    res_done = pipe_done.run_streaming_turn(
        lambda m, t: iter(chunks_done), [], [], lambda s: exec_done.append(s) or {"ok": True}
    )
    assert exec_done == ["ok0()"]
    assert not any("after_done" in s for s in exec_done)
    assert not res_done.aborted_early

    # 2. `finish_reason="length"` on incomplete tool call sets `abort_reason="finish_reason_length"`
    # without executing incomplete buffered code.
    pipe_len1 = StreamPipeline(enable_ril_dsl=False)
    exec_len1: list[str] = []
    chunks_len1 = [
        _tool_delta_chunk('{"code": "half_cmd', call_id="c_len", name="python", index=0),
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
    ]
    res_len1 = pipe_len1.run_streaming_turn(
        lambda m, t: iter(chunks_len1), [], [], lambda s: exec_len1.append(s) or {"ok": True}
    )
    assert exec_len1 == []
    assert res_len1.aborted_early is True
    assert res_len1.abort_reason == "finish_reason_length"

    # 3. `finish_reason="length"` on incomplete raw « block sets `abort_reason="truncated_flashcua_block"`
    # without executing unclosed buffered action.
    pipe_len2 = StreamPipeline(enable_ril_dsl=True)
    exec_len2: list[str] = []
    chunks_len2 = [
        {"choices": [{"delta": {"content": "«goto!0.1,0.2,0.3"}, "finish_reason": "length"}]},
    ]
    res_len2 = pipe_len2.run_streaming_turn(
        lambda m, t: iter(chunks_len2), [], [], lambda s: exec_len2.append(s) or {"ok": True}
    )
    assert exec_len2 == []
    assert res_len2.aborted_early is True
    assert res_len2.abort_reason == "truncated_flashcua_block"


@pytest.mark.parametrize(
    "bad_args",
    [
        '{"command": "robot.look()\\n", "code": "pass"}',
        '{"command": "robot.look()"}',
        '{"": "a()"}',
        '{"code": "a()", "code": "b()"}',
    ],
)
def test_round33_rejects_alias_and_mixed_python_tool_args(bad_args: str) -> None:
    pipe = StreamPipeline(enable_ril_dsl=False)
    executed: list[str] = []
    chunks = [
        _tool_delta_chunk(bad_args, call_id="c_bad_alias", name="python", index=0),
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    res = pipe.run_streaming_turn(
        lambda m, t: iter(chunks), [], [], lambda s: executed.append(s) or {"ok": True}
    )
    assert executed == []
    assert res.aborted_early is True
    assert res.abort_reason == "ambiguous_or_invalid_python_tool_args"

    # Raw <tool_call> text in delta.content is never parsed/executed when enable_ril_dsl=False.
    pipe_raw = StreamPipeline(enable_ril_dsl=False)
    exec_raw: list[str] = []
    raw_chunks = [
        {"choices": [{"delta": {"content": f'<tool_call>{{"name":"python","arguments":{bad_args}}}</tool_call>\n'}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    res_raw = pipe_raw.run_streaming_turn(
        lambda m, t: iter(raw_chunks), [], [], lambda s: exec_raw.append(s) or {"ok": True}
    )
    assert exec_raw == []
    assert not res_raw.aborted_early


def test_round35_duplicate_tool_call_id_aborts_cleanly_without_overwriting_buffer() -> None:
    pipe = StreamPipeline(enable_ril_dsl=False)
    executed: list[str] = []
    chunks = [
        _tool_delta_chunk('{"code": "first()\\n"}', call_id="dup_id", name="python", index=0),
        _tool_delta_chunk('{"code": "second()\\n"}', call_id="dup_id", name="python", index=1),
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    res = pipe.run_streaming_turn(
        lambda m, t: iter(chunks), [], [], lambda s: executed.append(s) or {"ok": True}
    )
    assert res.aborted_early is True
    assert res.abort_reason == "duplicate_tool_call_id"
    assert not any("second" in s for s in executed)


def test_round37_buffers_physical_actuation_until_strict_json_and_blocks_prose_before_non_python() -> None:
    # 1. [P1-3] Duplicate `code` key and trailing garbage after `}` abort with ZERO `robot.goto` calls executed.
    for bad_split in (
        ['{"code": "robot.goto(x)\\n"', ', "code": "robot.goto(y)"}'],
        ['{"code": "robot.goto(x)\\n"', '}garbage'],
    ):
        pipe = StreamPipeline(enable_ril_dsl=False)
        executed: list[str] = []
        chunks = [
            _tool_delta_chunk(bad_split[0], call_id="c_act", name="python", index=0),
            _tool_delta_chunk(bad_split[1], call_id="c_act", name="", index=0),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        res = pipe.run_streaming_turn(
            lambda m, t: iter(chunks), [], [], lambda s: executed.append(s) or {"ok": True}
        )
        assert res.aborted_early is True
        assert not any("robot.goto" in s for s in executed)

    # 2. [P1-4] Unrelated assistant prose / raw <tool_call> in delta.content does NOT execute when enable_ril_dsl=False.
    pipe_prose = StreamPipeline(enable_ril_dsl=False)
    exec_prose: list[str] = []
    prose_chunks = [
        {"choices": [{"delta": {"content": "x = 1\nmove_arm()\n<tool_call>{\"name\":\"finish\",\"arguments\":{\"success\":true}}</tool_call>\n"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    res_prose = pipe_prose.run_streaming_turn(
        lambda m, t: iter(prose_chunks), [], [], lambda s: exec_prose.append(s) or {"ok": True}
    )
    assert exec_prose == []
    assert res_prose.tool_calls == []


def test_round38_truncated_both_arc_indirect_zero_actuation_fragmented_name_and_raw_pre_abort() -> None:
    # #4: Truncated / late-corrupted dual-arm FlashCUA, `robot.both`, `robot.arc`, and indirect helper execute ZERO actuator calls.
    for ril_mode, payload_chunks in (
        (True, ['{"code": "«goto!left,0.1,0.1,0.1 | goto!right,0.2,0.2,0.2»\\n"', ', "code": "«goto!left,0.3,0.3,0.3»"}']),
        (False, ['{"code": "robot.both([0.1], [0.2])\\n', 'unclosed']),
        (False, ['{"code": "robot.arc([0.1, 0.2, 0.3], [0.4, 0.5, 0.6])\\n"', '}trailing']),
        (False, ['{"code": "move_helper()\\n"', ', "source": "bad"}']),
    ):
        pipe = StreamPipeline(enable_ril_dsl=ril_mode, dual_arm=True)
        executed: list[str] = []
        chunks = [
            _tool_delta_chunk(payload_chunks[0], call_id="c_buf", name="python", index=0),
            _tool_delta_chunk(payload_chunks[1], call_id="c_buf", name="", index=0),
        ]
        res = pipe.run_streaming_turn(
            lambda m, t: iter(chunks), [], [], lambda s: executed.append(s) or {"ok": True}
        )
        assert res.aborted_early is True
        assert executed == []
        assert res.dispatched_statements == 0

    # #7a: Fragmented SSE function name `"py"` + `"thon"` followed by split JSON executes exactly once with valid record.
    pipe_frag = StreamPipeline(enable_ril_dsl=False)
    exec_frag: list[str] = []
    frag_chunks = [
        _tool_delta_chunk('{"code": "robot.find(\'agentview\', \'cup\')\\n', call_id="c_frag", name="py", index=0),
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "thon", "arguments": 'robot.goto([0.1, 0.2, 0.3])\\n"}'}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    res_frag = pipe_frag.run_streaming_turn(
        lambda m, t: iter(frag_chunks), [], [], lambda s: exec_frag.append(s) or {"ok": True}
    )
    assert not res_frag.aborted_early
    assert exec_frag == ["robot.find('agentview', 'cup')", "robot.goto([0.1, 0.2, 0.3])"]
    assert res_frag.consumed_call_ids == {"c_frag"}
    assert "c_frag" in res_frag.call_outputs_by_id

    # #7b: Malformed nested `«` inside a raw block aborts before executing the block.
    pipe_raw_abort = StreamPipeline(enable_ril_dsl=True)
    exec_raw_abort: list[str] = []
    raw_bad_chunks = [
        {"choices": [{"delta": {"content": "«goto!0.1,«0.2,0.3»\n"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    res_raw_abort = pipe_raw_abort.run_streaming_turn(
        lambda m, t: iter(raw_bad_chunks), [], [], lambda s: exec_raw_abort.append(s) or {"ok": True}
    )
    assert res_raw_abort.aborted_early is True
    assert res_raw_abort.abort_reason == "malformed_flashcua_block"
    assert exec_raw_abort == []


def test_round39_indirect_actuator_aliasing_deferred_until_json_complete() -> None:
    # P0: Indirect aliasing (`fn = robot.goto`, `r2 = robot`) is NOT treated as speculative perception;
    # nothing executes mid-stream before `}` validation, and truncated JSON executes ZERO statements.
    for code_body in (
        "fn = robot.goto\nfn([0.1, 0.2, 0.3])\n",
        "r2 = robot\nr2.goto([0.1, 0.2, 0.3])\n",
    ):
        # 1) Truncated JSON (no closing `}`) -> zero statements dispatched even after complete lines.
        pipe_trunc = StreamPipeline(enable_ril_dsl=False)
        exec_trunc: list[str] = []
        trunc_chunks = [
            _tool_delta_chunk(f'{{"code": {json.dumps(code_body)}', call_id="c_alias_t", name="python", index=0),
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]
        res_t = pipe_trunc.run_streaming_turn(
            lambda m, t: iter(trunc_chunks), [], [], lambda s: exec_trunc.append(s) or {"ok": True}
        )
        assert res_t.aborted_early is True
        assert exec_trunc == []
        assert res_t.dispatched_statements == 0

        # 2) Complete JSON -> first chunk leaves mid-stream queue empty until closing `}` validates payload.
        pipe_ok = StreamPipeline(enable_ril_dsl=False)
        exec_ok: list[str] = []
        seen_midstream_counts: list[int] = []

        def _gen_chunks() -> Any:
            yield _tool_delta_chunk(f'{{"code": {json.dumps(code_body)}', call_id="c_alias_ok", name="python", index=0)
            seen_midstream_counts.append(len(exec_ok))
            yield _tool_delta_chunk("}", call_id="c_alias_ok", name="", index=0)
            yield {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}

        res_ok = pipe_ok.run_streaming_turn(
            lambda m, t: _gen_chunks(), [], [], lambda s: exec_ok.append(s) or {"ok": True}
        )
        assert not res_ok.aborted_early
        assert seen_midstream_counts == [0]
        assert len(exec_ok) == 2


def test_round40_incomplete_raw_eof_annassign_len_invalid_index_and_full_call_prevalidation() -> None:
    # 1. [P1-01]: Raw FlashCUA block without [DONE] or terminal finish_reason aborts cleanly.
    pipe_inc = StreamPipeline(enable_ril_dsl=True)
    exec_inc: list[str] = []
    res_inc = pipe_inc.run_streaming_turn(
        lambda m, t: iter([{"choices": [{"delta": {"content": "«goto!0.1,0.2,0.3»\n"}}]}]),
        [],
        [],
        lambda s: exec_inc.append(s) or {"ok": True},
    )
    assert len(exec_inc) == 1
    assert res_inc.aborted_early is True
    assert res_inc.abort_reason == "incomplete_stream_without_finish"

    # 2. [P0-04]: Executable AnnAssign (`x: robot.goto(...) = 1`) and `len(...)` are NOT treated as safe perception.
    for expr in ("x: robot.goto([0.1, 0.2, 0.3]) = 1\n", "y = len([1, 2])\n"):
        pipe_ann = StreamPipeline(enable_ril_dsl=False)
        exec_ann: list[str] = []
        trunc_ann = [
            _tool_delta_chunk(f'{{"code": {json.dumps(expr)}', call_id="c_ann", name="python", index=0),
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]
        res_ann = pipe_ann.run_streaming_turn(
            lambda m, t: iter(trunc_ann), [], [], lambda s: exec_ann.append(s) or {"ok": True}
        )
        assert res_ann.aborted_early is True
        assert exec_ann == []

    # 3. [P1-03]: Complete-call pre-validation rejects `robot.goto(...)\n«goto!»` BEFORE `robot.goto` executes!
    pipe_full = StreamPipeline(enable_ril_dsl=True, dual_arm=True)
    exec_full: list[str] = []
    chunks_full = [
        _tool_delta_chunk('{"code": "robot.goto([0.1, 0.2, 0.3])\\n«goto!»\\n"}', call_id="c_pre", name="python", index=0),
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    res_full = pipe_full.run_streaming_turn(
        lambda m, t: iter(chunks_full), [], [], lambda s: exec_full.append(s) or {"ok": True}
    )
    assert res_full.aborted_early is True
    assert exec_full == []

    # 4. [P1-02]: Invalid tool_call indices (-1, True, 1.5, 9999, None) abort with invalid_tool_call_index.
    for bad_idx in (-1, True, 1.5, 9999, None):
        pipe_idx = StreamPipeline(enable_ril_dsl=False)
        ex_idx: list[str] = []
        bad_chunk = {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": bad_idx,
                                "id": "c_bad_idx",
                                "type": "function",
                                "function": {"name": "python", "arguments": '{"code": "ok()\\n"}'},
                            }
                        ]
                    }
                }
            ]
        }
        res_idx = pipe_idx.run_streaming_turn(
            lambda m, t: iter([bad_chunk]), [], [], lambda s: ex_idx.append(s) or {"ok": True}
        )
        assert ex_idx == []
        assert res_idx.aborted_early is True
        assert str(res_idx.abort_reason).startswith("invalid_tool_call_index")


def test_round41_m2_strict_perception_raw_syntax_precompile_and_turn_compiler() -> None:
    from flashcua_rua.stream_pipeline import CumulativeRILCompiler

    # 1. [P0-04]: Ordinary variables, subscripts, arithmetic, and unexpanded _ril_f are buffered until `}`.
    for expr in (
        'robot.find(cam, "cup")\n',
        "x = a[0]\n",
        "x = y + 1\n",
        '_ril_f("agentview", "cup")\n',
    ):
        pipe_buf = StreamPipeline(enable_ril_dsl=True)
        ex_buf: list[str] = []
        chunks_buf = [
            _tool_delta_chunk(f'{{"code": {json.dumps(expr)}', call_id="c_buf", name="python", index=0),
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]
        res_buf = pipe_buf.run_streaming_turn(
            lambda m, t: iter(chunks_buf), [], [], lambda s: ex_buf.append(s) or {"ok": True}
        )
        assert res_buf.aborted_early is True
        assert ex_buf == []

    # Literal FlashCUA perception streams mid-turn via perception_fn before `«goto!...»`,
    # while `«goto!...»` waits for `}`, and with perception_fn=None everything defers until `}`.
    import types

    pipe_ok = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    ex_ok: list[str] = []
    seen_during_stream: list[int] = []

    def _stream_ok():
        yield _tool_delta_chunk('{"code": "«find!\\"agentview\\",\\"cup\\"»\\n', call_id="c_ok", name="python", index=0)
        yield _tool_delta_chunk("«goto!0.1,0.2,0.3»\\n", index=0)
        seen_during_stream.append(len(ex_ok))
        yield _tool_delta_chunk('"}', index=0)
        yield {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}

    res_ok = pipe_ok.run_streaming_turn(
        lambda m, t: _stream_ok(),
        [],
        [],
        lambda s: ex_ok.append(s) or {"ok": True},
        perception_fn=lambda op, args, kw, target_var=None: ex_ok.append(f"{target_var} = robot.{op}{args!r}") or {"ok": True, "value": types.SimpleNamespace(xyz=[0.1, 0.2, 0.3], ok=True)},
    )
    assert res_ok.aborted_early is False
    assert seen_during_stream == [1]
    assert len(ex_ok) == 2 and "robot.find" in ex_ok[0] and "robot.goto((0.1, 0.2, 0.3))" in ex_ok[1]

    # Without perception_fn, even `«find!...»` safely buffers until `}`.
    pipe_nop = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    ex_nop: list[str] = []
    seen_nop: list[int] = []

    def _stream_nop():
        yield _tool_delta_chunk('{"code": "«find!\\"agentview\\",\\"cup\\"»\\n', call_id="c_nop", name="python", index=0)
        yield _tool_delta_chunk("«goto!0.1,0.2,0.3»\\n", index=0)
        seen_nop.append(len(ex_nop))
        yield _tool_delta_chunk('"}', index=0)
        yield {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}

    res_nop = pipe_nop.run_streaming_turn(lambda m, t: _stream_nop(), [], [], lambda s: ex_nop.append(s) or {"ok": True})
    assert res_nop.aborted_early is False
    assert seen_nop == [0]
    assert len(ex_nop) == 2

    # 2. [P1-04]: Invalid trailing FlashCUA block fails dry-compilation without dispatching invalid block.
    pipe_raw = StreamPipeline(enable_ril_dsl=True)
    ex_raw: list[str] = []
    raw_chunks = [
        {"choices": [{"delta": {"content": "«goto!0.1,0.2,0.3»\n"}}]},
        {"choices": [{"delta": {"content": "«goto!1 + * 2»\n"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    res_raw = pipe_raw.run_streaming_turn(
        lambda m, t: iter(raw_chunks), [], [], lambda s: ex_raw.append(s) or {"ok": True}
    )
    assert len(ex_raw) == 1 and "robot.goto((0.1, 0.2, 0.3))" in ex_raw[0]
    assert res_raw.aborted_early is True

    # 3. [P1-07]: Shared `turn_compiler` passed in & returned on StreamTurnResult retains pending guards across calls.
    shared_tc = CumulativeRILCompiler(dual_arm=False, enable_ril_dsl=True)
    pipe_tc = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    chunks_tc = [
        _tool_delta_chunk('{"code": "«grip!0»\\n"}', call_id="c_tc0", name="python", index=0),
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    res_tc = pipe_tc.run_streaming_turn(
        lambda m, t: iter(chunks_tc),
        [],
        [],
        lambda s: {"ok": True},
        turn_compiler=shared_tc,
    )
    assert res_tc.turn_compiler is shared_tc
    compiled_follow = shared_tc.compile_next("«goto!0.4,0.5,0.6»\n")
    assert 'holding' in compiled_follow


def test_round42_p0_06_07_p1_08_13_mutable_perception_raw_import_struct_eof_and_marker() -> None:
    # 1. [P0-06]: Non-block `robot.find(...)` does NOT run early even when `perception_fn` is provided.
    pipe_mut = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    ex_mut: list[str] = []
    seen_mut: list[int] = []

    def _stream_mut():
        yield _tool_delta_chunk('{"code": "robot.find(\'agentview\', \'cup\')\\n', call_id="c_mut", name="python", index=0)
        seen_mut.append(len(ex_mut))
        yield _tool_delta_chunk('"}', index=0)
        yield {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}

    res_mut = pipe_mut.run_streaming_turn(
        lambda m, t: _stream_mut(),
        [],
        [],
        lambda s: ex_mut.append(s) or {"ok": True},
        perception_fn=lambda op, args, kw, tv=None: ex_mut.append(f"early:{op}") or {"ok": True},
    )
    assert res_mut.aborted_early is False
    assert seen_mut == [0]
    assert ex_mut == ["robot.find('agentview', 'cup')"]

    # 2. [P0-07]: Unrelated raw `import os` alongside `«goto!...»` MUST NOT execute!
    pipe_imp = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    ex_imp: list[str] = []
    chunks_imp = [
        {"choices": [{"delta": {"content": "import os\n«goto!0.1,0.2,0.3»\n"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]
    res_imp = pipe_imp.run_streaming_turn(
        lambda m, t: iter(chunks_imp), [], [], lambda s: ex_imp.append(s) or {"ok": True}
    )
    assert not any("import os" in s for s in ex_imp)
    assert len(ex_imp) == 1 and "robot.goto((0.1, 0.2, 0.3))" in ex_imp[0]

    # 3. [P1-08]: Unexpected EOF after complete JSON structured tool call without terminal finish/DONE aborts.
    pipe_eof = StreamPipeline(enable_ril_dsl=False)
    ex_eof: list[str] = []
    chunks_eof = [_tool_delta_chunk('{"code": "robot.goto([0.1, 0.2, 0.3])\\n"}', call_id="c_eof", name="python", index=0)]
    res_eof = pipe_eof.run_streaming_turn(
        lambda m, t: iter(chunks_eof), [], [], lambda s: ex_eof.append(s) or {"ok": True}
    )
    assert res_eof.aborted_early is True
    assert res_eof.abort_reason == "incomplete_stream_without_finish"

    # 4. [P1-13]: `# __FLASHCUA_STMT_BOUNDARY__` inside string/comment does not corrupt CumulativeRILCompiler.
    from flashcua_rua.stream_pipeline import CumulativeRILCompiler

    tc_marker = CumulativeRILCompiler(dual_arm=False, enable_ril_dsl=True)
    comp_a = tc_marker.compile_next('s = "# __FLASHCUA_STMT_BOUNDARY__"\n')
    assert "__FLASHCUA_STMT_BOUNDARY__" in comp_a
    comp_b = tc_marker.compile_next("«grip!0»\n")
    assert "robot.gripper(0)" in comp_b
    comp_c = tc_marker.compile_next("«goto!0.1,0.2,0.3»\n")
    assert "holding" in comp_c and "robot.goto((0.1, 0.2, 0.3))" in comp_c


def test_stream_pipeline_midblock_chain_splits_perception_overlap() -> None:
    import types

    pipeline = StreamPipeline(enable_ril_dsl=True, dual_arm=False)
    events: list[str] = []
    executed: list[str] = []

    def _stream() -> Iterator[dict[str, Any]]:
        events.append("yield_find")
        yield {"choices": [{"delta": {"content": '«find!"agentview","cup" > '}}]}
        events.append("yield_goto")
        yield {"choices": [{"delta": {"content": "goto!0.1,0.2,0.3»\n"}}]}
        yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

    def p_fn(op: str, args: tuple[Any, ...], kw: dict[str, Any], target_var: str | None = None) -> dict[str, Any]:
        events.append(f"p:{op}")
        executed.append(f"p:{op}:{target_var}")
        return {"ok": True, "output": "found", "value": types.SimpleNamespace(ok=True, xyz=[0.1, 0.2, 0.3])}

    def e_fn(stmt: str) -> dict[str, Any]:
        events.append("e:goto")
        executed.append(stmt)
        return {"ok": True, "output": "moved"}

    res = pipeline.run_streaming_turn(lambda m, t: _stream(), [], [], e_fn, perception_fn=p_fn)
    assert res.aborted_early is False
    assert executed[0].startswith("p:find:")
    assert "robot.goto((0.1, 0.2, 0.3))" in executed[1]
    # `find!` inside `«find!... > goto!...»` executed via perception_fn BEFORE chunk 2 (`goto!...»`) yielded!
    assert events.index("p:find") < events.index("yield_goto")

    # Trap A: perception_fn declaring `compiled` parameter receives compiled code alongside `target_var`.
    compiled_seen: list[tuple[str | None, str | None]] = []

    def p_compiled_fn(
        op: str,
        args: tuple[Any, ...],
        kw: dict[str, Any],
        target_var: str | None = None,
        compiled: str | None = None,
    ) -> dict[str, Any]:
        compiled_seen.append((target_var, compiled))
        return {"ok": True, "output": "found", "value": types.SimpleNamespace(ok=True, xyz=[0.1, 0.2, 0.3])}

    res2 = pipeline.run_streaming_turn(lambda m, t: _stream(), [], [], e_fn, perception_fn=p_compiled_fn)
    assert res2.aborted_early is False
    assert len(compiled_seen) == 1
    assert compiled_seen[0][0] is not None and "robot.find" in (compiled_seen[0][1] or "")
