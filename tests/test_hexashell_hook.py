"""Black-box integration tests for FlashCUAHexaShellAdapter and static repo hygiene."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Callable, Iterator, Mapping

import numpy as np
import pytest

from flashcua_rua.adapters.hexashell_hook import FlashCUAHexaShellAdapter, install_harness_hooks
from flashcua_rua.config import HarnessConfig


# ---------------------------------------------------------------------------
# Lightweight mock HexaShell runtime (non-invasive, pure test double)
# ---------------------------------------------------------------------------


@dataclass
class _MockKernelResult:
    output: str = ""
    error: str | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)
    stopped: bool = False
    restarted: bool = False
    elapsed: float = 0.01


@dataclass
class _MockReply:
    text: str = ""
    calls: list[dict[str, Any]] = field(default_factory=list)
    reasoning: str | None = None
    raw_message: dict[str, Any] | None = None
    finish_reason: str = "stop"
    usage: dict[str, Any] = field(default_factory=lambda: {"prompt": 100, "completion": 20, "cached": 0, "reasoning": 0})
    seconds: float = 0.05
    first_s: float = 0.02
    attempts: int = 1


class _MockSettings:
    def __init__(self) -> None:
        self.max_turns = 8
        self.budget_s = 120.0
        self.nudges = 2
        self.api = "openai"
        self.history_reasoning = True
        self.images_max = 90
        self.images_low = 60
        self.jpeg_quality = 90
        self.max_tokens = 2048


class _MockRecords:
    def __init__(self) -> None:
        self.texts: dict[str, str] = {}
        self.jsons: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []
        self.cells: list[tuple[int, str, dict[str, Any]]] = []
        self.frame_dumps: list[tuple[str, dict[str, Any]]] = []
        self.pictures: list[tuple[int, str, bytes]] = []

    def write_text(self, name: str, text: str) -> None:
        self.texts[name] = text

    def write_json(self, name: str, data: dict[str, Any]) -> None:
        self.jsons[name] = data

    def event(self, data: dict[str, Any]) -> None:
        self.events.append(data)

    def cell(self, number: int, code: str, info: dict[str, Any]) -> None:
        self.cells.append((number, code, info))

    def frames(self, tag: str, frames: Any) -> None:
        val = dict(frames) if isinstance(frames, Mapping) else list(frames)
        self.frame_dumps.append((tag, val))

    def picture(self, num: int, kind: str, data: bytes) -> str:
        self.pictures.append((num, kind, data))
        return f"pic_{num}_{kind}.jpg"


class _MockPicture:
    def __init__(self, number: int, caption: str, data: bytes, pinned: bool = False, kind: str = "look") -> None:
        self.number = number
        self.caption = caption
        self.data = data
        self.pinned = pinned
        self.kind = kind
        self.file: str | None = None
        self.wire_size = len(data)


class _MockConversation:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        self.pictures: dict[int, _MockPicture] = {}
        self._count = 0
        self._live: list[Any] = []
        self.dropped = 0
        self.thinking_cleared = 0

    def wire(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in self.messages:
            mc = dict(m)
            if isinstance(mc.get("content"), list):
                mc["content"] = [
                    {k: v for k, v in p.items() if k != "_picture"} if isinstance(p, dict) else p
                    for p in mc["content"]
                ]
            out.append(mc)
        return out

    def trim(self) -> list[int]:
        return []

    def assistant(self, text: str, calls: list[dict[str, Any]], blocks: Any, reasoning: str | None) -> None:
        msg: dict[str, Any] = {"role": "assistant", "content": text or ""}
        if calls:
            msg["tool_calls"] = calls
        if reasoning is not None:
            msg["reasoning_content"] = reasoning
        self.messages.append(msg)

    def tool(self, call_id: str, text: str) -> None:
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": text})

    def user(self, text: str, pics: list[Any] | None = None) -> None:
        if not pics:
            self.messages.append({"role": "user", "content": text})
            return
        parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for p in pics:
            parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}, "_picture": p})
        self.messages.append({"role": "user", "content": parts})


class _MockSession:
    def __init__(self) -> None:
        self.over = False
        self.step = 0
        self.step_limit = 50
        self.dispatch_log: list[str] = []
        self.host = type("Host", (), {"proprio": {"tcp": np.eye(4)}, "snap": None})()
        self._frames = {
            "agentview": np.full((128, 128, 3), 80, dtype=np.uint8),
            "wrist": np.full((128, 128, 3), 120, dtype=np.uint8),
        }

    def dispatch(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
        self.dispatch_log.append(name)
        if name in ("goto", "both", "arc"):
            self.step += 1
            # Move wrist pixels + update tcp pose slightly on motion.
            tcp = np.eye(4)
            tcp[0, 3] = 0.02 * self.step
            self.host.proprio = {"tcp": tcp}
            self._frames["wrist"] = np.roll(self._frames["wrist"], 4, axis=1)
        return {"ok": True, "xyz": [0.1, 0.2, 0.3]}

    def frames(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self._frames.items()}

    def nudge_text(self) -> str:
        return "Please call python or finish."

    def pictures_shown(self) -> None:
        return None

    def cell_note(self) -> str | None:
        return None


class _MockKernel:
    def __init__(self, session: _MockSession) -> None:
        self.session = session
        self.run_history: list[str] = []
        self.next_error: str | None = None

    def run(self, code: str) -> _MockKernelResult:
        self.run_history.append(code)
        if self.next_error:
            err = self.next_error
            self.next_error = None
            return _MockKernelResult(output=err, error=err, calls=[{"name": "goto"}])
        if "robot.goto" in code:
            self.session.dispatch("goto", ([0.1, 0.2, 0.3],), {})
            return _MockKernelResult(output="moved", calls=[{"name": "goto"}])
        if "robot.find" in code:
            return _MockKernelResult(output="found", calls=[{"name": "find"}])
        if "robot.look" in code:
            self.session.dispatch("look", (), {})
            return _MockKernelResult(output="looked", calls=[{"name": "look"}])
        return _MockKernelResult(output="ok", calls=[])


class _MockGateway:
    def __init__(self, turn_script: Callable[[int, dict[str, Any]], list[dict[str, Any]]]) -> None:
        self._turn_script = turn_script
        self.reasoning_effort: str | None = None
        self.captured_bodies: list[dict[str, Any]] = []
        self._turn = 0

    def body(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], tool_choice: str = "auto") -> dict[str, Any]:
        return {
            "model": "sensenova-roborosi-27b",
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
        }

    def stream_ask(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        self._turn += 1
        body = self.body(messages, tools)
        self.captured_bodies.append(body)
        chunks = self._turn_script(self._turn, body)
        return iter(chunks)

    def ask(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        deadline: float,
        stop: Any = None,
        tool_choice: str = "auto",
    ) -> _MockReply:
        self._turn += 1
        body = self.body(messages, tools)
        self.captured_bodies.append(body)
        return _MockReply()


class _MockEpisode:
    def __init__(self, session: _MockSession, gateway: _MockGateway) -> None:
        self.s = _MockSettings()
        self.session = session
        self.gateway = gateway
        self.conv = _MockConversation()
        self.rec = _MockRecords()
        self.kernel = _MockKernel(session)
        self.tools = [{"type": "function", "function": {"name": "python"}}]
        self.deadline = 1e18
        self.turns = 0
        self.cells = 0
        self.robot_calls: dict[str, int] = {}
        self.tokens = {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0}
        self.turn_pictures: list[Any] = []
        self.finish: dict[str, Any] | None = None
        self.end: str | None = None
        self.errors: list[str] = []
        self._counted: int | None = None
        self._counted_upto = 0
        self.orig_answer_calls: list[str] = []

    def _agent_seconds(self) -> float:
        return 0.1

    def _compaction_due(self) -> bool:
        return False

    def _can_compact(self) -> bool:
        return False

    def _compact(self, reason: str) -> bool:
        return False

    def _normalise(self, call: dict[str, Any], idx: int) -> dict[str, Any]:
        return {
            "id": call.get("id") or f"call_{idx}",
            "type": "function",
            "function": dict(call.get("function") or {}),
        }

    def _count(self, reply: Any) -> None:
        self._counted = 100

    def _over_text(self) -> str:
        return "episode over"

    def _setup(self) -> None:
        self.conv.messages.append(
            {
                "role": "system",
                "content": (
                    "Coordinate frame: world +x forward.\n"
                    "Long filler prose " + ("word " * 50)
                ),
            }
        )
        self.conv.messages.append(
            {
                "role": "user",
                "content": [{"type": "text", "text": "Task card start_agentview"}],
            }
        )

    def _loop(self) -> None:
        raise NotImplementedError("Expected FlashCUAHexaShellAdapter to wrap _loop")

    def _answer(self, call: dict[str, Any]) -> str:
        name = (call.get("function") or {}).get("name")
        if name == "finish":
            args = json.loads((call["function"].get("arguments") or "{}"))
            self.finish = args
            return "finished"
        self.orig_answer_calls.append(call.get("id", ""))
        args = json.loads((call["function"].get("arguments") or "{}"))
        res = self.kernel.run(args.get("code", ""))
        self.cells += 1
        return res.output

    def _attach(self, kind: str, image: np.ndarray, caption: str) -> None:
        self.conv._count += 1
        pic = _MockPicture(self.conv._count, caption, b"\xff\xd8\xff\xd9", kind=kind)
        self.conv.pictures[pic.number] = pic
        self.turn_pictures.append(pic)

    def _wrap_up(self) -> None:
        self.rec.write_json(
            "result.json",
            {
                "task": "mock_task",
                "seed": 0,
                "success": bool(self.finish and self.finish.get("success")),
                "seconds": 1.2,
                "turns": self.turns,
                "tokens": self.tokens,
            },
        )


def _sse_tool_chunk(call_id: str, name: str, arg_delta: str, idx: int = 0) -> dict[str, Any]:
    return {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": idx,
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": arg_delta},
                        }
                    ]
                }
            }
        ]
    }


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


def test_single_execution_guarantee_and_telemetry_output() -> None:
    # Default A7 (`raw_flashcua_no_tools=False`): passes `ep.tools` and runs `«...»` inside `python(code)`.
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    assert cfg.raw_flashcua_no_tools is False
    session = _MockSession()

    def script(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                _sse_tool_chunk("call_t1", "python", '{"code": "«find!\\"agentview\\",\\"mug\\"»\\n'),
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '«goto!0.1,0.2,0.3»\\n"}'}}]}}]},
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 120, "completion_tokens": 15}},
            ]
        return [
            _sse_tool_chunk("call_finish", "finish", json.dumps({"success": True})),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 140, "completion_tokens": 8}},
        ]

    gw = _MockGateway(script)
    ep = _MockEpisode(session, gw)

    with install_harness_hooks(cfg, ablation_id="A7", episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        ep._loop()
        # Simulate R2 observation attach after turn 1.
        ep._attach("agentview", session.frames()["agentview"], "agentview")
        ep._attach("wrist", session.frames()["wrist"], "wrist")
        ep._wrap_up()

    assert gw.captured_bodies[0]["tools"] == ep.tools
    assert "call_t1" not in ep.orig_answer_calls
    assert any("_fc_tmp_" in s for s in ep.kernel.run_history)
    assert any("robot.goto((0.1, 0.2, 0.3))" in s for s in ep.kernel.run_history)

    assert ep.end == "finish"
    assert ep.finish == {"success": True}
    assert ep.turns == 2
    assert ep.cells == 1
    assert ep.robot_calls["find"] == 1
    assert ep.robot_calls["goto"] == 1
    assert ep.tokens["prompt"] == 260
    assert ep.tokens["completion"] == 23
    assert len(ep.rec.cells) == 1
    assert ep.rec.cells[0][2]["streamed"] is True

    # Telemetry persisted alongside result.json.
    assert "flashcua_telemetry.json" in ep.rec.jsons
    telem = ep.rec.jsons["flashcua_telemetry.json"]
    assert telem["ablation_id"] == "A7"
    assert telem["r2_mode"] == "homography_delta"
    assert telem["dsl_expanded"] >= 2
    assert telem["r2_static_wire_bytes"] > 0
    assert telem["r2_moving_wire_bytes"] > 0
    assert telem["r2_wire_bytes"] == telem["r2_static_wire_bytes"] + telem["r2_moving_wire_bytes"]


def test_session_dispatch_preencode_hook_populates_cache_and_schedules_compressor() -> None:
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    session = _MockSession()
    gw = _MockGateway(lambda t, b: [])
    ep = _MockEpisode(session, gw)

    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id="A7")
    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        state = ep._flashcua_state
        assert state.preencode_cache is not None

        # Dispatching `goto` / `both` / `arc` / `look` triggers pre-encode & idle compressor.
        for op in ("goto", "both", "arc", "look"):
            session.dispatch(op, (), {})

        # Wait for scheduled idle compaction and async preencode workers to finish.
        if state.compressor is not None:
            state.compressor.await_if_running(timeout=5.0)
        with state.lock:
            pre_futs = list(getattr(state, "pending_preencode_futures", ()) or ())
        for pf in pre_futs:
            pf.result(timeout=5.0)

        telem = state.preencode_cache.telemetry()
        assert telem["preencodes"] >= 2  # agentview + wrist populated before Gateway.ask
        ep._wrap_up()


def test_adaptive_retry_escalation_and_revert() -> None:
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2", thinking_mode="adaptive_turn1")
    session = _MockSession()

    def script(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            # Turn 1: produces no tool call -> triggers nudge + escalation to `low` for turn 2.
            return [
                {"choices": [{"delta": {"content": "hmm thinking"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 50, "completion_tokens": 5}},
            ]
        if turn == 2:
            # Turn 2 (escalated): executes a failing kernel call -> stays escalated for turn 3.
            return [
                _sse_tool_chunk("c2", "python", json.dumps({"code": "robot.goto([9,9,9])\n"})),
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 60, "completion_tokens": 5}},
            ]
        if turn == 3:
            # Turn 3 (escalated): executes cleanly -> reverts back to off for turn 4.
            return [
                _sse_tool_chunk("c3", "python", json.dumps({"code": "robot.find('agentview', 'cup')\n"})),
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 70, "completion_tokens": 5}},
            ]
        return [
            _sse_tool_chunk("c4", "finish", json.dumps({"success": True})),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 80, "completion_tokens": 5}},
        ]

    gw = _MockGateway(script)
    ep = _MockEpisode(session, gw)

    original_run = ep.kernel.run

    def fail_on_goto(code: str) -> _MockKernelResult:
        if "9,9,9" in code:
            return _MockKernelResult(output="NotExecuted: out of workspace", error="NotExecuted", calls=[{"name": "goto"}])
        return original_run(code)

    ep.kernel.run = fail_on_goto  # type: ignore[method-assign]

    with install_harness_hooks(cfg, ablation_id="A7", episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    assert len(gw.captured_bodies) == 4
    # Turn 1: adaptive_turn1 -> enable_thinking=True, effort='low'
    assert gw.captured_bodies[0]["chat_template_kwargs"] == {"enable_thinking": True, "preserve_thinking": True}
    assert gw.captured_bodies[0]["reasoning_effort"] == "low"
    # Turn 2: escalated from no_tool_call -> enable_thinking=True, effort='low'
    assert gw.captured_bodies[1]["chat_template_kwargs"] == {"enable_thinking": True, "preserve_thinking": True}
    assert gw.captured_bodies[1]["reasoning_effort"] == "low"
    # Turn 3: escalated from NotExecuted -> enable_thinking=True, effort='low'
    assert gw.captured_bodies[2]["chat_template_kwargs"] == {"enable_thinking": True, "preserve_thinking": True}
    assert gw.captured_bodies[2]["reasoning_effort"] == "low"
    # Turn 4: clean turn 3 reverted -> enable_thinking=False, no reasoning_effort
    assert gw.captured_bodies[3]["chat_template_kwargs"] == {"enable_thinking": False, "preserve_thinking": True}
    assert "reasoning_effort" not in gw.captured_bodies[3]

    telem = ep.rec.jsons["flashcua_telemetry.json"]
    assert telem["adaptive_escalations"] == 2


# ---------------------------------------------------------------------------
# Static code hygiene test across flashcua_rua/ and scripts/
# ---------------------------------------------------------------------------


def test_static_hygiene_zero_legacy_async_dev_shm_writes_or_a800_refs() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    py_files = sorted((repo_root / "flashcua_rua").rglob("*.py"))
    sh_files = sorted((repo_root / "scripts").glob("*.sh")) + sorted((repo_root / "scripts").glob("*.py"))
    all_files = py_files + sh_files
    assert len(all_files) >= 10

    forbidden_symbols = {
        "async_rtc",
        "decision2",
        "cag_engine",
        "ContinuousS2Scheduler",
        "ContinuousS1Consumer",
    }
    a800_patterns = [
        re.compile(r"kml-a800", re.IGNORECASE),
        re.compile(r"yuran-a800", re.IGNORECASE),
        re.compile(r"dyf-a800", re.IGNORECASE),
        re.compile(r"\b500021524\b"),
        re.compile(r"\b500021924\b"),
        re.compile(r"10\.82\.120\.39"),
        re.compile(r"10\.82\.122\.27"),
        re.compile(r"10\.82\.121\.160"),
    ]
    dev_shm_write_patterns = [
        re.compile(r"""(?:open|Path|mkdir|write_text|write_bytes|NamedTemporaryFile|mkdtemp)\([^)]*['"]/dev/shm"""),
        re.compile(r""">\s*/dev/shm/"""),
        re.compile(r"""\b(?:mkdir|cp|mv|touch|tee)\b[^#\n]*/dev/shm"""),
    ]
    constructed_shm_patterns = [
        re.compile(r"""['"]/dev/['"]\s*\+\s*['"]shm"""),
        re.compile(r"""Path\(\s*['"]/dev['"]\s*\)\s*/\s*['"]shm['"]"""),
        re.compile(r"""os\.path\.join\(\s*['"]/dev['"]\s*,\s*['"]shm['"]"""),
    ]
    shm_guard_allowlist = {"eval_runner.py", "shm_isolation.py", "summarize.py", "serve_fast_vllm.sh", "run_prelaunch_review.sh"}

    for fpath in all_files:
        text = fpath.read_text(encoding="utf-8")

        for pat in a800_patterns:
            assert not pat.search(text), f"Forbidden A800 reference {pat.pattern!r} found in {fpath}"

        for pat in dev_shm_write_patterns:
            assert not pat.search(text), f"Forbidden /dev/shm write {pat.pattern!r} found in {fpath}"

        if fpath.name not in shm_guard_allowlist:
            for pat in constructed_shm_patterns:
                assert not pat.search(text), f"Forbidden constructed /dev/shm path {pat.pattern!r} found in {fpath}"

        if fpath.suffix == ".py":
            tree = ast.parse(text, filename=str(fpath))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for sym in forbidden_symbols:
                            assert sym not in alias.name, f"Forbidden import {alias.name} in {fpath}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for sym in forbidden_symbols:
                        assert sym not in mod, f"Forbidden import from {mod} in {fpath}"
                        for alias in node.names:
                            assert sym != alias.name, f"Forbidden import symbol {alias.name} in {fpath}"
                elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    assert node.name not in forbidden_symbols, f"Forbidden definition {node.name} in {fpath}"
        else:
            # Shell files must not invoke or import legacy modules.
            for sym in forbidden_symbols:
                assert sym not in text, f"Forbidden legacy symbol {sym} in {fpath}"


def test_a0_serial_unmodified_upstream_baseline_isolation() -> None:
    cfg = HarnessConfig.from_ablation_id("A0_serial", bench="liberopro2")
    assert cfg.use_upstream_baseline is True
    session = _MockSession()
    gw = _MockGateway(lambda t, b: [])

    class _BaselineEpisode(_MockEpisode):
        def __init__(self, sess: _MockSession, gateway: _MockGateway) -> None:
            super().__init__(sess, gateway)
            self.orig_loop_called = False

        def _loop(self) -> None:
            self.orig_loop_called = True
            self.turns = 1
            self.end = "finish"

    ep = _BaselineEpisode(session, gw)
    with install_harness_hooks(cfg, ablation_id="A0_serial", episode_cls=_BaselineEpisode, gateway_cls=_MockGateway):
        ep._setup()
        # System prompt must NOT be compacted under A0_serial.
        assert "Long filler prose" in ep.conv.messages[0]["content"]
        # Gateway.body must NOT be altered with chat_template_kwargs / max_tokens overrides.
        raw_body = gw.body(ep.conv.messages, ep.tools)
        assert "chat_template_kwargs" not in raw_body
        assert "max_tokens" not in raw_body
        # _loop() delegates directly to upstream orig_loop.
        ep._loop()
        assert ep.orig_loop_called is True
        # _answer() delegates directly to upstream orig_answer.
        out = ep._answer({"id": "c0", "function": {"name": "python", "arguments": json.dumps({"code": "robot.find('agentview', 'cup')"})}})
        assert out == "found"
        assert ep.orig_answer_calls == ["c0"]
        ep._wrap_up()


def test_late_call_id_single_execution_skips_reexec_in_answer() -> None:
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    session = _MockSession()

    def script(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                # First delta omits `id`; second delta supplies late real id.
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "type": "function",
                                        "function": {"name": "python", "arguments": '{"code": "robot.find(\'agentview\', \'mug\')\\n'},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "late_call_id_42",
                                        "function": {"arguments": 'robot.goto([0.1, 0.2, 0.3])\\n"}'},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 50, "completion_tokens": 10}},
            ]
        return [
            _sse_tool_chunk("finish_1", "finish", json.dumps({"success": True})),
            {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 60, "completion_tokens": 5}},
        ]

    gw = _MockGateway(script)
    ep = _MockEpisode(session, gw)

    with install_harness_hooks(cfg, ablation_id="A7", episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    assert "late_call_id_42" not in ep.orig_answer_calls
    assert ep.orig_answer_calls == []
    assert len(ep.kernel.run_history) == 2
    assert ep.cells == 1


def test_session_dispatch_restored_on_wrap_up_and_uninstall() -> None:
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    session_1 = _MockSession()
    orig_dispatch_1 = session_1.dispatch
    gw = _MockGateway(lambda t, b: [])
    ep_1 = _MockEpisode(session_1, gw)

    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id="A7")
    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep_1._setup()
        assert session_1.dispatch is not orig_dispatch_1
        ep_1._wrap_up()
        # _wrap_up restores session_1.dispatch immediately.
        assert session_1.dispatch == orig_dispatch_1

        # Second episode whose _wrap_up was not called still gets cleaned up on adapter.uninstall().
        session_2 = _MockSession()
        orig_dispatch_2 = session_2.dispatch
        ep_2 = _MockEpisode(session_2, gw)
        ep_2._setup()
        assert session_2.dispatch is not orig_dispatch_2

    assert session_2.dispatch == orig_dispatch_2


def test_truncated_tool_call_keeps_moved_in_consumed_ids_without_not_executed() -> None:
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    session = _MockSession()

    def script(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                _sse_tool_chunk(
                    "call_trunc",
                    "python",
                    '{"code": "«find!\\"agentview\\",\\"cup\\"»\\npartial_call(',
                ),
            ]
        return [
            _sse_tool_chunk("call_fin", "finish", json.dumps({"success": True})),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 50, "completion_tokens": 5}},
        ]

    gw = _MockGateway(script)
    ep = _MockEpisode(session, gw)

    with install_harness_hooks(cfg, ablation_id="A7", episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    assert "call_trunc" not in ep.orig_answer_calls
    assert "find" in session.dispatch_log
    tool_msgs = [m["content"] for m in ep.conv.messages if m.get("role") == "tool" and m.get("tool_call_id") == "call_trunc"]
    assert len(tool_msgs) == 1
    assert "Not executed" not in tool_msgs[0]


def test_non_streaming_malformed_raw_ril_triggers_tool_error_and_escalation() -> None:
    # A3: stream_exec=False, enable_ril_dsl=True, adaptive_turn1, dual_arm=True
    cfg = HarnessConfig.from_ablation_id("A3", bench="robodojo")
    session = _MockSession()

    class _NonStreamGateway(_MockGateway):
        def ask(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]],
            *,
            deadline: float,
            stop: Any = None,
            tool_choice: str = "auto",
        ) -> _MockReply:
            self._turn += 1
            body = self.body(messages, tools)
            self.captured_bodies.append(body)
            if self._turn == 1:
                # Valid turn 1 so turn 2 drops thinking to off.
                return _MockReply(
                    calls=[{"id": "c1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": "robot.find('agentview', 'cup')"})}}]
                )
            if self._turn == 2:
                # Turn 2: malformed raw FlashCUA (dual_arm=True missing arm in «goto!...») with no tool call.
                return _MockReply(text="«goto![0.1, 0.2, 0.3]»", calls=[])
            return _MockReply(
                calls=[{"id": "c3", "type": "function", "function": {"name": "finish", "arguments": json.dumps({"success": True})}}]
            )

    gw = _NonStreamGateway(lambda t, b: [])
    ep = _MockEpisode(session, gw)

    with install_harness_hooks(cfg, ablation_id="A3", episode_cls=_MockEpisode, gateway_cls=_NonStreamGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    assert ep.end == "finish"
    assert len(gw.captured_bodies) == 3
    # Turn 2 had thinking off -> malformed FlashCUA compiled error fed as user obs & escalated Turn 3.
    assert gw.captured_bodies[1]["chat_template_kwargs"]["enable_thinking"] is False
    assert gw.captured_bodies[2]["chat_template_kwargs"]["enable_thinking"] is True
    assert gw.captured_bodies[2]["reasoning_effort"] == "low"
    user_obs_msgs = [m["content"] for m in ep.conv.messages if m.get("role") == "user" and isinstance(m.get("content"), str)]
    assert any("RIL compile error" in msg for msg in user_obs_msgs)
    assert ep.rec.jsons["flashcua_telemetry.json"]["adaptive_escalations"] >= 1


def test_truncated_tool_calls_sanitized_to_valid_json_and_unexecuted_dropped() -> None:
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    session = _MockSession()

    def script(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                # Call 0: executed `«find!...»` followed by truncated tail `partial(`
                _sse_tool_chunk(
                    "c_exec_trunc",
                    "python",
                    '{"code": "«find!\\"agentview\\",\\"mug\\"»\\npartial(',
                    idx=0,
                ),
                # Call 1: unexecuted partial call after truncation
                _sse_tool_chunk(
                    "c_unexec_trunc",
                    "python",
                    '{"code": "never_ran(',
                    idx=1,
                ),
            ]
        return [
            _sse_tool_chunk("c_fin", "finish", json.dumps({"success": True})),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 50, "completion_tokens": 5}},
        ]

    gw = _MockGateway(script)
    ep = _MockEpisode(session, gw)

    with install_harness_hooks(cfg, ablation_id="A7", episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    assistant_msgs = [m for m in ep.conv.messages if m.get("role") == "assistant"]
    t1_calls = assistant_msgs[0]["tool_calls"]
    assert [c["id"] for c in t1_calls] == ["c_exec_trunc"]
    parsed_args = json.loads(t1_calls[0]["function"]["arguments"])
    assert '«find!"agentview","mug"»' in parsed_args["code"]


def test_cumulative_ril_compilation_zero_replay_after_semicolon_line() -> None:
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    session = _MockSession()

    def script(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                _sse_tool_chunk("c1", "python", '{"code": "x = 1; robot.goto([0.1, 0.2, 0.3])\\n'),
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'r = «grip!0.0»\\n«goto![0.4, 0.5, 0.6]»\\n"}'}}]}}]},
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 50, "completion_tokens": 10}},
            ]
        return [
            _sse_tool_chunk("c_fin", "finish", json.dumps({"success": True})),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 60, "completion_tokens": 5}},
        ]

    gw = _MockGateway(script)
    ep = _MockEpisode(session, gw)

    with install_harness_hooks(cfg, ablation_id="A7", episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    goto_first_runs = [s for s in ep.kernel.run_history if "[0.1, 0.2, 0.3]" in s]
    assert len(goto_first_runs) == 1
    assert any('getattr(r, "holding", False)' in s for s in ep.kernel.run_history)


@pytest.mark.parametrize("history_reasoning", [True, False])
def test_streaming_loop_forwards_reasoning_only_when_history_reasoning_enabled(
    history_reasoning: bool,
) -> None:
    cfg = HarnessConfig.from_ablation_id(
        "A7", bench="liberopro2", history_reasoning=history_reasoning
    )
    session = _MockSession()

    def script(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                {"choices": [{"delta": {"reasoning_content": "thought chunk"}}]},
                _sse_tool_chunk("c1", "python", json.dumps({"code": "robot.find('agentview', 'cup')\n"})),
                {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 50, "completion_tokens": 10}},
            ]
        return [
            _sse_tool_chunk("c_fin", "finish", json.dumps({"success": True})),
            {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 60, "completion_tokens": 5}},
        ]

    gw = _MockGateway(script)
    ep = _MockEpisode(session, gw)

    with install_harness_hooks(cfg, ablation_id="A7", episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    assistant_msgs = [m for m in ep.conv.messages if m.get("role") == "assistant"]
    if history_reasoning:
        assert assistant_msgs[0].get("reasoning_content") == "thought chunk"
    else:
        assert assistant_msgs[0].get("reasoning_content") is None


def test_r2_latest8_retention_selective_commit_and_evicted_cams_cache_invalidation() -> None:
    cfg = HarnessConfig.from_ablation_id(
        "A7", bench="liberopro2", r2_mode="foveated_roi", images_max=6, images_low=4
    )
    session = _MockSession()
    gw = _MockGateway(lambda t, b: [])
    ep = _MockEpisode(session, gw)

    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id="A7")
    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        state = ep._flashcua_state
        assert state.preencode_cache is not None

        # Attach 5 foveated cameras (10 views) + 1 trailing non-R2 view -> 11 views total (> 8 cap).
        # Latest-8 retains views [3..10]:
        # - "agentview" (views 0..1): completely dropped
        # - "cam1" (views 2..3): only 1 of 2 views retained (partial -> must NOT commit!)
        # - "cam2", "cam3", "wrist" (views 4..9): fully retained -> committed!
        img_a = np.full((128, 128, 3), 20, dtype=np.uint8)
        img_b = np.full((128, 128, 3), 50, dtype=np.uint8)
        img_w = np.full((128, 128, 3), 90, dtype=np.uint8)
        ep._attach("agentview", img_a, "agentview")
        ep._attach("cam1", img_b, "cam1")
        ep._attach("cam2", img_b, "cam2")
        ep._attach("cam3", img_b, "cam3")
        ep._attach("wrist", img_w, "wrist")
        ep.turn_pictures.append(_MockPicture(999, "trailing_extra", b"\xff\xd8\xff\xd9"))
        adapter._flush_turn_r2_commits(ep, state)

        assert len(ep.turn_pictures) == 8
        # Retained latest views include "wrist", NOT dropped "agentview".
        assert any("wrist" in p.caption for p in ep.turn_pictures)
        assert not any("agentview" in p.caption for p in ep.turn_pictures)
        # Partially-kept "cam1" (1 of 2 views) regenerates into complete keyframe (P1-08) and commits prev_frame!
        assert any("cam1" in p.caption for p in ep.turn_pictures)
        assert state.preencode_cache.get_prev_frame("agentview") is None
        assert state.preencode_cache.get_prev_frame("cam1") is not None
        assert state.preencode_cache.get_prev_frame("wrist") is not None

        # Real background compaction evicting "wrist" keyframe invalidates PreEncodeCache for "wrist".
        ep.conv.messages.extend(
            [
                {
                    "role": "user",
                    "turn": 1,
                    "content": [
                        {"type": "text", "text": "wrist [keyframe]"},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}, "cam": "wrist"},
                        {"type": "text", "text": "agentview [keyframe]"},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}, "cam": "agentview"},
                    ],
                },
                {
                    "role": "user",
                    "turn": 2,
                    "content": [
                        {"type": "text", "text": "agentview [keyframe]"},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}, "cam": "agentview"},
                        {"type": "text", "text": "cam2 [keyframe]"},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}, "cam": "cam2"},
                    ],
                },
                {
                    "role": "user",
                    "turn": 3,
                    "content": [
                        {"type": "text", "text": "cam3 [keyframe]"},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}, "cam": "cam3"},
                        {"type": "text", "text": "cam4 [keyframe]"},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}, "cam": "cam4"},
                        {"type": "text", "text": "cam5 [keyframe]"},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}, "cam": "cam5"},
                    ],
                },
            ]
        )
        # Keep images_low=1 so Pass 2 evicts "wrist" keyframe and invalidates cache.
        state.compressor.cfg.images_max = 4
        state.compressor.cfg.images_low = 1
        state.compressor.keep_latest_images = 1
        state.compressor.schedule_idle_compact(ep.conv.messages, current_turn=3, r2_mode="foveated_roi")
        adapter._sync_idle_compaction(ep, state)
        assert state.preencode_cache.get_prev_frame("wrist") is None
        ep._wrap_up()


def test_round15_align32_false_trim_invalidation_partial_aborts_full_tel_and_temp_names() -> None:
    # 1. PreEncodeCache.align_32 is True (Qwen3.5-VL 32-px alignment) & full-mode telemetry defers to latest-8.
    cfg_full = HarnessConfig.from_ablation_id("A6", bench="liberopro2", r2_mode="full")
    session = _MockSession()
    gw = _MockGateway(lambda t, b: [])
    ep = _MockEpisode(session, gw)

    adapter = FlashCUAHexaShellAdapter(cfg_full, ablation_id="A6")
    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        state = ep._flashcua_state
        assert state.preencode_cache is not None
        assert state.preencode_cache.align_32 is True
        assert getattr(state.preencode_cache, "preserve_coords", True) is True

        # Attach 10 full-mode images -> latest-8 retention drops first 2; telemetry counts only 8 retained!
        img_720 = np.full((720, 1280, 3), 60, dtype=np.uint8)
        for i in range(10):
            ep._attach(f"cam_{i}", img_720, f"cam_{i}")
        assert state.telemetry.r2_wire_bytes == 0  # deferred until flush
        adapter._flush_turn_r2_commits(ep, state)
        assert len(ep.turn_pictures) == 8
        assert state.telemetry.r2_jpeg_payload_bytes == sum(len(p.data) for p in ep.turn_pictures)
        assert state.telemetry.r2_wire_bytes == sum(p.wire_size for p in ep.turn_pictures)
        expected_tok_720 = ((720 + 31) // 32) * ((1280 + 31) // 32)
        assert state.telemetry.r2_visual_tokens_est == 8 * expected_tok_720
        ep._wrap_up()

    # 2. ep.conv.trim() inside _loop() invalidates dropped cameras in PreEncodeCache.
    cfg_trim = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    sess_trim = _MockSession()
    gw_trim = _MockGateway(
        lambda t, b: [
            _sse_tool_chunk("c_fin_trim", "finish", json.dumps({"success": True})),
            {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 20, "completion_tokens": 5}},
        ]
    )
    ep_trim = _MockEpisode(sess_trim, gw_trim)
    with install_harness_hooks(cfg_trim, ablation_id="A7", episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep_trim._setup()
        st_trim = ep_trim._flashcua_state
        st_trim.preencode_cache.commit_delivered("wrist", img_720)
        ep_trim.conv.pictures[42] = _MockPicture(42, "wrist", b"\xff\xd8\xff\xd9", kind="wrist")
        ep_trim.conv.trim = lambda: [42]  # type: ignore[method-assign]
        ep_trim._loop()
        assert st_trim.preencode_cache.get_prev_frame("wrist") is None
        ep_trim._wrap_up()

    # 3. All early abort reasons (sse_error_envelope, malformed_sse_json) emit partial-execution notice.
    for abort_chunk in (
        {"error": {"message": "upstream overloaded"}},
        "data: {bad_json\n",
    ):
        cfg_s = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
        sess_s = _MockSession()

        def script_err(turn: int, body: dict[str, Any], ac: Any = abort_chunk) -> list[Any]:
            if turn == 1:
                return [
                    _sse_tool_chunk("c_part", "python", '{"code": "«find!\\"agentview\\",\\"mug\\"»\\n'),
                    ac,
                ]
            return [
                _sse_tool_chunk("c_fin", "finish", json.dumps({"success": True})),
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 20, "completion_tokens": 5}},
            ]

        gw_s = _MockGateway(script_err)
        ep_s = _MockEpisode(sess_s, gw_s)
        with install_harness_hooks(cfg_s, ablation_id="A7", episode_cls=_MockEpisode, gateway_cls=_MockGateway):
            ep_s._setup()
            ep_s._loop()
            ep_s._wrap_up()
        tool_msgs = [m["content"] for m in ep_s.conv.messages if m.get("role") == "tool" and m.get("tool_call_id") == "c_part"]
        assert len(tool_msgs) == 1
        assert "[partial execution" in tool_msgs[0]
        assert "[aborted:" in tool_msgs[0]

    # 4. Streamed `«goto!...»\n_fc_tmp_0 = 3\n«goto!...»` avoids temp-name collision cleanly.
    cfg_t = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    sess_t = _MockSession()

    def script_tmp(turn: int, body: dict[str, Any]) -> list[Any]:
        if turn == 1:
            return [
                _sse_tool_chunk(
                    "c_tmp",
                    "python",
                    json.dumps({"code": "«goto![0.1, 0.2, 0.3]»\n_fc_tmp_0 = 3\n«goto![0.4, 0.5, 0.6]»\n"}),
                ),
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 30, "completion_tokens": 10}},
            ]
        return [
            _sse_tool_chunk("c_fin2", "finish", json.dumps({"success": True})),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 30, "completion_tokens": 5}},
        ]

    gw_t = _MockGateway(script_tmp)
    ep_t = _MockEpisode(sess_t, gw_t)
    with install_harness_hooks(cfg_t, ablation_id="A7", episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep_t._setup()
        ep_t._loop()
        ep_t._wrap_up()
    assert ep_t.end == "finish"
    assert len([s for s in ep_t.kernel.run_history if "robot.goto" in s]) == 2


def test_same_turn_a_b_a_does_not_skip_second_a_and_a0_serial_defers_telemetry() -> None:
    # 1. Same-turn A -> B -> A must not skip the second A while committing retained frame at turn end.
    cfg_r2 = HarnessConfig.from_ablation_id("A7", bench="liberopro2", r2_mode="homography_delta")
    sess_r2 = _MockSession()
    gw_r2 = _MockGateway(lambda t, b: [])
    ep_r2 = _MockEpisode(sess_r2, gw_r2)

    adapter_r2 = FlashCUAHexaShellAdapter(cfg_r2, ablation_id="A7")
    with adapter_r2.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep_r2._setup()
        st = ep_r2._flashcua_state
        frame_a = np.full((128, 128, 3), 30, dtype=np.uint8)
        frame_b = frame_a.copy()
        frame_b[20:60, 20:60] = 220

        # Deliver A initially.
        ep_r2._attach("agentview", frame_a, "agentview")
        adapter_r2._flush_turn_r2_commits(ep_r2, st)
        assert st.preencode_cache.get_prev_frame("agentview") is not None

        # Same turn: B followed by A -> second A differs from provisional B, so it must NOT be skipped!
        ep_r2.turn_pictures.clear()
        ep_r2._attach("agentview", frame_b, "agentview")
        before_second_a = len(ep_r2.turn_pictures)
        ep_r2._attach("agentview", frame_a, "agentview")
        assert len(ep_r2.turn_pictures) > before_second_a
        adapter_r2._flush_turn_r2_commits(ep_r2, st)
        assert np.array_equal(st.preencode_cache.get_prev_frame("agentview"), frame_a)
        ep_r2._wrap_up()

    # 2. A0_serial baseline telemetry defers until latest-8 retention.
    cfg_a0 = HarnessConfig.from_ablation_id("A0_serial", bench="liberopro2")
    sess_a0 = _MockSession()
    gw_a0 = _MockGateway(lambda t, b: [])
    ep_a0 = _MockEpisode(sess_a0, gw_a0)
    adapter_a0 = FlashCUAHexaShellAdapter(cfg_a0, ablation_id="A0_serial")
    with adapter_a0.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep_a0._setup()
        st_a0 = ep_a0._flashcua_state
        img_a0 = np.full((128, 128, 3), 70, dtype=np.uint8)
        for i in range(10):
            ep_a0._attach(f"cam_{i}", img_a0, f"cam_{i}")
        assert st_a0.telemetry.r2_wire_bytes == 0  # deferred until flush
        adapter_a0._append_turn_pictures(ep_a0, st_a0)
        assert st_a0.telemetry.r2_wire_bytes == sum(len(p.data) for p in ep_a0.turn_pictures[-8:])
        ep_a0._wrap_up()


def test_orphaned_delta_surviving_latest8_is_regenerated_as_keyframe() -> None:
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2", r2_mode="homography_delta")
    sess = _MockSession()
    gw = _MockGateway(lambda t, b: [])
    ep = _MockEpisode(sess, gw)

    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id="A7")
    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        st = ep._flashcua_state
        base_img = np.full((128, 128, 3), 40, dtype=np.uint8)
        changed_img = base_img.copy()
        changed_img[30:70, 30:70] = 200

        # 1. Attach provisional keyframe for `agentview` (1 view), then delta_roi for `agentview` (1 view),
        # followed by 7 padding views so latest-8 drops `agentview` keyframe while keeping `agentview` delta_roi!
        ep._attach("agentview", base_img, "agentview")
        ep._attach("agentview", changed_img, "agentview")
        for i in range(7):
            ep._attach(f"pad_{i}", base_img, f"pad_{i}")
        assert len(ep.turn_pictures) == 9
        # Before flush, the second `agentview` picture was a delta_roi crop.
        assert "delta_roi" in ep.turn_pictures[1].caption

        adapter._flush_turn_r2_commits(ep, st)
        assert len(ep.turn_pictures) == 8
        # The orphaned `agentview` delta_roi (at index 0 of turn_pictures after latest-8 slice)
        # must have been regenerated as a full `keyframe`!
        av_pics = [p for p in ep.turn_pictures if p.kind == "agentview"]
        assert len(av_pics) == 1
        assert "keyframe" in av_pics[0].caption
        assert st.telemetry.r2_mode_decisions.get("keyframe", 0) >= 1
        ep._wrap_up()


def test_two_python_tool_calls_in_one_turn_do_not_leak_ril_guard() -> None:
    cfg = HarnessConfig(
        bench="liberopro2",
        dual_arm=False,
        r2_mode="full",
        stream_exec=True,
        enable_ril_dsl=True,
    )
    sess = _MockSession()

    def turn_script(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                _sse_tool_chunk("call_p0", "python", '{"code": "r = «goto![0.1, 0.2, 0.3]»\\n"}', idx=0),
                _sse_tool_chunk("call_p1", "python", '{"code": "«goto![0.4, 0.5, 0.6]»\\n"}', idx=1),
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            ]
        return [
            _sse_tool_chunk("call_fin", "finish", '{"success": true, "summary": "done"}', idx=0),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]

    gw = _MockGateway(turn_script)
    ep = _MockEpisode(sess, gw)
    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id="A7")

    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    assert ep.finish == {"success": True, "summary": "done"}
    # Turn 1 emitted two separate python tool calls: call 0 (`r = robot.goto(...)`) and call 1 (`robot.goto([0.4, 0.5, 0.6])`).
    # Call 0's pending guard on `r` must NOT leak into call 1!
    assert len(ep.kernel.run_history) == 2
    assert "r = robot.goto([0.1, 0.2, 0.3])" in ep.kernel.run_history[0]
    assert "robot.goto([0.4, 0.5, 0.6])" in ep.kernel.run_history[1]
    assert "getattr(r" not in ep.kernel.run_history[1]
    assert "assert" not in ep.kernel.run_history[1]


@pytest.mark.parametrize("r2_mode", ["full", "homography_delta"])
def test_multi_statement_streamed_cell_captures_intermediate_frames_in_order(r2_mode: str) -> None:
    cfg = HarnessConfig(
        bench="liberopro2",
        dual_arm=False,
        r2_mode=r2_mode,
        stream_exec=True,
        enable_ril_dsl=False,
    )

    class _StepFrameSession(_MockSession):
        def frames(self) -> list[str]:
            # Return step-scoped frame only once per advance; empty tail on finalize.
            if self.step == 1 and not getattr(self, "_emitted_1", False):
                self._emitted_1 = True
                return ["frame_step_1"]
            if self.step == 2 and not getattr(self, "_emitted_2", False):
                self._emitted_2 = True
                return ["frame_step_2"]
            return []

    sess = _StepFrameSession()

    def turn_script(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                _sse_tool_chunk(
                    "call_multi",
                    "python",
                    '{"code": "robot.goto([0.1, 0.2, 0.3])\\nrobot.goto([0.4, 0.5, 0.6])\\n"}',
                    idx=0,
                ),
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            ]
        return [
            _sse_tool_chunk("call_fin", "finish", '{"success": true, "summary": "done"}', idx=0),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]

    gw = _MockGateway(turn_script)
    ep = _MockEpisode(sess, gw)
    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id="A5" if r2_mode == "full" else "A7")

    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    assert ep.finish == {"success": True, "summary": "done"}
    assert ep.rec.frame_dumps == [("cell001", ["frame_step_1", "frame_step_2"])]


def test_non_streaming_loop_stops_after_finish_without_executing_trailing_python() -> None:
    cfg = HarnessConfig(
        bench="liberopro2",
        dual_arm=False,
        r2_mode="full",
        stream_exec=False,
        enable_ril_dsl=True,
    )
    sess = _MockSession()

    class _NonStreamPostFinishGateway(_MockGateway):
        def ask(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]],
            *,
            deadline: float,
            stop: Any = None,
            tool_choice: str = "auto",
        ) -> _MockReply:
            self._turn += 1
            self.captured_bodies.append(self.body(messages, tools))
            return _MockReply(
                calls=[
                    {
                        "id": "call_fin_first",
                        "function": {"name": "finish", "arguments": '{"success": true, "summary": "done"}'},
                    },
                    {
                        "id": "call_trailing_py",
                        "function": {"name": "python", "arguments": '{"code": "robot.goto([0.9, 0.9, 0.9])\\n"}'},
                    },
                ]
            )

    gw = _NonStreamPostFinishGateway(lambda t, b: [])
    ep = _MockEpisode(sess, gw)
    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id="A3")

    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_NonStreamPostFinishGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    assert ep.finish == {"success": True, "summary": "done"}
    assert ep.kernel.run_history == []
    assert sess.dispatch_log == []
    trailing_msgs = [m for m in ep.conv.messages if m.get("tool_call_id") == "call_trailing_py"]
    assert len(trailing_msgs) == 1
    assert "not run: finish" in trailing_msgs[0]["content"].lower()


def test_truncated_stream_finish_blocks_trailing_python_and_missing_first_s_skips_ttft() -> None:
    # 1. Truncated streamed `finish` call at index=0 must block trailing `python` call at index=1.
    cfg_stream = HarnessConfig(
        bench="liberopro2",
        dual_arm=False,
        r2_mode="full",
        stream_exec=True,
        enable_ril_dsl=True,
    )
    sess1 = _MockSession()

    def turn_script_trunc_fin(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                _sse_tool_chunk("call_fin_bad", "finish", '{"success": true', idx=0),
                _sse_tool_chunk("call_trail", "python", '{"code": "robot.goto([0.9, 0.9, 0.9])\\n"}', idx=1),
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            ]
        return [
            _sse_tool_chunk("call_fin_ok", "finish", '{"success": true, "summary": "done"}', idx=0),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]

    ep1 = _MockEpisode(sess1, _MockGateway(turn_script_trunc_fin))
    adapter1 = FlashCUAHexaShellAdapter(cfg_stream, ablation_id="A5")
    with adapter1.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep1._setup()
        ep1._loop()
        ep1._wrap_up()

    assert ep1.finish == {"success": True, "summary": "done"}
    assert ep1.kernel.run_history == []
    assert sess1.dispatch_log == []

    # 2. Non-streaming gateway ask() with first_s=0.0 / None must NOT record req_dt as ttft_s.
    import time as _time

    cfg_nonstream = HarnessConfig(
        bench="liberopro2",
        dual_arm=False,
        r2_mode="full",
        stream_exec=False,
        enable_ril_dsl=True,
    )
    sess2 = _MockSession()

    class _NoFirstSGateway(_MockGateway):
        def ask(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]],
            *,
            deadline: float,
            stop: Any = None,
            tool_choice: str = "auto",
        ) -> _MockReply:
            self._turn += 1
            _time.sleep(0.03)
            self.captured_bodies.append(self.body(messages, tools))
            return _MockReply(
                first_s=0.0,
                calls=[
                    {
                        "id": "call_fin_ns",
                        "function": {"name": "finish", "arguments": '{"success": true, "summary": "done"}'},
                    }
                ],
            )

    ep2 = _MockEpisode(sess2, _NoFirstSGateway(lambda t, b: []))
    adapter2 = FlashCUAHexaShellAdapter(cfg_nonstream, ablation_id="A3")
    with adapter2.install(episode_cls=_MockEpisode, gateway_cls=_NoFirstSGateway):
        ep2._setup()
        ep2._loop()
        ep2._wrap_up()

    telem = ep2.rec.jsons["flashcua_telemetry.json"]
    assert telem["ttft_s"] == []


def test_stale_compaction_snapshot_after_prefix_mutation_does_not_overwrite_conv() -> None:
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2", images_max=4, images_low=2)
    sess = _MockSession()
    ep = _MockEpisode(sess, _MockGateway(lambda t, b: []))
    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id="A7")

    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        st = ep._flashcua_state
        # Populate a previous frame so invalidation is observable too.
        img = np.full((64, 64, 3), 50, dtype=np.uint8)
        st.preencode_cache.get_or_encode("agentview", img, camera_kind="static", step_id=0)
        st.prev_frames["agentview"] = img.copy()

        # Schedule idle compaction snapshot cleanly via _on_post_dispatch.
        adapter._on_post_dispatch(ep, st, "goto", tcp_delta=(0.01, 0.0))
        st.compressor.await_if_running(timeout=5.0) if False else None
        # Wait briefly until background compaction completes, without clearing pending_compact_snapshot yet.
        import time as _time
        fut = st.compressor._worker_future
        if fut is not None:
            fut.result(timeout=5.0)

        # Mutate the conversation prefix externally before _sync_idle_compaction reconciles.
        ep.conv.messages[0]["content"] = "EXTERNALLY_MUTATED_SYSTEM_PREFIX"
        adapter._sync_idle_compaction(ep, st)

        assert ep.conv.messages[0]["content"] == "EXTERNALLY_MUTATED_SYSTEM_PREFIX"
        assert st.prev_frames == {}
        assert st.preencode_cache.get_prev_frame("agentview") is None
        ep._wrap_up()


def test_truncated_unconsumed_python_call_at_index_zero_blocks_trailing_python_call() -> None:
    cfg = HarnessConfig(
        bench="liberopro2",
        dual_arm=False,
        r2_mode="full",
        stream_exec=True,
        enable_ril_dsl=False,
    )
    sess = _MockSession()

    def turn_script(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                # index=0: non-python barrier OR truncated unconsumed python call (missing closing quote & brace)
                _sse_tool_chunk("call_py0_trunc", "python", '{"code": "robot.goto([0.1, 0.2, 0.3])', idx=0),
                _sse_tool_chunk("call_py1_trail", "python", '{"code": "robot.goto([0.9, 0.9, 0.9])\\n"}', idx=1),
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            ]
        return [
            _sse_tool_chunk("call_fin", "finish", '{"success": true, "summary": "done"}', idx=0),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]

    ep = _MockEpisode(sess, _MockGateway(turn_script))
    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id="A5")
    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    assert ep.finish == {"success": True, "summary": "done"}
    assert ep.kernel.run_history == []
    assert sess.dispatch_log == []


def test_deferred_streaming_and_non_streaming_halt_trailing_calls_after_ril_guard_error() -> None:
    class _GuardFailKernel(_MockKernel):
        def run(self, code: str) -> _MockKernelResult:
            self.run_history.append(code)
            if "not holding" in code or "FlashCUA guard failed" in code:
                return _MockKernelResult(
                    output="RuntimeError: FlashCUA guard failed: r not holding",
                    error="RuntimeError: FlashCUA guard failed: r not holding",
                    calls=[{"name": "gripper"}],
                )
            return super().run(code)

    # 1. Deferred streaming: index=0 non-python (`look`) forces index=1 (FlashCUA guard fail) & index=2 (`robot.goto`)
    # into deferred `_answer`; index=1 error must halt index=2!
    cfg_stream = HarnessConfig(
        bench="liberopro2",
        dual_arm=False,
        r2_mode="full",
        stream_exec=True,
        enable_ril_dsl=True,
    )
    sess1 = _MockSession()

    def turn_script_deferred(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                _sse_tool_chunk("c0_look", "look", '{"cam": "agentview"}', idx=0),
                _sse_tool_chunk("c1_ril_fail", "python", '{"code": "r = «grip!0»\\n«goto![0.1, 0.2, 0.3]»\\n"}', idx=1),
                _sse_tool_chunk("c2_trail", "python", '{"code": "robot.goto([0.9, 0.9, 0.9])\\n"}', idx=2),
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            ]
        return [
            _sse_tool_chunk("c_fin", "finish", '{"success": true, "summary": "done"}', idx=0),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]

    ep1 = _MockEpisode(sess1, _MockGateway(turn_script_deferred))
    ep1.kernel = _GuardFailKernel(sess1)
    adapter1 = FlashCUAHexaShellAdapter(cfg_stream, ablation_id="A5")
    with adapter1.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep1._setup()
        ep1._loop()
        ep1._wrap_up()

    assert ep1.finish == {"success": True, "summary": "done"}
    non_empty_runs = [c for c in ep1.kernel.run_history if c.strip()]
    assert len(non_empty_runs) == 1
    assert "0.9" not in non_empty_runs[0]
    trail_msgs1 = [m for m in ep1.conv.messages if m.get("tool_call_id") == "c2_trail"]
    assert len(trail_msgs1) == 1 and "not run" in trail_msgs1[0]["content"].lower()

    # 2. Non-streaming (A3/A4): call 0 fails with RIL guard error -> trailing call 1 must be blocked.
    cfg_serial = HarnessConfig(
        bench="liberopro2",
        dual_arm=False,
        r2_mode="full",
        stream_exec=False,
        enable_ril_dsl=True,
    )
    sess2 = _MockSession()

    class _NonStreamErrGateway(_MockGateway):
        def ask(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]],
            *,
            deadline: float,
            stop: Any = None,
            tool_choice: str = "auto",
        ) -> _MockReply:
            self._turn += 1
            self.captured_bodies.append(self.body(messages, tools))
            if self._turn == 1:
                return _MockReply(
                    calls=[
                        {"id": "ns0_fail", "function": {"name": "python", "arguments": '{"code": "r = «grip!0»\\n«goto![0.1, 0.2, 0.3]»\\n"}'}},
                        {"id": "ns1_trail", "function": {"name": "python", "arguments": '{"code": "robot.goto([0.9, 0.9, 0.9])\\n"}'}},
                    ]
                )
            return _MockReply(
                calls=[
                    {"id": "ns_fin", "function": {"name": "finish", "arguments": '{"success": true, "summary": "done"}'}}
                ]
            )

    ep2 = _MockEpisode(sess2, _NonStreamErrGateway(lambda t, b: []))
    ep2.kernel = _GuardFailKernel(sess2)
    adapter2 = FlashCUAHexaShellAdapter(cfg_serial, ablation_id="A3")
    with adapter2.install(episode_cls=_MockEpisode, gateway_cls=_NonStreamErrGateway):
        ep2._setup()
        ep2._loop()
        ep2._wrap_up()

    assert ep2.finish == {"success": True, "summary": "done"}
    assert len(ep2.kernel.run_history) == 1
    assert "0.9" not in ep2.kernel.run_history[0]
    trail_msgs2 = [m for m in ep2.conv.messages if m.get("tool_call_id") == "ns1_trail"]
    assert len(trail_msgs2) == 1 and "not run" in trail_msgs2[0]["content"].lower()


def test_equal_length_content_mutation_invalidates_compaction_snapshot_and_no_unused_stream_pipeline() -> None:
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2", images_max=4, images_low=2)
    sess = _MockSession()
    ep = _MockEpisode(sess, _MockGateway(lambda t, b: []))
    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id="A7")

    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        st = ep._flashcua_state
        # [P2-2]: unused episode-level stream_pipeline attribute removed from runtime state.
        assert not hasattr(st, "stream_pipeline")

        orig_text = str(ep.conv.messages[0]["content"])
        # Schedule idle compaction snapshot cleanly.
        adapter._on_post_dispatch(ep, st, "goto", tcp_delta=(0.01, 0.0))
        fut = st.compressor._worker_future
        if fut is not None:
            fut.result(timeout=5.0)

        # [P1-2]: Equal-length mutation (same len, different content!) must still invalidate stale snapshot.
        mutated_same_len = ("X" * len(orig_text)) if orig_text != ("X" * len(orig_text)) else ("Y" * len(orig_text))
        assert len(mutated_same_len) == len(orig_text)
        ep.conv.messages[0]["content"] = mutated_same_len

        adapter._sync_idle_compaction(ep, st)
        assert ep.conv.messages[0]["content"] == mutated_same_len
        ep._wrap_up()


@pytest.mark.parametrize(
    "bad_args",
    [
        '{"command": "robot.look()\\n", "code": "pass"}',
        '{"command": "robot.look()"}',
        '{"": "a()"}',
        '{"code": "a()", "code": "b()"}',
    ],
)
def test_hexashell_hook_rejects_alias_and_mixed_python_tool_args_and_constructed_shm_probe(
    bad_args: str,
) -> None:
    from flashcua_rua.adapters.hexashell_hook import _extract_canonical_python_code

    with pytest.raises(ValueError):
        _extract_canonical_python_code(bad_args)

    cfg = HarnessConfig(
        bench="liberopro2",
        dual_arm=False,
        r2_mode="full",
        stream_exec=True,
        enable_ril_dsl=False,
    )
    sess = _MockSession()

    def turn_script(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                _sse_tool_chunk("c_bad_alias", "python", bad_args, idx=0),
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            ]
        return [
            _sse_tool_chunk("c_fin", "finish", '{"success": true, "summary": "done"}', idx=0),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]

    ep = _MockEpisode(sess, _MockGateway(turn_script))
    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id="A5")
    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    assert ep.finish == {"success": True, "summary": "done"}
    assert ep.kernel.run_history == []
    assert sess.dispatch_log == []

    # Verify constructed /dev/shm pattern detection catches synthetic evasion patterns.
    constructed_pats = [
        re.compile(r"""['"]/dev/['"]\s*\+\s*['"]shm"""),
        re.compile(r"""Path\(\s*['"]/dev['"]\s*\)\s*/\s*['"]shm['"]"""),
    ]
    assert any(p.search('open("/dev/" + "shm/x", "w")') for p in constructed_pats)
    assert any(p.search('Path("/dev") / "shm"') for p in constructed_pats)


def test_round35_hexashell_hook_duplicate_tool_call_id_aborts_without_running_second() -> None:
    cfg = HarnessConfig(
        bench="liberopro2",
        dual_arm=False,
        r2_mode="full",
        stream_exec=True,
        enable_ril_dsl=False,
    )
    sess = _MockSession()

    def turn_script(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                _sse_tool_chunk("dup_id", "python", '{"code": "robot.goto([0.1, 0.2, 0.3])\\n"}', idx=0),
                _sse_tool_chunk("dup_id", "python", '{"code": "robot.goto([0.9, 0.9, 0.9])\\n"}', idx=1),
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            ]
        return [
            _sse_tool_chunk("c_fin", "finish", '{"success": true, "summary": "done"}', idx=0),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]

    ep = _MockEpisode(sess, _MockGateway(turn_script))
    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id="A5")
    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    assert ep.finish == {"success": True, "summary": "done"}
    assert not any("0.9" in c for c in ep.kernel.run_history)


def test_round37_invalid_tool_args_structured_halt_and_append_only_compaction_accounting() -> None:
    # 1. [P1-5] Invalid python tool args return structured {"ok": False, "halt": "InvalidToolArgs", ...}
    # and halt trailing calls in the non-streaming loop.
    bad_structured = FlashCUAHexaShellAdapter._validate_python_call_structured(
        {"id": "c_bad", "function": {"name": "python", "arguments": '{"command": "robot.goto(x)"}'}},
        enable_ril_dsl=True,
        dual_arm=False,
    )
    assert bad_structured["ok"] is False
    assert bad_structured["halt"] == "InvalidToolArgs"

    cfg_ns = HarnessConfig(
        bench="liberopro2",
        dual_arm=False,
        r2_mode="full",
        stream_exec=False,
        enable_ril_dsl=False,
    )
    sess_ns = _MockSession()

    class _InvalidArgsThenTrailGateway(_MockGateway):
        def ask(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]],
            *,
            deadline: float,
            stop: Any = None,
            tool_choice: str = "auto",
        ) -> _MockReply:
            self._turn += 1
            self.captured_bodies.append(self.body(messages, tools))
            if self._turn == 1:
                return _MockReply(
                    calls=[
                        {"id": "c0_bad", "function": {"name": "python", "arguments": '{"": "robot.look()"}'}},
                        {"id": "c1_trail", "function": {"name": "python", "arguments": '{"code": "robot.goto([0.9, 0.9, 0.9])\\n"}'}},
                    ]
                )
            return _MockReply(
                calls=[{"id": "c_fin", "function": {"name": "finish", "arguments": '{"success": true}'}}]
            )

    ep_ns = _MockEpisode(sess_ns, _InvalidArgsThenTrailGateway(lambda t, b: []))
    adapter_ns = FlashCUAHexaShellAdapter(cfg_ns, ablation_id="A5")
    with adapter_ns.install(episode_cls=_MockEpisode, gateway_cls=_InvalidArgsThenTrailGateway):
        ep_ns._setup()
        ep_ns._loop()
        ep_ns._wrap_up()

    assert ep_ns.kernel.run_history == []
    assert sess_ns.dispatch_log == []
    trail_msg = [m["content"] for m in ep_ns.conv.messages if m.get("tool_call_id") == "c1_trail"]
    assert len(trail_msg) == 1 and "not run" in trail_msg[0].lower()

    # 2. [P1-6] `batched_only=True`: below `images_max=4` keeps prefix 100% append-only (`bytes_saved_est=0`);
    #    exceeding `images_max=4` triggers batched compaction (`saved_after_apply > 0`), while prefix mutation discards it.
    cfg_cmp = HarnessConfig.from_ablation_id("A7", bench="liberopro2", images_max=4, images_low=2)
    sess_cmp = _MockSession()
    ep_cmp = _MockEpisode(sess_cmp, _MockGateway(lambda t, b: []))
    adapter_cmp = FlashCUAHexaShellAdapter(cfg_cmp, ablation_id="A7")

    with adapter_cmp.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep_cmp._setup()
        st = ep_cmp._flashcua_state
        rng_cmp = np.random.default_rng(123)
        # First populate 3 distinct frames (<= images_max=4): batched_only=True keeps prefix untouched (0 bytes saved).
        for turn_i in range(3):
            ep_cmp.conv.assistant(f"turn {turn_i}", [], None, "long reasoning " * 20)
            frame_i = rng_cmp.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
            ep_cmp._attach("agentview", frame_i, f"obs_{turn_i}")
            ep_cmp.conv.user(f"obs {turn_i}:", list(ep_cmp.turn_pictures))
            ep_cmp.turn_pictures.clear()
        adapter_cmp._flush_turn_r2_commits(ep_cmp, st)

        adapter_cmp._on_post_dispatch(ep_cmp, st, "goto", tcp_delta=(0.01, 0.0))
        if st.compressor._worker_future is not None:
            st.compressor._worker_future.result(timeout=5.0)
        adapter_cmp._sync_idle_compaction(ep_cmp, st)
        assert st.telemetry.compaction_bytes_saved_est == 0

        # Now add 3 more distinct frames (total 6 > images_max=4) so batched compaction triggers.
        for turn_i in range(3, 6):
            ep_cmp.conv.assistant(f"turn {turn_i}", [], None, "long reasoning " * 20)
            frame_i = rng_cmp.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
            ep_cmp._attach("agentview", frame_i, f"obs_{turn_i}")
            ep_cmp.conv.user(f"obs {turn_i}:", list(ep_cmp.turn_pictures))
            ep_cmp.turn_pictures.clear()
        adapter_cmp._flush_turn_r2_commits(ep_cmp, st)

        adapter_cmp._on_post_dispatch(ep_cmp, st, "goto", tcp_delta=(0.01, 0.0))
        if st.compressor._worker_future is not None:
            st.compressor._worker_future.result(timeout=5.0)
        # Append-only tail message while prefix stays untouched.
        ep_cmp.conv.messages.append({"role": "user", "content": "appended_tail_ok"})
        adapter_cmp._sync_idle_compaction(ep_cmp, st)
        assert st.telemetry.compactions_applied == 2
        assert st.telemetry.compactions_discarded == 0
        saved_after_apply = st.telemetry.compaction_bytes_saved_est
        assert saved_after_apply > 0
        assert ep_cmp.conv.messages[-1]["content"] == "appended_tail_ok"

        # Now mutate prefix after scheduling -> compaction must be discarded without inflating bytes_saved_est.
        adapter_cmp._on_post_dispatch(ep_cmp, st, "goto", tcp_delta=(0.01, 0.0))
        if st.compressor._worker_future is not None:
            st.compressor._worker_future.result(timeout=5.0)
        ep_cmp.conv.messages[0]["content"] = "MUTATED_PREFIX"
        adapter_cmp._sync_idle_compaction(ep_cmp, st)
        assert st.telemetry.compactions_applied == 2
        assert st.telemetry.compactions_discarded == 1
        assert st.telemetry.compaction_bytes_saved_est == saved_after_apply
        ep_cmp._wrap_up()


def test_round38_wire_bytes_vs_jpeg_payload_r2_commit_propagation_and_trim_fallback_pic() -> None:
    from flashcua_rua.adapters.hexashell_hook import _FallbackPicture, _sync_conv_live_pictures

    # #10a: r2_wire_bytes (base64 data-URL size) > r2_jpeg_payload_bytes (raw JPEG bytes) and both are accurate.
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    sess = _MockSession()

    def script(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                _sse_tool_chunk("c1", "python", json.dumps({"code": "robot.goto([0.1, 0.2, 0.3])\n"})),
                {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 20, "completion_tokens": 5}},
            ]
        return [
            _sse_tool_chunk("c_fin", "finish", json.dumps({"success": True})),
            {"choices": [{"delta": {}}], "usage": {"prompt_tokens": 25, "completion_tokens": 5}},
        ]

    ep = _MockEpisode(session=sess, gateway=_MockGateway(script))
    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id="A7")
    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        ep._loop()
        ep._attach("agentview", sess.frames()["agentview"], "agentview")
        ep._attach("wrist", sess.frames()["wrist"], "wrist")
        ep._wrap_up()

    telem = ep.rec.jsons["flashcua_telemetry.json"]
    assert telem["r2_jpeg_payload_bytes"] > 0
    assert telem["r2_wire_bytes"] > telem["r2_jpeg_payload_bytes"]
    assert telem["r2_wire_bytes"] >= int(telem["r2_jpeg_payload_bytes"] * 4 // 3)

    # #10b: _invalidate_trimmed_cameras handles unhashable _FallbackPicture safely without TypeError.
    cfg_trim = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    sess_trim = _MockSession()
    ep_trim = _MockEpisode(session=sess_trim, gateway=_MockGateway(lambda t, b: []))
    adapter_trim = FlashCUAHexaShellAdapter(cfg_trim, ablation_id="A7")
    with adapter_trim.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep_trim._setup()
        st_trim = ep_trim._flashcua_state
        fb_pic = _FallbackPicture(1, "obs", b"\xff\xd8\xff\xd9", kind="wrist")
        ep_trim.conv.pictures[1] = fb_pic
        ep_trim.conv.user("obs", [fb_pic])
        _sync_conv_live_pictures(ep_trim.conv)
        st_trim.prev_frames["wrist"] = np.zeros((32, 32, 3), dtype=np.uint8)
        # Should NOT raise TypeError: unhashable type: '_FallbackPicture'
        adapter_trim._invalidate_trimmed_cameras(
            ep_trim.conv,
            st_trim,
            [fb_pic],
            before_pic_kinds={1: "wrist"},
            before_live_kinds={"wrist"},
        )
        assert "wrist" not in st_trim.prev_frames

    # #10c: wrapped_pictures_shown propagates exceptions from _flush_turn_r2_commits instead of swallowing.
    class _BrokenSession(_MockSession):
        def pictures_shown(self) -> None:
            return None

    ep_err = _MockEpisode(session=_BrokenSession(), gateway=_MockGateway(lambda t, b: []))
    adapter_err = FlashCUAHexaShellAdapter(cfg_trim, ablation_id="A7")
    with adapter_err.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep_err._setup()
        adapter_err.bind_episode(ep_err)
        st_err = ep_err._flashcua_state
        # Inject an invalid pending_r2_commits entry whose telemetry write raises during flush.
        st_err.pending_r2_commits.append(("agentview", np.zeros((16, 16, 3), dtype=np.uint8), None, []))
        orig_rec_r2 = st_err.telemetry.record_r2
        st_err.telemetry.record_r2 = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("commit flush error"))  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="commit flush error"):
                ep_err.session.pictures_shown()
        finally:
            st_err.telemetry.record_r2 = orig_rec_r2  # type: ignore[method-assign]


def test_round39_nonstream_multi_call_shares_cumulative_ril_compiler() -> None:
    import types

    cfg = HarnessConfig(
        bench="liberopro2",
        dual_arm=False,
        r2_mode="full",
        stream_exec=False,
        enable_ril_dsl=True,
    )
    sess = _MockSession()

    class _ExecRilKernel(_MockKernel):
        def __init__(self, session: _MockSession) -> None:
            super().__init__(session)
            self._robot = types.SimpleNamespace(
                gripper=lambda *a, **kw: types.SimpleNamespace(ok=True, holding=False),
                goto=lambda *a, **kw: (session.dispatch("goto", a, kw), types.SimpleNamespace(ok=True))[1],
            )
            self._ns: dict[str, Any] = {"robot": self._robot}

        def run(self, code: str) -> _MockKernelResult:
            self.run_history.append(code)
            try:
                exec(compile(code, "<nonstream_ril>", "exec"), self._ns)
                return _MockKernelResult(output="ok", calls=[])
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                return _MockKernelResult(output=msg, error=msg, calls=[])

    class _NonStreamGateway(_MockGateway):
        def ask(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]],
            *,
            deadline: float,
            stop: Any = None,
            tool_choice: str = "auto",
        ) -> _MockReply:
            self._turn += 1
            self.captured_bodies.append(self.body(messages, tools, tool_choice))
            if self._turn == 1:
                return _MockReply(
                    calls=[
                        {
                            "id": "c0",
                            "type": "function",
                            "function": {"name": "python", "arguments": '{"code": "r = «grip!0»\\n"}'},
                        },
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "python", "arguments": '{"code": "«goto![0.1, 0.2, 0.3]»\\n"}'},
                        },
                    ],
                    finish_reason="tool_calls",
                )
            return _MockReply(
                calls=[
                    {"id": "c_fin", "type": "function", "function": {"name": "finish", "arguments": '{"success": true}'}}
                ],
                finish_reason="tool_calls",
            )

    ep = _MockEpisode(sess, _NonStreamGateway(lambda t, b: []))
    ep.kernel = _ExecRilKernel(sess)
    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id="A5")
    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    assert "goto" not in sess.dispatch_log
    assert any(
        m.get("role") == "tool" and "FlashCUA guard failed" in str(m.get("content"))
        for m in ep.conv.messages
    )


def test_round40_skip_reference_dropped_by_latest8_regenerates_and_reasoning_sig_invalidates() -> None:
    # 1. [P1-08 & P1-09]: Identical subsequent image encoded as `skip` whose prior same-turn keyframe
    # is evicted by latest-8 retention regenerates into a keyframe cleanly!
    cfg = HarnessConfig.from_ablation_id(
        "A7", bench="liberopro2", r2_mode="homography_delta", images_max=6, images_low=4
    )
    sess = _MockSession()
    ep = _MockEpisode(sess, _MockGateway(lambda t, b: []))
    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id="A7")
    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        st = ep._flashcua_state
        img_same = np.full((96, 96, 3), 75, dtype=np.uint8)
        ep._attach("agentview", img_same, "agentview")
        # Pad 8 trailing non-R2 views so the initial `agentview` keyframe is evicted beyond latest-8.
        for pad_i in range(8):
            ep.turn_pictures.append(_MockPicture(200 + pad_i, f"pad_{pad_i}", b"\xff\xd8\xff\xd9", kind="other"))
        # Next observation of `agentview` is identical -> MotionTransport returns `skip` provisionally,
        # but latest-8 evicted its provisional keyframe, so flush MUST regenerate a keyframe!
        ep._attach("agentview", img_same, "agentview")
        adapter._flush_turn_r2_commits(ep, st)
        assert len(ep.turn_pictures) == 8
        assert any("agentview" in p.caption for p in ep.turn_pictures)
        assert st.preencode_cache.get_prev_frame("agentview") is not None

        # 2. [P1-10]: Mutating `reasoning_content` in snapshotted prefix invalidates idle compaction snapshot.
        ep.conv.messages = [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": "", "reasoning_content": "orig_thought"},
            {"role": "user", "content": [{"type": "text", "text": "obs"}]},
        ]
        adapter._on_post_dispatch(ep, st, "goto", tcp_delta=(0.01, 0.0))
        if st.compressor._worker_future is not None:
            st.compressor._worker_future.result(timeout=5.0)
        ep.conv.messages[1]["reasoning_content"] = "changed_thought"
        adapter._sync_idle_compaction(ep, st)
        assert ep.conv.messages[1]["reasoning_content"] == "changed_thought"
        ep._wrap_up()


def test_round41_p1_07_streamed_to_deferred_barrier_preserves_ril_guard() -> None:
    import types

    cfg = HarnessConfig(
        bench="liberopro2",
        dual_arm=False,
        r2_mode="full",
        stream_exec=True,
        enable_ril_dsl=True,
    )
    sess = _MockSession()

    class _BarrierRilKernel(_MockKernel):
        def __init__(self, session: _MockSession) -> None:
            super().__init__(session)
            self._robot = types.SimpleNamespace(
                gripper=lambda *a, **kw: types.SimpleNamespace(ok=True, holding=False),
                goto=lambda *a, **kw: (session.dispatch("goto", a, kw), types.SimpleNamespace(ok=True))[1],
            )
            self._ns: dict[str, Any] = {"robot": self._robot}

        def run(self, code: str) -> _MockKernelResult:
            self.run_history.append(code)
            try:
                exec(compile(code, "<barrier_ril>", "exec"), self._ns)
                return _MockKernelResult(output="ok", calls=[])
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                return _MockKernelResult(output=msg, error=msg, calls=[])

    def script(turn: int, _body: Any) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "c0",
                                        "type": "function",
                                        "function": {"name": "python", "arguments": '{"code": "r = «grip!0»\\n"}'},
                                    },
                                    {
                                        "index": 1,
                                        "id": "c1",
                                        "type": "function",
                                        "function": {"name": "inspect", "arguments": "{}"},
                                    },
                                    {
                                        "index": 2,
                                        "id": "c2",
                                        "type": "function",
                                        "function": {"name": "python", "arguments": '{"code": "«goto![0.1, 0.2, 0.3]»\\n"}'},
                                    },
                                ]
                            }
                        }
                    ]
                },
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 20, "completion_tokens": 10}},
            ]
        return [
            _sse_tool_chunk("c_fin", "finish", json.dumps({"success": True})),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 25, "completion_tokens": 5}},
        ]

    ep = _MockEpisode(sess, _MockGateway(script))
    ep.kernel = _BarrierRilKernel(sess)
    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id="A5")
    with adapter.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    assert "goto" not in sess.dispatch_log
    assert any(
        m.get("role") == "tool" and "FlashCUA guard failed" in str(m.get("content"))
        for m in ep.conv.messages
    )


def test_round42_p1_09_11_17_kernel_restart_rejected_finish_and_parent_frame_closure() -> None:
    # 1. [P1-09]: `restarted=True` in kernel.run() acts as a hard turn barrier & halts trailing statements.
    cfg_r = HarnessConfig(bench="liberopro2", dual_arm=False, r2_mode="full", stream_exec=True, enable_ril_dsl=True)
    sess_r = _MockSession()

    class _RestartKernel(_MockKernel):
        def run(self, code: str) -> _MockKernelResult:
            self.run_history.append(code)
            if "step0" in code:
                res = _MockKernelResult(output="restarted", error=None, calls=[])
                res.restarted = True  # type: ignore[attr-defined]
                return res
            self.session.dispatch("goto", (), {})
            return _MockKernelResult(output="ok", calls=[{"name": "goto"}])

    def script_r(turn: int, _b: Any) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                _sse_tool_chunk("cr0", "python", '{"code": "step0 = 1\\n"}', idx=0),
                _sse_tool_chunk("cr1", "python", '{"code": "robot.goto([0.1, 0.2, 0.3])\\n"}', idx=1),
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 20, "completion_tokens": 5}},
            ]
        return [
            _sse_tool_chunk("cr_fin", "finish", json.dumps({"success": True})),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 20, "completion_tokens": 5}},
        ]

    ep_r = _MockEpisode(sess_r, _MockGateway(script_r))
    ep_r.kernel = _RestartKernel(sess_r)
    with install_harness_hooks(cfg_r, ablation_id="A5", episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep_r._setup()
        ep_r._loop()
        ep_r._wrap_up()
    assert "goto" not in sess_r.dispatch_log

    # 2. [P1-11]: Rejected `finish` call (leaving ep.finish=None) does NOT terminate non-streaming loop on turn 1.
    cfg_f = HarnessConfig(bench="liberopro2", dual_arm=False, r2_mode="full", stream_exec=False, enable_ril_dsl=True)
    sess_f = _MockSession()

    class _RejectFinishEpisode(_MockEpisode):
        def _answer(self, call: dict[str, Any]) -> str:
            if (call.get("function") or {}).get("name") == "finish" and self.turns == 1:
                return "Error: invalid finish schema"
            return super()._answer(call)

    class _RejectFinishGW(_MockGateway):
        def ask(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, deadline: float, stop: Any = None, tool_choice: str = "auto") -> _MockReply:
            self._turn += 1
            if self._turn == 1:
                return _MockReply(calls=[{"id": "cf1", "type": "function", "function": {"name": "finish", "arguments": "{}"}}])
            return _MockReply(calls=[{"id": "cf2", "type": "function", "function": {"name": "finish", "arguments": '{"success": true}'}}])

    ep_f = _RejectFinishEpisode(sess_f, _RejectFinishGW(lambda t, b: []))
    with install_harness_hooks(cfg_f, ablation_id="A5", episode_cls=_RejectFinishEpisode, gateway_cls=_MockGateway):
        ep_f._setup()
        ep_f._loop()
        ep_f._wrap_up()
    assert ep_f.turns == 2
    assert ep_f.finish == {"success": True}

    # 3. [P1-17]: Evicted keyframe referenced by a retained delta's `parent_frame_id` invalidates/regenerates cleanly.
    from flashcua_rua.adapters.hexashell_hook import _messages_prefix_sig
    from flashcua_rua.context_compressor import CompactionStats

    cfg_dep = HarnessConfig.from_ablation_id("A7", bench="liberopro2", r2_mode="homography_delta", images_max=6, images_low=4)
    sess_dep = _MockSession()
    ep_dep = _MockEpisode(sess_dep, _MockGateway(lambda t, b: []))
    adapter_dep = FlashCUAHexaShellAdapter(cfg_dep, ablation_id="A7")
    with adapter_dep.install(episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep_dep._setup()
        st_dep = ep_dep._flashcua_state
        p1 = _MockPicture(10, "agentview keyframe", b"\xff\xd8\xff\xd9", kind="agentview")
        p2 = _MockPicture(11, "agentview delta_roi", b"\xff\xd8\xff\xd9", kind="agentview")
        st_dep.preencode_cache.commit_delivered("agentview", np.full((64, 64, 3), 80, dtype=np.uint8), step_id=1)
        with st_dep.lock:
            st_dep.live_keyframe_id_by_cam["agentview"] = 10
            st_dep.delivered_frame_nodes[10] = {
                "frame_id": 10,
                "cam": "agentview",
                "view_type": "keyframe",
                "parent_frame_id": None,
            }
            st_dep.delivered_frame_nodes[11] = {
                "frame_id": 11,
                "cam": "agentview",
                "view_type": "delta_roi",
                "parent_frame_id": 10,
            }
        snap_msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "step"},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}, "frame_id": 10, "view_type": "keyframe"},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "step2"},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}, "frame_id": 11, "parent_frame_id": 10, "view_type": "delta_roi"},
                ],
            },
        ]
        ep_dep.conv.messages = list(snap_msgs)
        ep_dep.conv.pictures[11] = p2
        ep_dep.conv._live = [11]
        compacted_msgs = [snap_msgs[1]]
        stats_evict = CompactionStats(
            images_before=2,
            images_after=1,
            images_evicted=1,
            images_downscaled=0,
            tool_outputs_pruned=0,
            reasoning_stripped=0,
            bytes_saved_est=100,
            elapsed_ms=1.0,
            r2_mode="homography_delta",
            evicted_cams=[],
            evicted_frame_ids=["10"],
        )
        with st_dep.lock:
            st_dep.pending_compact_snapshot = (
                len(snap_msgs),
                _messages_prefix_sig(snap_msgs),
                compacted_msgs,
            )
        st_dep.compressor.await_if_running = lambda timeout=None: stats_evict  # type: ignore[method-assign]
        assert st_dep.preencode_cache.get_prev_frame("agentview") is not None
        adapter_dep._sync_idle_compaction(ep_dep, st_dep)
        assert st_dep.preencode_cache.get_prev_frame("agentview") is None
        ep_dep._wrap_up()


def test_streamed_multi_motion_cell_merges_latest_ndarray_per_camera_for_rec_frames() -> None:
    """Multi-motion streamed cells & dict-of-list frame values must pass single 3D ndarrays to ep.rec.frames."""
    cfg = HarnessConfig.from_ablation_id("A7", bench="liberopro2")
    frame_a1 = np.full((64, 64, 3), 11, dtype=np.uint8)
    frame_a2 = np.full((64, 64, 3), 22, dtype=np.uint8)
    frame_w1 = np.full((64, 64, 3), 33, dtype=np.uint8)
    frame_w2 = np.full((64, 64, 3), 44, dtype=np.uint8)

    class _MultiFrameDictSession(_MockSession):
        def frames(self) -> dict[str, Any]:
            if self.step == 1:
                return {"agentview": frame_a1, "wrist": [frame_w1]}
            if self.step == 2:
                return {"agentview": [frame_a1, frame_a2], "wrist": [frame_w1, frame_w2]}
            return {}

    class _StrictNdarrayRecords(_MockRecords):
        def frames(self, tag: str, frames: Any) -> None:
            assert isinstance(frames, dict), f"expected dict[str, ndarray], got {type(frames)}"
            for cam, img in frames.items():
                assert isinstance(cam, str) and cam
                assert isinstance(img, np.ndarray), f"camera {cam} got {type(img)} instead of np.ndarray"
                assert img.ndim == 3 and img.dtype == np.uint8
            super().frames(tag, frames)

    sess = _MultiFrameDictSession()

    def script(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                _sse_tool_chunk(
                    "call_multi_dict",
                    "python",
                    json.dumps({"code": "robot.goto([0.1, 0.2, 0.3])\nrobot.goto([0.4, 0.5, 0.6])\n"}),
                ),
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 50, "completion_tokens": 10}},
            ]
        return [
            _sse_tool_chunk("call_fin", "finish", json.dumps({"success": True})),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 20, "completion_tokens": 5}},
        ]

    gw = _MockGateway(script)
    ep = _MockEpisode(sess, gw)
    ep.rec = _StrictNdarrayRecords()

    with install_harness_hooks(cfg, ablation_id="A7", episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    assert len(ep.rec.frame_dumps) == 1
    tag, dumped = ep.rec.frame_dumps[0]
    assert tag == "cell001"
    assert np.array_equal(dumped["agentview"], frame_a2)
    assert np.array_equal(dumped["wrist"], frame_w2)

    # Also test single-entry dict-of-list frames (len(captured_frames) == 1) and empty dicts skipped cleanly.
    class _SingleListDictSession(_MockSession):
        def frames(self) -> dict[str, Any]:
            if self.step == 1:
                return {"agentview": [frame_a1, frame_a2], "wrist": [frame_w2]}
            return {}

    sess2 = _SingleListDictSession()

    def script2(turn: int, body: dict[str, Any]) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                _sse_tool_chunk("call_single_list", "python", json.dumps({"code": "robot.goto([0.1, 0.2, 0.3])\n"})),
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 30, "completion_tokens": 5}},
            ]
        return [
            _sse_tool_chunk("call_fin2", "finish", json.dumps({"success": True})),
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 20, "completion_tokens": 5}},
        ]

    ep2 = _MockEpisode(sess2, _MockGateway(script2))
    ep2.rec = _StrictNdarrayRecords()
    with install_harness_hooks(cfg, ablation_id="A7", episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep2._setup()
        ep2._loop()
        ep2._wrap_up()

    assert len(ep2.rec.frame_dumps) == 1
    assert np.array_equal(ep2.rec.frame_dumps[0][1]["agentview"], frame_a2)
    assert np.array_equal(ep2.rec.frame_dumps[0][1]["wrist"], frame_w2)


def test_flashcua_guillemet_raw_streaming_overlap_parallel_and_truncated_eof() -> None:
    # 1. `raw_flashcua_no_tools=True`: passes `tools=[]`, raw assistant + user obs history (no `role="tool"`),
    #    immediate perception overlap on `»`, parallel `|` -> robot.both, raw nudge on empty turn, and `__flashcua_finish__`.
    cfg = HarnessConfig.from_ablation_id("A7", bench="robodojo", raw_flashcua_no_tools=True)

    class _DualSession(_MockSession):
        def dispatch(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
            events.append(f"dispatch:{name}")
            return super().dispatch(name, args, kwargs)

    class _DualKernel(_MockKernel):
        def run(self, code: str) -> _MockKernelResult:
            self.run_history.append(code)
            if "robot.both" in code:
                self.session.dispatch("both", (), {})
                return _MockKernelResult(output="both_ok", calls=[{"name": "both"}])
            return super().run(code)

    events: list[str] = []
    sess = _DualSession()

    class _DualStreamGateway(_MockGateway):
        def stream_ask(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
            self._turn += 1
            self.captured_bodies.append(self.body(messages, tools))
            turn = self._turn

            def _gen() -> Iterator[dict[str, Any]]:
                if turn == 1:
                    events.append("yield_1_find")
                    yield {"choices": [{"delta": {"content": '«find!"agentview","block"»\n'}}]}
                    events.append("yield_1_parallel")
                    yield {"choices": [{"delta": {"content": "«goto!left,0.35,0.18,0.12 | goto!right,0.35,-0.18,0.12»\n"}}]}
                    yield {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 60, "completion_tokens": 12}}
                elif turn == 2:
                    # Empty no-action turn exercises raw FlashCUA nudge (NOT `Please call python or finish`).
                    yield {"choices": [{"delta": {"content": "Checking alignment."}}]}
                    yield {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 65, "completion_tokens": 4}}
                else:
                    yield {"choices": [{"delta": {"content": '«finish!True,"dual done"»\n'}}]}
                    yield {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 70, "completion_tokens": 6}}

            return _gen()

    ep = _MockEpisode(sess, _DualStreamGateway(lambda t, b: []))
    ep.kernel = _DualKernel(sess)
    with install_harness_hooks(cfg, ablation_id="A7", episode_cls=_MockEpisode, gateway_cls=_DualStreamGateway):
        ep._setup()
        ep._loop()
        ep._wrap_up()

    assert ep.finish == {"status": "done", "summary": "dual done"}
    assert ep.end == "finish"
    assert ep.gateway.captured_bodies[0]["tools"] == []
    assert all(m.get("role") != "tool" for m in ep.conv.messages)
    assert any(
        m.get("role") == "user" and isinstance(m.get("content"), str) and "raw FlashCUA blocks" in m["content"]
        for m in ep.conv.messages
    )
    assert "both" in sess.dispatch_log
    assert events.index("dispatch:find") < events.index("yield_1_parallel")

    # 2. `raw_flashcua_no_tools=False` ALSO handles raw `«...»` text if emitted alongside `ep.tools`,
    #    and raw unclosed `«` at EOF (`finish_reason="length"`) aborts cleanly with truncated_flashcua_block.
    cfg_with_tools = HarnessConfig.from_ablation_id("A7", bench="robodojo", raw_flashcua_no_tools=False)
    sess_tr = _MockSession()

    def script_trunc(turn: int, _b: Any) -> list[dict[str, Any]]:
        if turn == 1:
            return [
                {"choices": [{"delta": {"content": '«find!"agentview","cup"»\n«goto!left,0.1,0.2'}}]},
                {"choices": [{"delta": {}, "finish_reason": "length"}], "usage": {"prompt_tokens": 40, "completion_tokens": 8}},
            ]
        return [
            {"choices": [{"delta": {"content": '«done!"recovered"»\n'}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 50, "completion_tokens": 5}},
        ]

    ep_tr = _MockEpisode(sess_tr, _MockGateway(script_trunc))
    with install_harness_hooks(cfg_with_tools, ablation_id="A7", episode_cls=_MockEpisode, gateway_cls=_MockGateway):
        ep_tr._setup()
        ep_tr._loop()
        ep_tr._wrap_up()

    assert ep_tr.gateway.captured_bodies[0]["tools"] == ep_tr.tools
    assert ep_tr.finish == {"status": "done", "summary": "recovered"}
    assert "find" in sess_tr.dispatch_log
    user_obs = [m["content"] for m in ep_tr.conv.messages if m.get("role") == "user" and isinstance(m.get("content"), str)]
    assert any("truncated_flashcua_block" in msg for msg in user_obs)
    assert not any("Not executed" in msg for msg in user_obs)


def test_async_preencode_warmup_kv_prefix_and_stage_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    import copy
    import threading
    import time as _time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from flashcua_rua.adapters.hexashell_hook import _canonical_json_digest

    # 1. _canonical_json_digest deterministic across copy.deepcopy of _MockPicture.
    pic_orig = _MockPicture(1, "agentview", b"jpeg_bytes", kind="agentview")
    msg_orig = [{"role": "user", "content": [{"type": "image_url", "_picture": pic_orig}]}]
    msg_copy = copy.deepcopy(msg_orig)
    assert _canonical_json_digest(msg_orig) == _canonical_json_digest(msg_copy)

    # Local mock warmup HTTP server capturing image + compacted prefix warmup payloads.
    warm_reqs: list[dict[str, Any]] = []

    class _WarmupHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(ln) if ln > 0 else b"{}"
            warm_reqs.append(json.loads(raw.decode("utf-8")))
            resp = b'{"choices":[{"message":{"content":""}}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format: str, *args: Any) -> None:
            return

    monkeypatch.delenv("FLASHCUA_DISABLE_WARMUP", raising=False)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _WarmupHandler)
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    try:
        base_url = f"http://127.0.0.1:{srv.server_port}/v1"

        # 2. Both A5 (`r2_mode="full"`) and A7 (`r2_mode="foveated_roi"`) trigger async PreEncodeCache + image warmup,
        #    on_preencode_hook runs cleanly, Trap B fires schedule_prefix_warmup inside schedule_idle_compact's
        #    idle callback (NOT inside _sync_idle_compaction), Trap C skips warmup on identical frames,
        #    telemetry records KV hit rate + stage_timings_s + vision_warmup, and zero threads leak after _wrap_up().
        for abl_id, r2_m in (("A5", "full"), ("A7", "foveated_roi")):
            warm_reqs.clear()
            cfg = HarnessConfig.from_ablation_id(
                abl_id,
                bench="liberopro2",
                r2_mode=r2_m,
                idle_compress=True,
                images_max=4,
                images_low=2,
                thinking_mode="adaptive_turn1",
            )
            sess = _MockSession()

            class _WarmMockGateway(_MockGateway):
                url = f"{base_url}/chat/completions"
                api_base = base_url
                model = "sensenova-roborosi-27b"

            gw = _WarmMockGateway(lambda t, b: [])
            ep = _MockEpisode(sess, gw)
            ep.s.api_base = base_url
            ep.s.model = "sensenova-roborosi-27b"
            adapter = FlashCUAHexaShellAdapter(cfg, ablation_id=abl_id)

            # Seed real kernel namespace with a non-JSON-serializable Mask to verify Trap A mid-block `>` execution!
            class _NativeMask:
                def __init__(self) -> None:
                    self.ok = True
                    self.box = (10, 20, 50, 60)
                    self.score = 0.99
                    self.area = 1600
                    self.id = 0

                def __bool__(self) -> bool:
                    return True

            class _NativeMaskKernel(_MockKernel):
                def __init__(self, s_obj: _MockSession) -> None:
                    super().__init__(s_obj)
                    self._ns: dict[str, Any] = {
                        "robot": type(
                            "_NativeRobot",
                            (),
                            {
                                "find": staticmethod(lambda *a, **kw: [_NativeMask()]),
                                "measure": staticmethod(lambda m: type("_M", (), {"ok": True, "xyz": [0.1, 0.2, 0.3]})()),
                                "goto": staticmethod(lambda *a, **kw: (s_obj.dispatch("goto", a, kw), type("_G", (), {"ok": True})())[1]),
                            },
                        )()
                    }

                def run(self, code: str) -> _MockKernelResult:
                    self.run_history.append(code)
                    exec(compile(code, "<trap_a_kernel>", "exec"), self._ns)
                    calls = []
                    if "robot.find" in code:
                        calls.append({"name": "find"})
                    if "robot.measure" in code:
                        calls.append({"name": "measure"})
                    if "robot.goto" in code:
                        calls.append({"name": "goto"})
                    return _MockKernelResult(output="ok", calls=calls)

            ep.kernel = _NativeMaskKernel(sess)
            prefix_sync_calls: list[int] = []

            def _script(turn: int, _b: Any) -> list[dict[str, Any]]:
                if turn == 1:
                    return [
                        _sse_tool_chunk(
                            "c1",
                            "python",
                            '{"code": "«find!\\"agentview\\",\\"cup\\" > measure!_fc_tmp_0»\\n«goto!0.1,0.2,0.3»\\n"}',
                        ),
                        {
                            "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                            "usage": {
                                "prompt_tokens": 200,
                                "completion_tokens": 20,
                                "prompt_tokens_details": {"cached_tokens": 150},
                            },
                        },
                    ]
                if turn == 2:
                    # Wait for turn-1 async preencode + idle compaction callback + warmup HTTP POSTs BEFORE finish!
                    st_live = ep._flashcua_state
                    with st_live.lock:
                        pfuts = list(st_live.pending_preencode_futures)
                    for pf in pfuts:
                        pf.result(timeout=3.0)
                    if st_live.compressor._worker_future is not None:
                        st_live.compressor._worker_future.result(timeout=3.0)
                    for _ in range(50):
                        if any(r.get("tools") == ep.tools for r in warm_reqs) and len(warm_reqs) >= 3:
                            break
                        _time.sleep(0.02)

                    # Trap B: _sync_idle_compaction MUST NOT call schedule_prefix_warmup again!
                    orig_sched = st_live.warmup_manager.schedule_prefix_warmup
                    st_live.warmup_manager.schedule_prefix_warmup = lambda *a, **kw: prefix_sync_calls.append(1) or orig_sched(*a, **kw)  # type: ignore[method-assign]
                    try:
                        adapter._sync_idle_compaction(ep, st_live)
                    finally:
                        st_live.warmup_manager.schedule_prefix_warmup = orig_sched  # type: ignore[method-assign]

                    # Trap C: identical frame -> `skip` decision must emit 0 additional warmups!
                    if r2_m == "foveated_roi":
                        ep._attach("agentview", sess.frames()["agentview"], "agentview")
                        adapter._flush_turn_r2_commits(ep, st_live)
                        before_skip_cnt = len(warm_reqs)
                        adapter._submit_camera_map_preencode(ep, st_live, {"agentview": sess.frames()["agentview"]}, step_id=99)
                        with st_live.lock:
                            sfuts = list(st_live.pending_preencode_futures)
                        for sf in sfuts:
                            sf.result(timeout=2.0)
                        _time.sleep(0.05)
                        assert len(warm_reqs) == before_skip_cnt

                    return [
                        _sse_tool_chunk("c2", "python", '{"code": "robot.find(\'agentview\', \'cup\')\\n"}'),
                        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 50, "completion_tokens": 5}},
                    ]
                return [
                    _sse_tool_chunk("c_fin", "finish", json.dumps({"success": True})),
                    {
                        "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 5,
                            "prompt_tokens_details": {"cached_tokens": 90},
                        },
                    },
                ]

            gw._turn_script = _script

            with adapter.install(episode_cls=_MockEpisode, gateway_cls=_WarmMockGateway):
                ep._setup()
                st = ep._flashcua_state
                assert st.preencode_cache.preserve_coords is True
                # Populate 6 distinct JPEG images (> images_max=4) before turn 1 so goto's real idle compaction fires!
                rng_seed = np.random.default_rng(77)
                for img_i in range(6):
                    arr_i = rng_seed.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                    ep._attach(f"hist_{img_i}", arr_i, f"hist_{img_i}")
                    ep.conv.user(f"hist_{img_i}:", list(ep.turn_pictures))
                    ep.turn_pictures.clear()
                adapter._flush_turn_r2_commits(ep, st)

                ep._loop()
                ep._attach("agentview", sess.frames()["agentview"], "agentview")
                ep._wrap_up()

            assert prefix_sync_calls == []
            assert "flashcua_telemetry.json" in ep.rec.jsons
            telem = ep.rec.jsons["flashcua_telemetry.json"]
            assert telem["prompt_tokens_total"] == 350
            assert telem["cached_tokens_total"] == 240
            assert telem["prefix_cache_hit_rate"] == pytest.approx(240.0 / 350.0, abs=1e-5)
            assert "vision_warmup" in telem and telem["vision_warmup"]["warmup_submitted"] >= 2
            assert "stage_timings_s" in telem
            st_t = telem["stage_timings_s"]
            for key in ("sim_dispatch_s", "sam3_s", "attach_encode_s", "llm_decode_s"):
                assert key in st_t and st_t[key] >= 0.0
            assert st_t["sim_dispatch_calls"] >= 1
            assert st_t["attach_encode_calls"] >= 1
            assert st_t["llm_calls"] == 3

            # Verify Trap B idle callback emitted compacted prefix warmup for next_turn=2 (adaptive_turn1 -> thinking=False, no effort).
            prefix_reqs = [r for r in warm_reqs if r.get("tools") == ep.tools]
            assert len(prefix_reqs) >= 1
            assert prefix_reqs[-1]["max_tokens"] == 1
            assert prefix_reqs[-1]["chat_template_kwargs"]["enable_thinking"] is False
            assert "reasoning_effort" not in prefix_reqs[-1]

            # Zero lingering flashcua-preenc / flashcua-warmup threads after _wrap_up().
            for _ in range(50):
                alive_names = [t.name for t in threading.enumerate() if t.is_alive()]
                if not any(n.startswith(("flashcua-preenc", "flashcua-warmup")) for n in alive_names):
                    break
                _time.sleep(0.02)
            alive_names = [t.name for t in threading.enumerate() if t.is_alive()]
            assert not any(n.startswith(("flashcua-preenc", "flashcua-warmup")) for n in alive_names)
    finally:
        srv.shutdown()
        srv.server_close()


def test_thinking_off_never_escalates_and_dual_arm_nudge_uses_head_camera() -> None:
    from flashcua_rua.adapters.hexashell_hook import (
        EpisodeTelemetry,
        _EpisodeRuntimeState,
        _is_compiled_ril_only_ast,
        _nudge_text_for_state,
        resolve_turn_thinking,
    )

    cfg_off = HarnessConfig.from_ablation_id(
        "A7", bench="robodojo", thinking_mode="off", raw_flashcua_no_tools=True
    )
    assert resolve_turn_thinking(cfg_off, 1, escalated=False) == (False, None)
    assert resolve_turn_thinking(cfg_off, 2, escalated=True) == (False, None)

    cfg_adapt = HarnessConfig.from_ablation_id("A7", bench="robodojo", thinking_mode="adaptive_turn1")
    assert resolve_turn_thinking(cfg_adapt, 2, escalated=True) == (True, "low")

    st_dual = _EpisodeRuntimeState(cfg=cfg_off, telemetry=EpisodeTelemetry())
    nudge_dual = _nudge_text_for_state(None, st_dual)
    assert "agentview" not in nudge_dual
    assert "«state!»" in nudge_dual and '"head"' in nudge_dual

    cfg_single = HarnessConfig.from_ablation_id(
        "A7", bench="liberopro2", thinking_mode="off", raw_flashcua_no_tools=True
    )
    st_single = _EpisodeRuntimeState(cfg=cfg_single, telemetry=EpisodeTelemetry())
    assert '"agentview"' in _nudge_text_for_state(None, st_single)

    # All v4 primitives pass _is_compiled_ril_only_ast
    for call_s in (
        "robot.camera('head')",
        "robot.to_pixel('head', (0.2, 0.1, 0.8))",
        "robot.push_arc('right', (0.2, 0.1, 0.8))",
        "robot.rim_pick('left', (0.2, 0.1, 0.8))",
    ):
        assert _is_compiled_ril_only_ast(call_s) is True
