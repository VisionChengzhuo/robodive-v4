"""True-Duplex 3-Stage Execution Runtime for FlashCUA-RUA (zero new vocab tokens).

Combines three complementary mechanisms over the frozen `«...»` text protocol:
  1. FlashCUA Tail Capture + Async ViT Prefill Overlap (`TailPrefillOverlap`):
     Overlaps camera capture, JPEG encode, and a non-blocking `max_tokens=1` vLLM
     prefix-cache prefill warmup during the tail of robot execution.
  2. FastVLA Macro-Chunk Async Ring Queue (`DuplexChunkExecutor`):
     Decouples S2 generation from S1/robot execution. A `«a1 > a2 > a3»` chunk runs
     continuously in an executor thread while S2 prefetches the next chunk before the
     current chunk finishes (zero inter-chunk bubble).
  3. Ora-Omni Duplex Observation Ticks & Preemption (`DuplexControlLoop`):
     Uses existing text primitives inside `«...»`:
       - `«cont!»`        : stay silent / keep executing in-flight chunk uninterrupted
       - `«abort! > ...»` : immediately flush remaining queued steps and splice new plan
       - `«sync! > ...»`  : settle barrier before high-precision perception/grasp
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable, Sequence

from .action_dsl import (
    _parse_and_validate_action,
    _split_top_level,
    compile_ril_or_python,
    extract_flashcua_blocks,
)


@dataclass(frozen=True)
class DuplexStep:
    """One atomic compiled step scheduled in the duplex ring queue."""

    raw_dsl: str
    action_name: str
    compiled_python: str
    chunk_id: int
    step_idx_in_chunk: int
    chunk_len: int
    requires_sync: bool = False


@dataclass
class DuplexDecision:
    """Parsed S2 duplex emission from a `«...»` block."""

    kind: str  # "cont" | "abort" | "chunk" | "sync_chunk" | "finish"
    steps: list[DuplexStep] = field(default_factory=list)
    raw_text: str = ""


@dataclass
class DuplexTelemetry:
    """Measured overlap, preemption, and latency telemetry for a duplex episode."""

    chunks_enqueued: int = 0
    steps_executed: int = 0
    steps_flushed_by_abort: int = 0
    cont_ticks: int = 0
    abort_preemptions: int = 0
    sync_barriers: int = 0
    tail_prefill_launched: int = 0
    tail_prefill_completed: int = 0
    tail_prefill_overlap_s: float = 0.0
    s2_calls: int = 0
    s2_wall_s: float = 0.0
    exec_wall_s: float = 0.0
    total_wall_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunks_enqueued": self.chunks_enqueued,
            "steps_executed": self.steps_executed,
            "steps_flushed_by_abort": self.steps_flushed_by_abort,
            "cont_ticks": self.cont_ticks,
            "abort_preemptions": self.abort_preemptions,
            "sync_barriers": self.sync_barriers,
            "tail_prefill_launched": self.tail_prefill_launched,
            "tail_prefill_completed": self.tail_prefill_completed,
            "tail_prefill_overlap_s": round(self.tail_prefill_overlap_s, 4),
            "s2_calls": self.s2_calls,
            "s2_wall_s": round(self.s2_wall_s, 4),
            "exec_wall_s": round(self.exec_wall_s, 4),
            "total_wall_s": round(self.total_wall_s, 4),
            "overlap_ratio": round(
                (self.s2_wall_s + self.exec_wall_s) / max(1e-6, self.total_wall_s), 3
            ),
        }


def parse_duplex_decision(
    text: str,
    *,
    dual_arm: bool,
    chunk_id: int = 0,
) -> DuplexDecision:
    """Parse raw S2 output (`<state>...` + `«...»`) into a structured DuplexDecision."""
    blocks = extract_flashcua_blocks(text)
    if not blocks:
        raise ValueError(f"No FlashCUA «...» block found in duplex output: {text!r}")

    all_steps: list[DuplexStep] = []
    kind = "chunk"
    saw_abort = False
    saw_sync = False
    saw_cont_only = True

    for body in blocks:
        stripped = body.strip()
        if not stripped:
            continue
        # Parallel dual-arm block `goto!left,... | goto!right,...` executes as one atomic step
        par_branches = _split_top_level(stripped, "|")
        if len(par_branches) > 1:
            saw_cont_only = False
            compiled = compile_ril_or_python(f"«{stripped}»", dual_arm=dual_arm)
            all_steps.append(
                DuplexStep(
                    raw_dsl=stripped,
                    action_name="parallel",
                    compiled_python=compiled,
                    chunk_id=chunk_id,
                    step_idx_in_chunk=len(all_steps),
                    chunk_len=0,
                    requires_sync=saw_sync,
                )
            )
            saw_sync = False
            continue

        seq_steps = _split_top_level(stripped, ">")
        for step_txt in seq_steps:
            if not step_txt:
                continue
            parsed = _parse_and_validate_action(step_txt, dual_arm=dual_arm)
            if parsed.name == "cont":
                continue
            saw_cont_only = False
            if parsed.name == "abort":
                saw_abort = True
                continue
            if parsed.name == "sync":
                saw_sync = True
                continue
            if parsed.name in ("finish", "done"):
                kind = "finish"
            compiled = compile_ril_or_python(f"«{step_txt}»", dual_arm=dual_arm)
            all_steps.append(
                DuplexStep(
                    raw_dsl=step_txt,
                    action_name=parsed.name,
                    compiled_python=compiled,
                    chunk_id=chunk_id,
                    step_idx_in_chunk=len(all_steps),
                    chunk_len=0,
                    requires_sync=saw_sync,
                )
            )
            saw_sync = False

    n = len(all_steps)
    final_steps = [
        DuplexStep(
            raw_dsl=s.raw_dsl,
            action_name=s.action_name,
            compiled_python=s.compiled_python,
            chunk_id=s.chunk_id,
            step_idx_in_chunk=i,
            chunk_len=n,
            requires_sync=s.requires_sync,
        )
        for i, s in enumerate(all_steps)
    ]

    if saw_cont_only and not saw_abort and not final_steps:
        return DuplexDecision(kind="cont", steps=[], raw_text=text)
    if saw_abort:
        return DuplexDecision(kind="abort", steps=final_steps, raw_text=text)
    if kind == "finish":
        return DuplexDecision(kind="finish", steps=final_steps, raw_text=text)
    if final_steps and final_steps[0].requires_sync:
        return DuplexDecision(kind="sync_chunk", steps=final_steps, raw_text=text)
    return DuplexDecision(kind="chunk", steps=final_steps, raw_text=text)


class TailPrefillOverlap:
    """Stage 1 (FlashCUA): overlap camera capture + ViT KV prefix prefill with motion tail."""

    def __init__(
        self,
        capture_fn: Callable[[], Any],
        prefill_fn: Callable[[Any], None],
        telemetry: DuplexTelemetry,
    ) -> None:
        self._capture_fn = capture_fn
        self._prefill_fn = prefill_fn
        self._telemetry = telemetry
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._latest_obs: Any = None
        self._ready = threading.Event()
        self._t_start: float = 0.0

    def trigger_async(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._ready.clear()
            self._t_start = time.monotonic()
            self._telemetry.tail_prefill_launched += 1

            def _worker() -> None:
                try:
                    obs = self._capture_fn()
                    self._prefill_fn(obs)
                    with self._lock:
                        self._latest_obs = obs
                        self._telemetry.tail_prefill_completed += 1
                        self._telemetry.tail_prefill_overlap_s += time.monotonic() - self._t_start
                finally:
                    self._ready.set()

            self._thread = threading.Thread(target=_worker, name="flashcua-tail-prefill", daemon=True)
            self._thread.start()

    def await_obs(self, timeout_s: float = 10.0) -> Any:
        if self._thread is not None:
            self._ready.wait(timeout=timeout_s)
        with self._lock:
            return self._latest_obs


class DuplexChunkExecutor:
    """Stage 2+3 (FastVLA + Ora): async macro-chunk ring queue with `cont!` / `abort!` preemption."""

    def __init__(
        self,
        exec_step_fn: Callable[[DuplexStep], dict[str, Any]],
        *,
        on_step_start: Callable[[DuplexStep, int], None] | None = None,
        on_step_done: Callable[[DuplexStep, dict[str, Any], int], None] | None = None,
        telemetry: DuplexTelemetry | None = None,
    ) -> None:
        self._exec_step_fn = exec_step_fn
        self._on_step_start = on_step_start
        self._on_step_done = on_step_done
        self.telemetry = telemetry if telemetry is not None else DuplexTelemetry()

        self._cond = threading.Condition()
        self._queue: deque[DuplexStep] = deque()
        self._running = False
        self._stop_flag = False
        self._in_flight: DuplexStep | None = None
        self._thread: threading.Thread | None = None
        self._results: list[tuple[DuplexStep, dict[str, Any]]] = []
        self._error: BaseException | None = None

    def start(self) -> None:
        with self._cond:
            if self._running:
                return
            self._running = True
            self._stop_flag = False
            self._thread = threading.Thread(target=self._run_loop, name="flashcua-duplex-exec", daemon=True)
            self._thread.start()

    def stop(self, *, drain: bool = True, timeout_s: float = 30.0) -> None:
        if drain:
            self.wait_idle(timeout_s=timeout_s)
        with self._cond:
            self._stop_flag = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
        with self._cond:
            self._running = False

    def apply_decision(self, decision: DuplexDecision) -> int:
        """Apply an S2 DuplexDecision (`cont`, `abort`, `chunk`, `sync_chunk`, `finish`).

        Returns the number of queued steps flushed (non-zero only on `abort`).
        """
        if decision.kind == "cont":
            self.telemetry.cont_ticks += 1
            return 0

        flushed = 0
        if decision.kind == "sync_chunk":
            self.telemetry.sync_barriers += 1
            self.wait_idle()

        with self._cond:
            if decision.kind == "abort":
                self.telemetry.abort_preemptions += 1
                flushed = len(self._queue)
                self._queue.clear()
                self.telemetry.steps_flushed_by_abort += flushed
            if decision.steps:
                self.telemetry.chunks_enqueued += 1
                for st in decision.steps:
                    self._queue.append(st)
            self._cond.notify_all()
        return flushed

    def pending_count(self) -> int:
        with self._cond:
            return len(self._queue) + (1 if self._in_flight is not None else 0)

    def wait_idle(self, timeout_s: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while (self._queue or self._in_flight is not None) and not self._stop_flag and self._error is None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._cond.wait(timeout=min(0.05, rem))
            return not (self._queue or self._in_flight is not None)

    def drain_results(self) -> list[tuple[DuplexStep, dict[str, Any]]]:
        with self._cond:
            out = list(self._results)
            self._results.clear()
            return out

    def _run_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._stop_flag:
                    self._cond.wait(timeout=0.05)
                if self._stop_flag and not self._queue:
                    return
                step = self._queue.popleft()
                self._in_flight = step
                remaining = len(self._queue)
            if self._on_step_start is not None:
                self._on_step_start(step, remaining)
            t0 = time.monotonic()
            try:
                res = self._exec_step_fn(step)
            except BaseException as exc:
                with self._cond:
                    self._error = exc
                    self._in_flight = None
                    self._cond.notify_all()
                return
            dt = time.monotonic() - t0
            with self._cond:
                self.telemetry.steps_executed += 1
                self.telemetry.exec_wall_s += dt
                self._results.append((step, res))
                self._in_flight = None
                rem_after = len(self._queue)
                self._cond.notify_all()
            if self._on_step_done is not None:
                self._on_step_done(step, res, rem_after)
