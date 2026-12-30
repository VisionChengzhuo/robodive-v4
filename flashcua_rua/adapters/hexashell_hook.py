"""Non-invasive runtime adapter integrating flashcua_rua with HexaShell.

Hooks ``Episode._setup``, ``Episode._loop``, ``Episode._answer``, ``Episode._attach``,
``Episode._wrap_up``, ``Gateway.body``, ``Gateway.ask``, and ``session.dispatch`` in memory
without modifying any upstream ``hexashell/`` or ``RoboDojo/`` files on disk, and without
any ``v3_async``, ``CAG``, ``K=5``, ``Decision2``, ``MC``, ``S1``, or ``JEV`` paths.
"""

from __future__ import annotations

import ast
import base64
from collections.abc import Hashable
import copy
from dataclasses import dataclass, field
import functools
import hashlib
import inspect
import json
import os
import re
import threading
import time
import types
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np

from ..action_dsl import (
    build_compact_system_prompt,
    compile_ril_or_python,
    contains_flashcua_blocks,
    count_flashcua_actions,
    extract_flashcua_blocks,
    is_flashcua_perception_action,
)
from ..config import (
    TOOL_ERROR_RE,
    HarnessConfig,
    extract_canonical_python_code,
    is_tool_error_output,
    strict_json_loads,
    validate_no_forbidden_flags,
)
from ..context_compressor import CompactionStats, ContextCompressor
from ..motion_transport import (
    PICTURES_PER_TURN,
    MotionTransport,
    classify_camera_kind,
    estimate_data_uri_wire_bytes,
    estimate_visual_tokens,
)
from concurrent.futures import Future, ThreadPoolExecutor
from ..duplex_runtime import DuplexTelemetry, TailPrefillOverlap
from ..guard_and_router import (
    ASTLookaheadPolicy,
    CodeAsGuard,
    EpochController,
    TriSpeedBrainRouter,
)
from ..stream_pipeline import CumulativeRILCompiler, StreamPipeline, StreamTurnResult
from ..vision_cache import AsyncVisionWarmupManager, PreEncodeCache, compute_frame_hash


_TOOL_ERROR_RE = TOOL_ERROR_RE
_TOOL_TEXT_MAX = 16_000
_MOTION_DISPATCH_OPS = frozenset({"goto", "both", "arc"})
_PREENCODE_DISPATCH_OPS = frozenset({"goto", "both", "arc", "look"})
_FLASHCUA_FINISH_SENTINEL = "__FLASHCUA_FINISH__="
_FLASHCUA_FINISH_DEF = (
    "def __flashcua_finish__(ok=True, summary=''):\n"
    "    print('__FLASHCUA_FINISH__=' + __import__('json').dumps({'ok': bool(ok), 'summary': str('' if summary is None else summary)}))\n"
)
_extract_canonical_python_code = extract_canonical_python_code


def _classify_camera(cam: str) -> str:
    return classify_camera_kind(cam)


def _clip_text(text: str) -> str:
    if len(text) <= _TOOL_TEXT_MAX:
        return text
    head = text[: _TOOL_TEXT_MAX * 5 // 8]
    tail = text[-_TOOL_TEXT_MAX * 3 // 8 :]
    return f"{head}\n[... {len(text) - len(head) - len(tail)} characters cut ...]\n{tail}"


def _extract_tcp_pose(session: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Best-effort extraction of (xyz, rot) from HexaShell session host proprio/snap."""
    host = getattr(session, "host", None)
    if host is None:
        return None, None
    proprio = getattr(host, "proprio", None)
    if isinstance(proprio, Mapping) and proprio.get("tcp") is not None:
        try:
            tcp = np.asarray(proprio["tcp"], dtype=float)
            if tcp.shape == (4, 4):
                return tcp[:3, 3].copy(), tcp[:3, :3].copy()
            flat = tcp.reshape(-1)
            if flat.size >= 3:
                return flat[:3].copy(), flat[3:6].copy() if flat.size >= 6 else None
        except Exception:
            pass
    snap = getattr(host, "snap", None)
    state = getattr(snap, "state", None)
    if isinstance(state, Mapping):
        for key, val in state.items():
            if str(key).endswith("_ee_pose"):
                try:
                    arr = np.asarray(val, dtype=float).reshape(-1)
                    if arr.size >= 3:
                        return arr[:3].copy(), arr[3:6].copy() if arr.size >= 6 else None
                except Exception:
                    pass
    return None, None


def _extract_tcp_poses_by_arm(session: Any) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Extract per-arm TCP poses (left/right/default) from HexaShell session host proprio/snap."""
    poses: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    host = getattr(session, "host", None)
    if host is None:
        return poses
    proprio = getattr(host, "proprio", None)
    if isinstance(proprio, Mapping):
        if proprio.get("tcp") is not None:
            try:
                tcp = np.asarray(proprio["tcp"], dtype=float)
                if tcp.shape == (4, 4):
                    poses["default"] = (tcp[:3, 3].copy(), tcp[:3, :3].copy())
                else:
                    flat = tcp.reshape(-1)
                    if flat.size >= 3:
                        poses["default"] = (flat[:3].copy(), flat[3:6].copy() if flat.size >= 6 else None)
            except Exception:
                pass
        for arm_key in ("left", "right"):
            arm_p = proprio.get(f"{arm_key}_tcp") or proprio.get(f"{arm_key}_ee_pose")
            if arm_p is not None:
                try:
                    arr = np.asarray(arm_p, dtype=float)
                    if arr.shape == (4, 4):
                        poses[arm_key] = (arr[:3, 3].copy(), arr[:3, :3].copy())
                    else:
                        flat = arr.reshape(-1)
                        if flat.size >= 3:
                            poses[arm_key] = (flat[:3].copy(), flat[3:6].copy() if flat.size >= 6 else None)
                except Exception:
                    pass
    snap = getattr(host, "snap", None)
    state = getattr(snap, "state", None)
    if isinstance(state, Mapping):
        for key, val in state.items():
            k_str = str(key).lower()
            if k_str.endswith("_ee_pose"):
                try:
                    arr = np.asarray(val, dtype=float).reshape(-1)
                    if arr.size >= 3:
                        pose = (arr[:3].copy(), arr[3:6].copy() if arr.size >= 6 else None)
                        if k_str.startswith("left"):
                            poses.setdefault("left", pose)
                        elif k_str.startswith("right"):
                            poses.setdefault("right", pose)
                        else:
                            poses.setdefault("default", pose)
                except Exception:
                    pass
    return poses


def _compute_tcp_deltas_by_arm(
    before: Mapping[str, tuple[np.ndarray, np.ndarray | None]],
    after: Mapping[str, tuple[np.ndarray, np.ndarray | None]],
) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for arm, pose_b in before.items():
        pose_a = after.get(arm)
        if pose_a is not None:
            d = _compute_tcp_delta(pose_b, pose_a)
            if d is not None:
                out[arm] = d
    return out


def _select_tcp_delta_for_cam(
    cam: str,
    deltas_by_arm: Mapping[str, tuple[float, float]] | None,
    fallback_delta: tuple[float, float] | None,
) -> tuple[float, float] | None:
    if not deltas_by_arm:
        return fallback_delta
    low = str(cam or "").lower()
    if "left" in low and "left" in deltas_by_arm:
        return deltas_by_arm["left"]
    if "right" in low and "right" in deltas_by_arm:
        return deltas_by_arm["right"]
    if "default" in deltas_by_arm:
        return deltas_by_arm["default"]
    # Conservative max across available arms for generic wrist camera
    best_dp = max(d[0] for d in deltas_by_arm.values())
    best_dr = max(d[1] for d in deltas_by_arm.values())
    return (best_dp, best_dr)


def _compute_tcp_delta(
    before: tuple[np.ndarray | None, np.ndarray | None],
    after: tuple[np.ndarray | None, np.ndarray | None],
) -> tuple[float, float] | None:
    p0, r0 = before
    p1, r1 = after
    if p0 is None or p1 is None:
        return None
    dp = float(np.linalg.norm(p1 - p0))
    dtheta = 0.0
    if r0 is not None and r1 is not None:
        if r0.shape == (3, 3) and r1.shape == (3, 3):
            trace = float(np.trace(r0.T @ r1))
            cos_a = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
            dtheta = float(np.arccos(cos_a))
        elif r0.shape == r1.shape:
            dtheta = float(np.linalg.norm(r1 - r0))
    return (dp, dtheta)


def _visual_tokens_for_image(image: np.ndarray) -> int:
    h, w = image.shape[:2]
    return estimate_visual_tokens(int(w), int(h))


def resolve_turn_thinking(
    cfg: HarnessConfig,
    turn_idx: int,
    *,
    escalated: bool = False,
) -> tuple[bool, str | None]:
    """Return ``(enable_thinking, reasoning_effort)`` for 1-based ``turn_idx``.

    Never emits ``reasoning_effort='high'`` (Qwen3.5 uses ``low|medium|xhigh``).
    """
    if cfg.thinking_mode == "off":
        return False, None
    if escalated and cfg.thinking_mode == "adaptive_turn1":
        return True, "low"
    if cfg.thinking_mode == "low":
        return True, "low"
    if cfg.thinking_mode == "medium":
        return True, "medium"
    if cfg.thinking_mode == "adaptive_turn1":
        if turn_idx <= 1:
            return True, "low"
        return False, None
    return False, None


@dataclass
class _StreamedCallBuf:
    call_id: str
    statements: list[str] = field(default_factory=list)
    raw_statements: list[str] = field(default_factory=list)
    compiled_prefix_lines: int = 0
    outputs: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    frames: list[Any] = field(default_factory=list)
    stopped: bool = False
    restarted: bool = False
    elapsed: float = 0.0
    step_before: int | None = None
    step_after: int | None = None


@dataclass
class EpisodeTelemetry:
    """Per-episode telemetry written to ``flashcua_telemetry.json`` alongside ``result.json``."""

    ablation_id: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    r2_mode: str = "full"
    r2_wire_bytes: int = 0
    r2_jpeg_payload_bytes: int = 0
    r2_visual_tokens_est: int = 0
    r2_static_wire_bytes: int = 0
    r2_moving_wire_bytes: int = 0
    r2_static_jpeg_payload_bytes: int = 0
    r2_moving_jpeg_payload_bytes: int = 0
    r2_static_visual_tokens_est: int = 0
    r2_moving_visual_tokens_est: int = 0
    r2_mode_decisions: dict[str, int] = field(default_factory=dict)
    ttft_s: list[float] = field(default_factory=list)
    stream_aborted_early: int = 0
    stream_abort_reasons: list[str] = field(default_factory=list)
    dsl_expanded: int = 0
    adaptive_escalations: int = 0
    compaction_calls: int = 0
    compactions_applied: int = 0
    compactions_discarded: int = 0
    compaction_dropped_pictures: int = 0
    compaction_downscaled_pictures: int = 0
    compaction_pruned_tool_turns: int = 0
    compaction_bytes_saved_est: int = 0
    vision_cache_stats: dict[str, Any] = field(default_factory=dict)
    vision_warmup_stats: dict[str, Any] = field(default_factory=dict)
    duplex_stats: dict[str, Any] = field(default_factory=dict)
    lookahead_stats: dict[str, Any] = field(default_factory=dict)
    guard_stats: dict[str, Any] = field(default_factory=dict)
    brain_router_stats: dict[str, Any] = field(default_factory=dict)
    cached_tokens_total: int = 0
    prompt_tokens_total: int = 0
    completion_tokens_total: int = 0
    sim_dispatch_s: list[float] = field(default_factory=list)
    sam3_s: list[float] = field(default_factory=list)
    attach_encode_s: list[float] = field(default_factory=list)
    llm_decode_s: list[float] = field(default_factory=list)

    def record_usage(self, usage: Mapping[str, Any]) -> None:
        norm = _normalize_usage(usage)
        self.prompt_tokens_total += int(norm.get("prompt", 0))
        self.completion_tokens_total += int(norm.get("completion", 0))
        self.cached_tokens_total += int(norm.get("cached", 0))

    def record_r2(
        self,
        cam: str,
        wire_bytes: int,
        visual_tokens_est: int,
        mode_decision: str,
        *,
        jpeg_payload_bytes: int | None = None,
    ) -> None:
        wb = int(wire_bytes)
        jb = int(wire_bytes if jpeg_payload_bytes is None else jpeg_payload_bytes)
        self.r2_wire_bytes += wb
        self.r2_jpeg_payload_bytes += jb
        self.r2_visual_tokens_est += int(visual_tokens_est)
        if _classify_camera(cam) == "moving":
            self.r2_moving_wire_bytes += wb
            self.r2_moving_jpeg_payload_bytes += jb
            self.r2_moving_visual_tokens_est += int(visual_tokens_est)
        else:
            self.r2_static_wire_bytes += wb
            self.r2_static_jpeg_payload_bytes += jb
            self.r2_static_visual_tokens_est += int(visual_tokens_est)
        if mode_decision:
            self.r2_mode_decisions[mode_decision] = self.r2_mode_decisions.get(mode_decision, 0) + 1

    def record_compaction(self, stats: CompactionStats, *, applied: bool = True) -> None:
        self.compaction_calls += 1
        if not applied:
            self.compactions_discarded += 1
            return
        self.compactions_applied += 1
        self.compaction_dropped_pictures += int(stats.images_evicted)
        self.compaction_downscaled_pictures += int(stats.images_downscaled)
        self.compaction_pruned_tool_turns += int(stats.tool_outputs_pruned)
        self.compaction_bytes_saved_est += int(stats.bytes_saved_est)

    def to_dict(self) -> dict[str, Any]:
        mean_ttft = round(sum(self.ttft_s) / len(self.ttft_s), 4) if self.ttft_s else 0.0
        prefix_hit_rate = (
            round(float(self.cached_tokens_total) / float(self.prompt_tokens_total), 6)
            if self.prompt_tokens_total > 0
            else 0.0
        )
        return {
            "ablation_id": self.ablation_id,
            "config": self.config,
            "r2_mode": self.r2_mode,
            "r2_wire_bytes": self.r2_wire_bytes,
            "r2_jpeg_payload_bytes": self.r2_jpeg_payload_bytes,
            "r2_visual_tokens_est": self.r2_visual_tokens_est,
            "r2_static_wire_bytes": self.r2_static_wire_bytes,
            "r2_moving_wire_bytes": self.r2_moving_wire_bytes,
            "r2_static_jpeg_payload_bytes": self.r2_static_jpeg_payload_bytes,
            "r2_moving_jpeg_payload_bytes": self.r2_moving_jpeg_payload_bytes,
            "r2_static_visual_tokens_est": self.r2_static_visual_tokens_est,
            "r2_moving_visual_tokens_est": self.r2_moving_visual_tokens_est,
            "r2_mode_decisions": dict(self.r2_mode_decisions),
            "ttft_s": [round(float(x), 4) for x in self.ttft_s],
            "mean_ttft_s": mean_ttft,
            "cached_tokens_total": self.cached_tokens_total,
            "prompt_tokens_total": self.prompt_tokens_total,
            "completion_tokens_total": self.completion_tokens_total,
            "prefix_cache_hit_rate": prefix_hit_rate,
            "stream_aborted_early": self.stream_aborted_early,
            "stream_abort_reasons": list(self.stream_abort_reasons),
            "dsl_expanded": self.dsl_expanded,
            "adaptive_escalations": self.adaptive_escalations,
            "vision_cache": dict(self.vision_cache_stats),
            "vision_warmup": dict(self.vision_warmup_stats),
            "duplex": dict(self.duplex_stats),
            "lookahead": dict(self.lookahead_stats),
            "guard": dict(self.guard_stats),
            "brain_router": dict(self.brain_router_stats),
            "stage_timings_s": {
                "sim_dispatch_s": round(sum(self.sim_dispatch_s), 4),
                "sam3_s": round(sum(self.sam3_s), 4),
                "attach_encode_s": round(sum(self.attach_encode_s), 4),
                "llm_ttft_s": round(sum(self.ttft_s), 4),
                "llm_decode_s": round(sum(self.llm_decode_s), 4),
                "sim_dispatch_calls": len(self.sim_dispatch_s),
                "sam3_calls": len(self.sam3_s),
                "attach_encode_calls": len(self.attach_encode_s),
                "llm_calls": len(self.llm_decode_s),
            },
            "compaction_stats": {
                "calls": self.compaction_calls,
                "applied": self.compactions_applied,
                "discarded": self.compactions_discarded,
                "dropped_pictures": self.compaction_dropped_pictures,
                "downscaled_pictures": self.compaction_downscaled_pictures,
                "pruned_tool_turns": self.compaction_pruned_tool_turns,
                "bytes_saved_est": self.compaction_bytes_saved_est,
            },
        }


@dataclass
class _EpisodeRuntimeState:
    cfg: HarnessConfig
    telemetry: EpisodeTelemetry
    compressor: ContextCompressor | None = None
    motion_transport: Any = None
    preencode_cache: Any = None
    prev_frames: dict[str, np.ndarray] = field(default_factory=dict)
    provisional_turn_frames: dict[str, np.ndarray] = field(default_factory=dict)
    delivered_frame_nodes: dict[int, dict[str, Any]] = field(default_factory=dict)
    live_keyframe_id_by_cam: dict[str, int | str] = field(default_factory=dict)
    provisional_keyframe_id_by_cam: dict[str, int | str] = field(default_factory=dict)
    ep_ref: Any = None
    next_frame_id: int = 10_000
    orig_dispatch_fn: Callable[..., Any] | None = None
    last_tcp_deltas: dict[str, tuple[float, float] | None] = field(default_factory=dict)
    pending_r2_commits: list[tuple[str, np.ndarray, Any, list[tuple[Any, int]]]] = field(default_factory=list)
    pending_session_frames: list[tuple[Any, Any]] = field(default_factory=list)
    raw_frames_fn: Callable[..., Any] | None = None
    active_stream_result: StreamTurnResult | None = None
    stream_call_bufs: dict[str, _StreamedCallBuf] = field(default_factory=dict)
    stream_call_bufs_by_idx: dict[int, _StreamedCallBuf] = field(default_factory=dict)
    stream_id_to_idx: dict[str, int] = field(default_factory=dict)
    duplicate_call_id_error: str | None = None
    pending_compact_snapshot: tuple[Any, ...] | None = None
    precompiled_nonstream_calls: dict[str, tuple[str, str]] = field(default_factory=dict)
    nonstream_ril_compiler: CumulativeRILCompiler | None = None
    turn_ril_compiler: CumulativeRILCompiler | None = None
    gateway_id: int | None = None
    current_turn: int = 0
    escalated_next_turn: bool = False
    turn_had_error: bool = False
    session_hooked: bool = False
    frames_hooked: bool = False
    conv_hooked: bool = False
    duplex_telemetry: DuplexTelemetry = field(default_factory=DuplexTelemetry)
    lookahead_policy: ASTLookaheadPolicy | None = None
    epoch_ctrl: EpochController | None = None
    code_as_guard: CodeAsGuard | None = None
    brain_router: TriSpeedBrainRouter | None = None
    last_tool_output: str = ""
    last_guard_aborted: bool = False
    motion_dur_ema_s: float = 0.0
    preencode_executor: ThreadPoolExecutor | None = None
    pending_preencode_futures: list[Future[Any]] = field(default_factory=list)
    warmup_manager: AsyncVisionWarmupManager | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


class FlashCUAHexaShellAdapter:
    """Non-invasive runtime adapter wrapping HexaShell Episode/Gateway/Session in memory."""

    def __init__(self, cfg: HarnessConfig, *, ablation_id: str = "") -> None:
        validate_no_forbidden_flags(cfg.to_dict())
        cfg.validate()
        self.cfg = cfg
        self.ablation_id = ablation_id
        self._installed_targets: list[tuple[Any, str, Any]] = []
        self._installed_session_hooks: list[tuple[Any, str, Any, bool]] = []
        self._ep_states: dict[int, _EpisodeRuntimeState] = {}
        self._gw_thinking: dict[int, tuple[bool, str | None, bool]] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # State lifecycle per Episode
    # ------------------------------------------------------------------

    def _get_or_create_state(self, ep: Any) -> _EpisodeRuntimeState:
        ep_id = id(ep)
        with self._lock:
            state = self._ep_states.get(ep_id)
            if state is not None:
                return state
            telemetry = EpisodeTelemetry(
                ablation_id=self.ablation_id,
                config=self.cfg.to_dict(),
                r2_mode=self.cfg.r2_mode,
            )
            compressor: ContextCompressor | None = None
            if self.cfg.idle_compress:
                try:
                    comp_params = inspect.signature(ContextCompressor.__init__).parameters
                except (TypeError, ValueError):
                    comp_params = {}
                if "batched_only" in comp_params:
                    compressor = ContextCompressor(self.cfg, batched_only=True)
                else:
                    compressor = ContextCompressor(self.cfg)
            mt = MotionTransport(self.cfg.r2_mode, quality=self.cfg.jpeg_quality)
            try:
                pec_params = inspect.signature(PreEncodeCache.__init__).parameters
            except (TypeError, ValueError):
                pec_params = {}
            pec_kw: dict[str, Any] = {
                "transport": mt,
                "canonicalize": (self.cfg.r2_mode != "full"),
                "align_32": True,
            }
            if "preserve_coords" in pec_params:
                pec_kw["preserve_coords"] = True
            pec = PreEncodeCache(**pec_kw)
            api_base, model_name, warmup_enabled = _resolve_warmup_target(ep)

            def _abort_warmup() -> bool:
                sess = getattr(ep, "session", None)
                if getattr(sess, "over", False) or getattr(ep, "finish", None) is not None:
                    return True
                dl = getattr(ep, "deadline", None)
                return isinstance(dl, (int, float)) and time.monotonic() >= float(dl)

            warmup_mgr = AsyncVisionWarmupManager(
                api_base=api_base,
                model=model_name,
                enabled=warmup_enabled,
                max_workers=2,
                timeout_s=1.5,
                abort_check_fn=_abort_warmup,
            )
            preencode_exec = (
                None
                if self._is_upstream_baseline()
                else ThreadPoolExecutor(max_workers=2, thread_name_prefix="flashcua-preenc")
            )
            epoch_ctrl = EpochController()
            lookahead_policy = ASTLookaheadPolicy(dual_arm=self.cfg.dual_arm)
            code_as_guard = CodeAsGuard(epoch_ctrl=epoch_ctrl, blocked_streak_threshold=(2 if self.cfg.dual_arm else 1))
            brain_router = TriSpeedBrainRouter(
                base_mode="off" if self.cfg.thinking_mode in ("off", "adaptive_turn1") else self.cfg.thinking_mode,
                turn0_mode="low" if self.cfg.thinking_mode == "adaptive_turn1" else "off",
                recovery_mode="low",
                deep_recovery_mode="medium",
            )
            state = _EpisodeRuntimeState(
                cfg=self.cfg,
                telemetry=telemetry,
                compressor=compressor,
                motion_transport=mt,
                preencode_cache=pec,
                ep_ref=ep,
                lookahead_policy=lookahead_policy,
                epoch_ctrl=epoch_ctrl,
                code_as_guard=code_as_guard,
                brain_router=brain_router,
                preencode_executor=preencode_exec,
                warmup_manager=warmup_mgr,
            )
            self._ep_states[ep_id] = state
            setattr(ep, "_flashcua_state", state)
            return state

    def bind_episode(self, ep: Any) -> _EpisodeRuntimeState:
        """Bind runtime state & session/conv hooks onto an Episode instance."""
        state = self._get_or_create_state(ep)
        self._hook_session(ep, state)
        self._hook_session_frames(ep, state)
        self._hook_pictures_shown(ep, state)
        self._hook_conv_trim(ep, state)
        return state

    # ------------------------------------------------------------------
    # Class-level in-memory patching & clean uninstallation
    # ------------------------------------------------------------------

    def install(
        self,
        *,
        episode_cls: type[Any] | None = None,
        gateway_cls: type[Any] | None = None,
    ) -> FlashCUAHexaShellAdapter:
        """Install in-memory hooks on HexaShell ``Episode`` and ``Gateway`` classes."""
        if self._installed_targets:
            return self
        if episode_cls is None:
            from hexashell.runtime.episode import Episode as _Episode

            episode_cls = _Episode
        if gateway_cls is None:
            from hexashell.runtime.llm import Gateway as _Gateway

            gateway_cls = _Gateway

        self._patch_attr(gateway_cls, "body", self._make_gateway_body_wrapper(gateway_cls.body))
        self._patch_attr(episode_cls, "_setup", self._make_episode_setup_wrapper(episode_cls._setup))
        self._patch_attr(episode_cls, "_loop", self._make_episode_loop_wrapper(episode_cls._loop))
        self._patch_attr(episode_cls, "_answer", self._make_episode_answer_wrapper(episode_cls._answer))
        self._patch_attr(episode_cls, "_attach", self._make_episode_attach_wrapper(episode_cls._attach))
        self._patch_attr(episode_cls, "_wrap_up", self._make_episode_wrap_up_wrapper(episode_cls._wrap_up))
        return self

    def _is_upstream_baseline(self) -> bool:
        """True for genuine unmodified serial baseline (A0_serial / use_upstream_baseline)."""
        return bool(getattr(self.cfg, "use_upstream_baseline", False)) or self.ablation_id == "A0_serial"

    def _restore_session_hook(self, target: Any, attr: str, orig: Any, had_instance_attr: bool) -> None:
        try:
            if had_instance_attr:
                setattr(target, attr, orig)
            elif hasattr(target, "__dict__") and attr in target.__dict__:
                delattr(target, attr)
        except Exception:
            pass

    def _ensure_warmup_target(self, ep: Any, state: _EpisodeRuntimeState) -> None:
        mgr = state.warmup_manager
        if mgr is None:
            return
        api_base, model_name, warmup_enabled = _resolve_warmup_target(ep)
        if not getattr(mgr, "api_base", "") and api_base:
            mgr.api_base = api_base
            if model_name and not getattr(mgr, "model", ""):
                mgr.model = model_name
            mgr.enabled = bool(warmup_enabled)

    def _shutdown_state_executors(self, state: _EpisodeRuntimeState) -> None:
        with state.lock:
            futs = list(state.pending_preencode_futures)
            state.pending_preencode_futures.clear()
        for fut in futs:
            try:
                fut.cancel()
            except Exception:
                pass
        if state.preencode_executor is not None:
            try:
                state.preencode_executor.shutdown(wait=True, cancel_futures=True)
            except TypeError:
                state.preencode_executor.shutdown(wait=True)
            state.preencode_executor = None
        if state.warmup_manager is not None:
            try:
                if callable(getattr(state.warmup_manager, "telemetry", None)):
                    state.telemetry.vision_warmup_stats = dict(state.warmup_manager.telemetry())
            except Exception:
                pass
            try:
                state.warmup_manager.shutdown(wait=False)
            except Exception:
                pass

    def uninstall(self) -> None:
        """Restore all patched class and session attributes cleanly."""
        while self._installed_session_hooks:
            target, attr, orig, had_instance_attr = self._installed_session_hooks.pop()
            self._restore_session_hook(target, attr, orig, had_instance_attr)
        while self._installed_targets:
            target, attr, orig = self._installed_targets.pop()
            setattr(target, attr, orig)
        with self._lock:
            states = list(self._ep_states.values())
            self._gw_thinking.clear()
            self._ep_states.clear()
        for st in states:
            if st.compressor is not None:
                try:
                    st.compressor.close()
                except Exception:
                    pass
            self._shutdown_state_executors(st)

    def __enter__(self) -> FlashCUAHexaShellAdapter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.uninstall()

    def _patch_attr(self, target: Any, attr: str, replacement: Any) -> None:
        orig = getattr(target, attr)
        self._installed_targets.append((target, attr, orig))
        setattr(target, attr, replacement)

    # ------------------------------------------------------------------
    # Gateway wrappers (KV-prefix & thinking discipline)
    # ------------------------------------------------------------------

    def _set_gateway_thinking(
        self,
        gateway: Any,
        enable_thinking: bool,
        effort: str | None,
    ) -> None:
        if gateway is None:
            return
        with self._lock:
            self._gw_thinking[id(gateway)] = (
                enable_thinking,
                effort,
                self.cfg.preserve_thinking,
            )
        if hasattr(gateway, "reasoning_effort"):
            gateway.reasoning_effort = effort

    def _apply_body_thinking_spec(
        self,
        body: dict[str, Any],
        *,
        enable_thinking: bool,
        effort: str | None,
        preserve: bool,
    ) -> dict[str, Any]:
        body = dict(body)
        if self.cfg.max_tokens:
            body["max_tokens"] = self.cfg.max_tokens
        if effort:
            body["reasoning_effort"] = effort
        else:
            body.pop("reasoning_effort", None)
        if not self.cfg.history_reasoning:
            # KV-prefix invariant: preserve_thinking=True keeps prior empty <think> shells intact.
            preserve = True
        ctk = dict(body.get("chat_template_kwargs") or {})
        ctk["enable_thinking"] = bool(enable_thinking)
        ctk["preserve_thinking"] = bool(preserve)
        body["chat_template_kwargs"] = ctk
        return body

    def _apply_body_thinking(self, gateway: Any, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            spec = self._gw_thinking.get(id(gateway))
        if spec is None:
            enable_thinking, effort = resolve_turn_thinking(self.cfg, 1, escalated=False)
            preserve = self.cfg.preserve_thinking
        else:
            enable_thinking, effort, preserve = spec
        return self._apply_body_thinking_spec(
            body,
            enable_thinking=enable_thinking,
            effort=effort,
            preserve=preserve,
        )

    def _make_gateway_body_wrapper(self, orig_body: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        adapter = self

        @functools.wraps(orig_body)
        def wrapped_body(gw_self: Any, messages: list[dict], tools: list[dict], tool_choice: str = "auto") -> dict[str, Any]:
            body = orig_body(gw_self, messages, tools, tool_choice)
            if adapter._is_upstream_baseline():
                return body
            return adapter._apply_body_thinking(gw_self, body)

        return wrapped_body

    def _make_episode_setup_wrapper(self, orig_setup: Callable[..., None]) -> Callable[..., None]:
        adapter = self

        @functools.wraps(orig_setup)
        def wrapped_setup(ep: Any) -> None:
            state = adapter._get_or_create_state(ep)
            if adapter._is_upstream_baseline():
                orig_setup(ep)
                return

            s = getattr(ep, "s", None)
            if s is not None:
                if hasattr(s, "history_reasoning"):
                    s.history_reasoning = adapter.cfg.history_reasoning
                if hasattr(s, "images_max"):
                    s.images_max = adapter.cfg.images_max
                if hasattr(s, "images_low"):
                    s.images_low = adapter.cfg.images_low
                if hasattr(s, "jpeg_quality"):
                    s.jpeg_quality = adapter.cfg.jpeg_quality
                if hasattr(s, "max_tokens"):
                    s.max_tokens = adapter.cfg.max_tokens

            # Hook session.dispatch BEFORE orig_setup so HexaShell's Kernel(...) binds wrapped_dispatch!
            adapter._hook_session(ep, state)
            orig_setup(ep)
            adapter._ensure_warmup_target(ep, state)

            conv = getattr(ep, "conv", None)
            if conv is not None and getattr(conv, "messages", None):
                sys_msg = conv.messages[0]
                if isinstance(sys_msg, dict) and isinstance(sys_msg.get("content"), str):
                    compacted = build_compact_system_prompt(sys_msg["content"], adapter.cfg)
                    sys_msg["content"] = compacted
                    rec = getattr(ep, "rec", None)
                    if rec is not None and hasattr(rec, "write_text") and len(conv.messages) > 1:
                        card_text = conv.messages[1].get("content", "")
                        if isinstance(card_text, list):
                            card_text = "\n".join(
                                p.get("text", "")
                                for p in card_text
                                if isinstance(p, dict) and p.get("type") == "text"
                            )
                        rec.write_text("prompt.md", compacted + "\n\n" + str(card_text))

            adapter._hook_session(ep, state)

        return wrapped_setup

    def _hook_session(self, ep: Any, state: _EpisodeRuntimeState) -> None:
        session = getattr(ep, "session", None)
        if session is None or state.session_hooked:
            return
        had_instance_attr = isinstance(getattr(session, "__dict__", None), dict) and "dispatch" in session.__dict__
        orig_dispatch = session.__dict__["dispatch"] if had_instance_attr else getattr(session, "dispatch", None)
        if not callable(orig_dispatch):
            return
        state.orig_dispatch_fn = orig_dispatch

        adapter = self

        @functools.wraps(orig_dispatch)
        def wrapped_dispatch(name: str, args: tuple, kwargs: dict) -> Any:
            is_motion = name in _MOTION_DISPATCH_OPS
            tcp_before = _extract_tcp_pose(session) if is_motion else (None, None)
            tcp_before_by_arm = _extract_tcp_poses_by_arm(session) if is_motion else {}

            # Stage-1 FlashCUA Duplex Overlap gated by ASTLookaheadPolicy:
            # only fire speculative tail prefill on safe transit/tail ops (block contact close / low-z / perception).
            tail_timer: threading.Timer | None = None
            motion_done = threading.Event()
            lookahead_ok = True
            if (
                is_motion
                and getattr(state.cfg, "duplex_tail_prefill", False)
                and getattr(state.cfg, "ast_lookahead", True)
                and state.lookahead_policy is not None
            ):
                cooldown = bool(state.epoch_ctrl is not None and state.epoch_ctrl.in_cooldown)
                dec = state.lookahead_policy.evaluate_dispatch(name, args, kwargs, cooldown_active=cooldown)
                lookahead_ok = dec.allowed
                state.telemetry.lookahead_stats = state.lookahead_policy.stats.to_dict()
            if (
                is_motion
                and lookahead_ok
                and getattr(state.cfg, "duplex_tail_prefill", False)
                and getattr(ep, "conv", None) is not None
                and state.warmup_manager is not None
            ):
                tail_delay = (
                    max(0.05, min(0.75 * state.motion_dur_ema_s, 1.2))
                    if state.motion_dur_ema_s > 0.08
                    else 0.15
                )

                def _fire_motion_overlap() -> None:
                    if motion_done.is_set():
                        return
                    try:
                        snap_msgs = copy.deepcopy(list(ep.conv.messages))
                    except Exception:
                        return
                    if not snap_msgs:
                        return
                    overlap = TailPrefillOverlap(
                        capture_fn=lambda: snap_msgs,
                        prefill_fn=lambda msgs: adapter._schedule_idle_prefix_warmup(
                            ep,
                            state,
                            msgs,
                            next_turn=max(int(getattr(ep, "turns", 0)), int(getattr(state, "current_turn", 0))) + 1,
                        ),
                        telemetry=state.duplex_telemetry,
                    )
                    overlap.trigger_async()

                tail_timer = threading.Timer(tail_delay, _fire_motion_overlap)
                tail_timer.daemon = True
                tail_timer.start()

            t_disp0 = time.perf_counter()
            try:
                res = orig_dispatch(name, args, kwargs)
            finally:
                motion_done.set()
                if tail_timer is not None:
                    tail_timer.cancel()
            t_disp = max(0.0, time.perf_counter() - t_disp0)
            if is_motion:
                state.motion_dur_ema_s = (
                    t_disp if state.motion_dur_ema_s <= 0.0 else (0.7 * state.motion_dur_ema_s + 0.3 * t_disp)
                )
                state.duplex_telemetry.exec_wall_s += t_disp
                state.telemetry.duplex_stats = state.duplex_telemetry.to_dict()
            if name in ("find", "measure", "to_world"):
                state.telemetry.sam3_s.append(t_disp)
            else:
                state.telemetry.sim_dispatch_s.append(t_disp)

            if name in _PREENCODE_DISPATCH_OPS:
                tcp_after = _extract_tcp_pose(session) if is_motion else (None, None)
                tcp_delta = _compute_tcp_delta(tcp_before, tcp_after) if is_motion else None
                tcp_after_by_arm = _extract_tcp_poses_by_arm(session) if is_motion else {}
                tcp_deltas_by_arm = _compute_tcp_deltas_by_arm(tcp_before_by_arm, tcp_after_by_arm) if is_motion else {}
                adapter._on_post_dispatch(
                    ep,
                    state,
                    name,
                    tcp_delta=tcp_delta,
                    tcp_deltas_by_arm=tcp_deltas_by_arm,
                )

            # Code-as-Guard (L0-L3, <4 ms/frame CPU physical check after motion ops)
            if (
                is_motion
                and getattr(state.cfg, "code_as_guard", False)
                and state.code_as_guard is not None
            ):
                try:
                    res_s = str(res or "")
                    if res_s:
                        state.last_tool_output = (state.last_tool_output + "\n" + res_s)[-2000:]
                    blocked_flag = bool(getattr(res, "blocked", False)) or ("BLOCKED" in res_s)
                    arm_name = "arm"
                    raw_arm = kwargs.get("arm") or (args[0] if args and isinstance(args[0], str) else None)
                    if isinstance(raw_arm, str) and raw_arm.strip().lower() in ("left", "right"):
                        arm_name = raw_arm.strip().lower()
                    elif state.cfg.dual_arm:
                        low_res = res_s.lower()
                        if "left" in low_res and "right" not in low_res:
                            arm_name = "left"
                        elif "right" in low_res and "left" not in low_res:
                            arm_name = "right"
                    hold_map: dict[str, bool] = {}
                    raw_hold = getattr(res, "holding", None)
                    if isinstance(raw_hold, bool):
                        hold_map[arm_name] = raw_hold
                    elif "(holding)" in res_s.lower():
                        hold_map[arm_name] = True
                    elif "slipped out" in res_s.lower() or "closed fully" in res_s.lower():
                        hold_map[arm_name] = False
                    cmd_open: list[str] = []
                    if name in ("gripper", "grip"):
                        open_v = kwargs.get("opening", args[1] if len(args) >= 2 else (args[0] if args else None))
                        if str(open_v).strip().lower() in ("1", "1.0", "open", "'open'", '"open"'):
                            cmd_open.append(arm_name)
                    active_delta = (
                        tcp_deltas_by_arm.get(arm_name, tcp_delta)
                        if "tcp_deltas_by_arm" in locals() and isinstance(tcp_deltas_by_arm, Mapping)
                        else tcp_delta
                    )
                    actual_mm: float | None = None
                    if active_delta is not None and active_delta[0] is not None:
                        actual_mm = float(active_delta[0]) * 1000.0
                    latest_frame = None
                    if state.prev_frames:
                        for cname, cimg in state.prev_frames.items():
                            if _classify_camera(cname) == "static":
                                latest_frame = cimg
                                break
                        if latest_frame is None:
                            latest_frame = next(iter(state.prev_frames.values()), None)
                    verdict = state.code_as_guard.check_step(
                        holding_by_arm=hold_map or None,
                        commanded_open_arms=cmd_open,
                        actual_dist_mm=actual_mm,
                        blocked=blocked_flag,
                        frame_rgb=latest_frame,
                        stage_hint=f"{name} {res_s[:120]}",
                    )
                    if verdict.triggered:
                        state.last_guard_aborted = True
                        state.turn_had_error = True
                    state.telemetry.guard_stats = state.code_as_guard.stats_dict()
                except Exception:
                    pass

            return res

        session.dispatch = wrapped_dispatch
        self._installed_session_hooks.append((session, "dispatch", orig_dispatch, had_instance_attr))
        state.session_hooked = True

    def _hook_pictures_shown(self, ep: Any, state: _EpisodeRuntimeState) -> None:
        session = getattr(ep, "session", None)
        if session is None:
            return
        had_instance_attr = isinstance(getattr(session, "__dict__", None), dict) and "pictures_shown" in session.__dict__
        orig_pics = session.__dict__["pictures_shown"] if had_instance_attr else getattr(session, "pictures_shown", None)
        if not callable(orig_pics) or getattr(orig_pics, "_flashcua_pics_wrapped", False):
            return

        adapter = self

        @functools.wraps(orig_pics)
        def wrapped_pictures_shown(*args: Any, **kwargs: Any) -> Any:
            adapter._flush_turn_r2_commits(ep, state)
            return orig_pics(*args, **kwargs)

        setattr(wrapped_pictures_shown, "_flashcua_pics_wrapped", True)
        session.pictures_shown = wrapped_pictures_shown
        self._installed_session_hooks.append((session, "pictures_shown", orig_pics, had_instance_attr))

    def _hook_session_frames(self, ep: Any, state: _EpisodeRuntimeState) -> None:
        session = getattr(ep, "session", None)
        if session is None or state.frames_hooked:
            return
        had_instance_attr = isinstance(getattr(session, "__dict__", None), dict) and "frames" in session.__dict__
        orig_frames = session.__dict__["frames"] if had_instance_attr else getattr(session, "frames", None)
        if not callable(orig_frames):
            return
        if getattr(orig_frames, "_flashcua_frames_wrapped", False):
            state.frames_hooked = True
            return

        state.raw_frames_fn = orig_frames

        @functools.wraps(orig_frames)
        def wrapped_frames(*args: Any, **kwargs: Any) -> Any:
            with state.lock:
                pending = list(state.pending_session_frames)
                state.pending_session_frames.clear()
            tail = orig_frames(*args, **kwargs)
            if not pending:
                if isinstance(tail, Mapping) and any(isinstance(v, (list, tuple)) for v in tail.values()):
                    return _merge_latest_camera_frames([tail])
                return tail
            if any(isinstance(item, (list, tuple)) for _, item in pending) or isinstance(tail, (list, tuple)):
                combined: list[Any] = []
                for _, item in pending:
                    if isinstance(item, (list, tuple)):
                        combined.extend(item)
                    elif item:
                        combined.append(item)
                if isinstance(tail, (list, tuple)):
                    combined.extend(tail)
                elif tail:
                    combined.append(tail)
                if combined and all(isinstance(x, Mapping) for x in combined):
                    return _merge_latest_camera_frames(combined)
                return combined
            chunks = [item for _, item in pending if isinstance(item, Mapping) and item]
            cur_step = getattr(session, "step", None)
            if isinstance(tail, Mapping) and tail:
                last_step, last_item = pending[-1]
                has_list_vals = any(isinstance(v, (list, tuple)) and v for v in tail.values())
                is_dup = (
                    not has_list_vals
                    and last_step == cur_step
                    and isinstance(last_item, Mapping)
                    and _mapping_same_snapshot(last_item, tail)
                )
                if not is_dup:
                    chunks.append(tail)
            if not chunks:
                if isinstance(tail, Mapping) and any(isinstance(v, (list, tuple)) for v in tail.values()):
                    return _merge_latest_camera_frames([tail])
                return tail
            return _merge_latest_camera_frames(chunks)

        setattr(wrapped_frames, "_flashcua_frames_wrapped", True)
        session.frames = wrapped_frames
        self._installed_session_hooks.append((session, "frames", orig_frames, had_instance_attr))
        state.frames_hooked = True

    def _hook_conv_trim(self, ep: Any, state: _EpisodeRuntimeState) -> None:
        conv = getattr(ep, "conv", None)
        if conv is None or state.conv_hooked:
            return
        had_instance_attr = isinstance(getattr(conv, "__dict__", None), dict) and "trim" in conv.__dict__
        orig_trim = conv.__dict__["trim"] if had_instance_attr else getattr(conv, "trim", None)
        if not callable(orig_trim):
            return
        if getattr(orig_trim, "_flashcua_trim_wrapped", False):
            state.conv_hooked = True
            return

        adapter = self

        @functools.wraps(orig_trim)
        def wrapped_trim(*args: Any, **kwargs: Any) -> Any:
            pictures = getattr(conv, "pictures", None)
            before_pic_kinds = (
                {num: str(getattr(pic, "kind", "") or "") for num, pic in pictures.items()}
                if isinstance(pictures, Mapping)
                else {}
            )
            before_live_kinds = _conv_live_camera_kinds(conv)
            dropped = orig_trim(*args, **kwargs)
            setattr(conv, "_flashcua_conv_rev", int(getattr(conv, "_flashcua_conv_rev", 0)) + 1)
            if dropped:
                setattr(conv, "_flashcua_trim_rev", int(getattr(conv, "_flashcua_trim_rev", 0)) + 1)
                adapter._invalidate_trimmed_cameras(
                    conv,
                    state,
                    dropped,
                    before_pic_kinds=before_pic_kinds,
                    before_live_kinds=before_live_kinds,
                )
            return dropped

        setattr(wrapped_trim, "_flashcua_trim_wrapped", True)
        conv.trim = wrapped_trim
        self._installed_session_hooks.append((conv, "trim", orig_trim, had_instance_attr))
        for mut_name in ("assistant", "user", "tool"):
            had_m = isinstance(getattr(conv, "__dict__", None), dict) and mut_name in conv.__dict__
            orig_m = conv.__dict__[mut_name] if had_m else getattr(conv, mut_name, None)
            if callable(orig_m) and not getattr(orig_m, "_flashcua_rev_wrapped", False):
                def _make_mut_wrapper(fn: Callable[..., Any]) -> Callable[..., Any]:
                    @functools.wraps(fn)
                    def _wrapped_mut(*a: Any, **kw: Any) -> Any:
                        out = fn(*a, **kw)
                        setattr(conv, "_flashcua_conv_rev", int(getattr(conv, "_flashcua_conv_rev", 0)) + 1)
                        return out

                    setattr(_wrapped_mut, "_flashcua_rev_wrapped", True)
                    return _wrapped_mut

                wrapped_m = _make_mut_wrapper(orig_m)
                setattr(conv, mut_name, wrapped_m)
                self._installed_session_hooks.append((conv, mut_name, orig_m, had_m))
        state.conv_hooked = True

    def _invalidate_trimmed_cameras(
        self,
        conv: Any,
        state: _EpisodeRuntimeState,
        dropped: Any,
        *,
        before_pic_kinds: Mapping[Any, str],
        before_live_kinds: set[str],
    ) -> None:
        trimmed_cams: set[str] = set()
        items = dropped if isinstance(dropped, (list, tuple, set)) else [dropped]
        with state.lock:
            tracked_cams = set(state.prev_frames.keys())
        cache_prev = getattr(state.preencode_cache, "_prev_frames", None)
        if isinstance(cache_prev, Mapping):
            tracked_cams.update(str(k) for k in cache_prev.keys())

        for item in items:
            matched_kind = _lookup_picture(before_pic_kinds, item)
            if isinstance(matched_kind, str) and matched_kind:
                trimmed_cams.add(matched_kind)
            elif hasattr(item, "kind") and getattr(item, "kind", None):
                trimmed_cams.add(str(getattr(item, "kind")))
            elif isinstance(item, str):
                for cam in tracked_cams:
                    if cam and cam in item:
                        trimmed_cams.add(cam)

        after_live_kinds = _conv_live_camera_kinds(conv)
        for cam in before_live_kinds - after_live_kinds:
            if cam:
                trimmed_cams.add(cam)
        if after_live_kinds or isinstance(getattr(conv, "pictures", None), Mapping):
            for cam in tracked_cams:
                if cam and cam not in after_live_kinds:
                    trimmed_cams.add(cam)

        if not trimmed_cams:
            # Mock conv.trim() without pictures/_live metadata: defensively invalidate tracked cameras.
            trimmed_cams.update(cam for cam in tracked_cams if cam)

        for cam in trimmed_cams:
            if state.preencode_cache is not None and hasattr(state.preencode_cache, "invalidate"):
                state.preencode_cache.invalidate(cam)
            with state.lock:
                state.prev_frames.pop(cam, None)
                state.provisional_turn_frames.pop(cam, None)
                state.live_keyframe_id_by_cam.pop(cam, None)
                state.provisional_keyframe_id_by_cam.pop(cam, None)
                for fid_rm in [k for k, v in state.delivered_frame_nodes.items() if v.get("cam") == cam]:
                    state.delivered_frame_nodes.pop(fid_rm, None)

    def _on_post_dispatch(
        self,
        ep: Any,
        state: _EpisodeRuntimeState,
        op_name: str,
        *,
        tcp_delta: tuple[float, float] | None,
        tcp_deltas_by_arm: Mapping[str, tuple[float, float]] | None = None,
    ) -> None:
        # 1. Start idle-time context compression asynchronously on a deep snapshot during motion idle windows.
        if (
            op_name in _MOTION_DISPATCH_OPS
            and state.compressor is not None
            and getattr(ep, "conv", None) is not None
        ):
            self._sync_idle_compaction(ep, state)
            snap = copy.deepcopy(list(ep.conv.messages))
            orig_sig = _messages_prefix_sig(snap)
            conv_rev = int(getattr(ep.conv, "_flashcua_conv_rev", 0))
            trim_rev = int(getattr(ep.conv, "_flashcua_trim_rev", 0))
            state.pending_compact_snapshot = (conv_rev, trim_rev, len(snap), orig_sig, snap)
            active_turn = max(int(getattr(ep, "turns", 0)), int(getattr(state, "current_turn", 0)))
            next_turn_val = active_turn + 1
            sched_kwargs: dict[str, Any] = {
                "current_turn": max(1, active_turn),
                "r2_mode": state.cfg.r2_mode,
            }
            try:
                sched_params = inspect.signature(state.compressor.schedule_idle_compact).parameters
            except (TypeError, ValueError):
                sched_params = {}
            if "batched_only" in sched_params:
                sched_kwargs["batched_only"] = True
            conv_pics = getattr(ep.conv, "pictures", None)
            if isinstance(conv_pics, Mapping):
                pinned_ids: set[int] = set()
                pic_meta: dict[int, dict[str, Any]] = {}
                for pnum, pobj in conv_pics.items():
                    if not isinstance(pnum, int) or isinstance(pnum, bool):
                        try:
                            pid_int = int(pnum)
                        except (TypeError, ValueError):
                            continue
                    else:
                        pid_int = pnum
                    is_pin = bool(getattr(pobj, "pinned", False))
                    if is_pin:
                        pinned_ids.add(pid_int)
                    pic_meta[pid_int] = {
                        "pinned": is_pin,
                        "kind": str(getattr(pobj, "kind", "") or ""),
                        "frame_id": getattr(pobj, "_flashcua_frame_id", pid_int),
                        "parent_frame_id": getattr(pobj, "_flashcua_parent_frame_id", None),
                        "view_type": str(getattr(pobj, "_flashcua_view_type", "") or "full"),
                    }
                if "pinned_picture_ids" in sched_params:
                    sched_kwargs["pinned_picture_ids"] = pinned_ids
                if "picture_metadata" in sched_params:
                    sched_kwargs["picture_metadata"] = pic_meta
            try:
                comp_future = state.compressor.schedule_idle_compact(snap, **sched_kwargs)
            except Exception:
                state.pending_compact_snapshot = None
                raise
            if comp_future is not None and hasattr(comp_future, "add_done_callback"):
                def _on_compact_done(
                    fut: Future[Any],
                    *,
                    _snap: list[dict[str, Any]] = snap,
                    _nt: int = next_turn_val,
                ) -> None:
                    if fut.cancelled():
                        return
                    try:
                        cstats = fut.result()
                    except Exception:
                        return
                    if cstats is None or not bool(getattr(cstats, "batch_triggered", False)):
                        return
                    self._schedule_idle_prefix_warmup(ep, state, _snap, next_turn=_nt)

                comp_future.add_done_callback(_on_compact_done)

        # 2. Pre-encode current camera frames + schedule non-blocking vLLM ViT warmup across all accelerated modes.
        if state.motion_transport is None:
            return
        session = getattr(ep, "session", None)
        frames_fn = state.raw_frames_fn if callable(state.raw_frames_fn) else getattr(session, "frames", None)
        if not callable(frames_fn):
            return
        try:
            raw_frames = frames_fn()
        except Exception:
            return
        if not raw_frames:
            return

        cur_step = getattr(session, "step", None)
        should_buffer = (
            isinstance(raw_frames, (list, tuple))
            or op_name in _MOTION_DISPATCH_OPS
            or (isinstance(raw_frames, Mapping) and any(isinstance(v, list) and v for v in raw_frames.values()))
        )
        if should_buffer:
            with state.lock:
                state.pending_session_frames.append((cur_step, raw_frames))

        latest_map: Mapping[Any, Any] | None = None
        if isinstance(raw_frames, Mapping):
            latest_map = raw_frames
        elif isinstance(raw_frames, (list, tuple)):
            for item in reversed(raw_frames):
                if isinstance(item, Mapping):
                    latest_map = item
                    break
        if not latest_map:
            return

        self._submit_camera_map_preencode(
            ep,
            state,
            latest_map,
            tcp_delta=tcp_delta,
            tcp_deltas_by_arm=tcp_deltas_by_arm,
            step_id=cur_step,
        )

    def _submit_camera_map_preencode(
        self,
        ep: Any,
        state: _EpisodeRuntimeState,
        latest_map: Mapping[Any, Any],
        *,
        tcp_delta: tuple[float, float] | None = None,
        tcp_deltas_by_arm: Mapping[str, tuple[float, float]] | None = None,
        step_id: int | str | None = None,
    ) -> None:
        if state.motion_transport is None:
            return
        self._ensure_warmup_target(ep, state)
        cam_frames: list[tuple[str, np.ndarray]] = []
        for cam, val in latest_map.items():
            img = val[-1] if isinstance(val, list) and val else val
            if isinstance(img, np.ndarray):
                cam_frames.append((str(cam), img.copy()))
        if not cam_frames:
            return

        def _bg_prepare_cam(cam_name: str, frame_arr: np.ndarray) -> None:
            cam_tcp_delta = _select_tcp_delta_for_cam(cam_name, tcp_deltas_by_arm, tcp_delta)
            pkt = self._preencode_camera_frame(
                state,
                cam_name,
                frame_arr,
                tcp_delta=cam_tcp_delta,
                step_id=step_id,
            )
            mgr = state.warmup_manager
            if mgr is None or not getattr(mgr, "enabled", False) or pkt is None:
                return
            pkt_dec = str(getattr(pkt, "mode_decision", "") or "")
            if pkt_dec == "skip":
                return
            pkt_views = getattr(pkt, "views", None)
            if not isinstance(pkt_views, (list, tuple)) or not pkt_views:
                return
            view_urls: list[str] = []
            for view in pkt_views:
                jb = getattr(view, "jpeg_bytes", None)
                if isinstance(jb, (bytes, bytearray)) and jb:
                    view_urls.append("data:image/jpeg;base64," + base64.b64encode(bytes(jb)).decode("ascii"))
            if not view_urls:
                return
            mgr.schedule_image_warmup(
                image_b64_urls_by_cam={cam_name: view_urls},
            )

        executor = state.preencode_executor
        if executor is not None:
            new_futs: list[Future[Any]] = []
            for cam_name, frame_arr in cam_frames:
                try:
                    new_futs.append(executor.submit(_bg_prepare_cam, cam_name, frame_arr))
                except RuntimeError:
                    _bg_prepare_cam(cam_name, frame_arr)
            if new_futs:
                with state.lock:
                    state.pending_preencode_futures = [
                        f for f in state.pending_preencode_futures if not f.done()
                    ] + new_futs
        else:
            for cam_name, frame_arr in cam_frames:
                _bg_prepare_cam(cam_name, frame_arr)

    def _preencode_camera_frame(
        self,
        state: _EpisodeRuntimeState,
        cam: str,
        image: np.ndarray,
        *,
        tcp_delta: tuple[float, float] | None = None,
        step_id: int | str | None = None,
    ) -> Any:
        if state.motion_transport is None:
            return None
        cam_kind = _classify_camera(cam)
        with state.lock:
            provisional_prev = (
                state.provisional_turn_frames[cam]
                if cam in state.provisional_turn_frames
                else state.prev_frames.get(cam)
            )
        if state.preencode_cache is not None and hasattr(state.preencode_cache, "preencode"):
            packet = state.preencode_cache.preencode(
                cam,
                image,
                step_id=step_id,
                camera_kind=cam_kind,
                tcp_delta=tcp_delta,
                prev_frame=provisional_prev,
            )
        else:
            packet = state.motion_transport.encode_observation(
                cam,
                image,
                camera_kind=cam_kind,
                tcp_delta=tcp_delta,
                prev_frame=provisional_prev,
            )
        with state.lock:
            state.last_tcp_deltas[cam] = tcp_delta
        return packet

    # ------------------------------------------------------------------
    # R2 image attachment hook (Episode._attach)
    # ------------------------------------------------------------------

    def _make_episode_attach_wrapper(self, orig_attach: Callable[..., None]) -> Callable[..., None]:
        adapter = self

        @functools.wraps(orig_attach)
        def wrapped_attach(ep: Any, kind: str, image: np.ndarray, caption: str) -> None:
            state = adapter._get_or_create_state(ep)
            t_att0 = time.perf_counter()
            try:
                if adapter._is_upstream_baseline() or state.motion_transport is None or not isinstance(image, np.ndarray):
                    pics = getattr(ep, "turn_pictures", None)
                    before_len = len(pics) if isinstance(pics, list) else 0
                    orig_attach(ep, kind, image, caption)
                    if isinstance(image, np.ndarray) and isinstance(pics, list):
                        new_pics = pics[before_len:]
                        if new_pics:
                            vis_tok = _visual_tokens_for_image(image)
                            full_pkt = types.SimpleNamespace(
                                mode_decision="keyframe",
                                views=new_pics,
                                visual_tokens_est=vis_tok,
                            )
                            state.pending_r2_commits.append(
                                (kind, image.copy(), full_pkt, [(p, vis_tok) for p in new_pics])
                            )
                    return

                with state.lock:
                    pending_futs = list(state.pending_preencode_futures)
                    state.pending_preencode_futures.clear()
                for fut in pending_futs:
                    try:
                        fut.result(timeout=0.05)
                    except Exception:
                        pass

                with state.lock:
                    tcp_delta = state.last_tcp_deltas.pop(kind, None)
                    provisional_prev = (
                        state.provisional_turn_frames[kind]
                        if kind in state.provisional_turn_frames
                        else state.prev_frames.get(kind)
                    )

                packet = None
                if state.preencode_cache is not None and hasattr(state.preencode_cache, "get_or_encode"):
                    packet = state.preencode_cache.get_or_encode(
                        kind,
                        image,
                        step_id=getattr(getattr(ep, "session", None), "step", None),
                        camera_kind=_classify_camera(kind),
                        tcp_delta=tcp_delta,
                        prev_frame=provisional_prev,
                        commit_history=False,
                    )
                else:
                    packet = state.motion_transport.encode_observation(
                        kind,
                        image,
                        camera_kind=_classify_camera(kind),
                        tcp_delta=tcp_delta,
                        prev_frame=provisional_prev,
                    )

                decision = str(getattr(packet, "mode_decision", "keyframe") or "keyframe")
                views = list(getattr(packet, "views", []) or [])
                if decision == "skip" or not views:
                    state.pending_r2_commits.append((kind, image.copy(), packet, []))
                    return

                conv = getattr(ep, "conv", None)
                rec = getattr(ep, "rec", None)
                turn_pics = getattr(ep, "turn_pictures", None)
                if conv is None or turn_pics is None:
                    orig_attach(ep, kind, image, caption)
                    return

                attached_items: list[tuple[Any, int]] = []
                with state.lock:
                    parent_kf_id = (
                        state.provisional_keyframe_id_by_cam.get(kind)
                        if kind in state.provisional_keyframe_id_by_cam
                        else state.live_keyframe_id_by_cam.get(kind)
                    )
                view_type = (
                    "delta_roi"
                    if decision == "delta_roi"
                    else ("foveated" if decision == "foveated" else "keyframe")
                )
                for view in views:
                    jpeg_bytes = getattr(view, "jpeg_bytes", None)
                    view_caption = getattr(view, "caption", None) or caption
                    if jpeg_bytes is None and isinstance(view, (tuple, list)) and len(view) >= 2:
                        jpeg_bytes, view_caption = view[0], view[1] or caption
                    if not jpeg_bytes:
                        continue
                    pic_caption = (
                        caption
                        if state.cfg.r2_mode == "full"
                        else (f"{caption} ({view_caption})" if view_caption != caption else caption)
                    )
                    pic = _make_preencoded_picture(
                        conv,
                        jpeg_bytes,
                        pic_caption,
                        kind=kind,
                    )
                    with state.lock:
                        fid = getattr(pic, "number", None)
                        if not isinstance(fid, int) or isinstance(fid, bool) or fid in state.delivered_frame_nodes:
                            state.next_frame_id += 1
                            fid = state.next_frame_id
                        p_fid = parent_kf_id if view_type == "delta_roi" else None
                        setattr(pic, "_flashcua_frame_id", fid)
                        setattr(pic, "_flashcua_parent_frame_id", p_fid)
                        setattr(pic, "_flashcua_view_type", view_type)
                        state.delivered_frame_nodes[fid] = {
                            "frame_id": fid,
                            "parent_frame_id": p_fid,
                            "view_type": view_type,
                            "cam": kind,
                            "pic_obj": pic,
                        }
                        if view_type in ("keyframe", "full"):
                            state.provisional_keyframe_id_by_cam[kind] = fid
                        else:
                            state.provisional_keyframe_id_by_cam.pop(kind, None)
                    if rec is not None and hasattr(rec, "picture"):
                        pic.file = rec.picture(pic.number, pic.kind, pic.data)
                    turn_pics.append(pic)
                    vw = int(getattr(view, "width", 0) or 0)
                    vh = int(getattr(view, "height", 0) or 0)
                    vis_tok = estimate_visual_tokens(vw, vh) if vw > 0 and vh > 0 else 0
                    attached_items.append((pic, vis_tok))
                if attached_items:
                    with state.lock:
                        state.provisional_turn_frames[kind] = image.copy()
                state.pending_r2_commits.append((kind, image.copy(), packet, attached_items))
            finally:
                state.telemetry.attach_encode_s.append(max(0.0, time.perf_counter() - t_att0))

        return wrapped_attach

    def _flush_turn_r2_commits(self, ep: Any, state: _EpisodeRuntimeState) -> None:
        """Apply latest-8 retention, repair missing references/skips, record telemetry, and commit history."""
        pending = list(state.pending_r2_commits)
        state.pending_r2_commits.clear()
        with state.lock:
            state.provisional_turn_frames.clear()
            state.provisional_keyframe_id_by_cam.clear()
        if not pending:
            return
        t_fl0 = time.perf_counter()
        turn_pics = getattr(ep, "turn_pictures", None)
        if not self._is_upstream_baseline() and isinstance(turn_pics, list) and len(turn_pics) > PICTURES_PER_TURN:
            turn_pics[:] = turn_pics[-PICTURES_PER_TURN:]

        conv = getattr(ep, "conv", None)
        rec = getattr(ep, "rec", None)
        conv_pictures = getattr(conv, "pictures", None)
        has_conv_history = isinstance(conv_pictures, Mapping) and bool(conv_pictures)
        live_kinds = _conv_live_camera_kinds(conv) if has_conv_history else set()
        live_frame_ids = _conv_live_frame_ids(conv) if has_conv_history else set()
        with state.lock:
            prior_prev_cams = set(state.prev_frames.keys())
            prior_kf_ids = dict(state.live_keyframe_id_by_cam)

        has_prior_ref: dict[str, bool] = {}
        for kind, _, _, _ in pending:
            if kind not in has_prior_ref:
                in_prev = kind in prior_prev_cams
                in_conv = (kind in live_kinds) if has_conv_history else True
                prior_kf = prior_kf_ids.get(kind)
                if has_conv_history and live_frame_ids and prior_kf is not None:
                    in_conv = in_conv and (prior_kf in live_frame_ids)
                has_prior_ref[kind] = in_prev and in_conv

        entries: list[dict[str, Any]] = [
            {
                "kind": kind,
                "image": image,
                "packet": packet,
                "decision": str(getattr(packet, "mode_decision", "keyframe") or "keyframe"),
                "views": list(getattr(packet, "views", []) or []),
                "attached_items": list(attached_items or []),
            }
            for kind, image, packet, attached_items in pending
        ]

        # Converge latest-8 retention & missing-reference repairs (orphaned delta_roi, partial foveated, and trimmed skips).
        if state.cfg.r2_mode != "full" and state.motion_transport is not None and not self._is_upstream_baseline():
            max_passes = len(entries) + 2
            for _ in range(max_passes):
                retained_ids = {id(p) for p in (turn_pics[-PICTURES_PER_TURN:] if turn_pics else [])}
                cam_dropped_earlier: set[str] = set()
                cam_intact_in_turn: set[str] = set()
                intact_turn_frame_ids: set[int] = set()
                changed = False
                for idx_e, ent in enumerate(entries):
                    kind = ent["kind"]
                    decision = ent["decision"]
                    views = ent["views"]
                    attached_items = ent["attached_items"]
                    ref_survived = (kind in cam_intact_in_turn) or (
                        (kind not in cam_dropped_earlier) and has_prior_ref.get(kind, False)
                    )
                    if decision == "delta_roi" and attached_items:
                        # Exact parent_frame_id dependency closure check (P1-17).
                        req_parent_id = getattr(attached_items[0][0], "_flashcua_parent_frame_id", None)
                        if req_parent_id is not None:
                            parent_live = (
                                (req_parent_id in intact_turn_frame_ids)
                                or (
                                    (kind not in cam_dropped_earlier)
                                    and (not has_conv_history or not live_frame_ids or req_parent_id in live_frame_ids)
                                )
                            )
                            ref_survived = ref_survived and parent_live
                    if decision == "skip" or not attached_items:
                        later_retained = sum(
                            1
                            for later in entries[idx_e + 1 :]
                            for p, _ in later["attached_items"]
                            if id(p) in retained_ids
                        )
                        if not ref_survived and later_retained < PICTURES_PER_TURN and isinstance(turn_pics, list):
                            later_pic_ids = {
                                id(p)
                                for later in entries[idx_e + 1 :]
                                for p, _ in later["attached_items"]
                            }
                            regen_skip = _insert_missing_skip_keyframe(
                                ep,
                                state,
                                kind,
                                ent["image"],
                                turn_pics,
                                later_pic_ids=later_pic_ids,
                                conv=conv,
                                rec=rec,
                            )
                            if regen_skip is not None:
                                new_pic, new_vis_tok, kf_pkt = regen_skip
                                _tag_keyframe_node(state, kind, new_pic)
                                ent["attached_items"] = [(new_pic, new_vis_tok)]
                                ent["views"] = list(getattr(kf_pkt, "views", []) or [])
                                ent["packet"] = kf_pkt
                                ent["decision"] = "keyframe"
                                changed = True
                                break
                        continue

                    kept_items = [(p, vt) for (p, vt) in attached_items if id(p) in retained_ids]
                    if not kept_items:
                        cam_dropped_earlier.add(kind)
                        cam_intact_in_turn.discard(kind)
                        continue
                    was_partial = len(kept_items) < len(views)
                    if was_partial:
                        cam_dropped_earlier.add(kind)
                    if (decision == "delta_roi" and not ref_survived) or (decision == "foveated" and was_partial):
                        regen = _regenerate_orphaned_keyframe(
                            ep,
                            state,
                            kind,
                            ent["image"],
                            kept_items,
                            turn_pics,
                            retained_ids,
                            conv=conv,
                            rec=rec,
                        )
                        if regen is not None:
                            new_pic, new_vis_tok, kf_pkt = regen
                            _tag_keyframe_node(state, kind, new_pic)
                            ent["attached_items"] = [(new_pic, new_vis_tok)]
                            ent["views"] = list(getattr(kf_pkt, "views", []) or [])
                            ent["packet"] = kf_pkt
                            ent["decision"] = "keyframe"
                            was_partial = False
                            changed = True
                            break
                    if not was_partial:
                        cam_intact_in_turn.add(kind)
                        cam_dropped_earlier.discard(kind)
                        for kp, _ in kept_items:
                            kfid = getattr(kp, "_flashcua_frame_id", None)
                            if isinstance(kfid, int):
                                intact_turn_frame_ids.add(kfid)
                if not changed:
                    break

        retained_ids = {id(p) for p in (turn_pics[-PICTURES_PER_TURN:] if turn_pics else [])}
        for ent in entries:
            kind = ent["kind"]
            image = ent["image"]
            packet = ent["packet"]
            decision = ent["decision"]
            views = ent["views"]
            attached_items = ent["attached_items"]
            if decision == "skip" or not attached_items:
                state.telemetry.record_r2(kind, 0, 0, decision)
                continue
            kept_items = [(p, vt) for (p, vt) in attached_items if id(p) in retained_ids]
            if not kept_items:
                state.telemetry.record_r2(kind, 0, 0, decision)
                continue

            was_partial = len(kept_items) < len(views)
            transmitted_bytes = 0
            jpeg_payload_bytes = 0
            pkt_jpeg_attr = getattr(packet, "jpeg_payload_bytes", None)
            all_raw_bytes = all(isinstance(getattr(p, "data", None), (bytes, bytearray)) for p, _ in kept_items)
            for p, _ in kept_items:
                data_bytes = getattr(p, "data", None)
                if isinstance(data_bytes, (bytes, bytearray)):
                    b_len = len(data_bytes)
                    jpeg_payload_bytes += b_len
                    w_attr = getattr(p, "wire_size", None)
                    if isinstance(w_attr, int) and not isinstance(w_attr, bool) and w_attr > 0:
                        transmitted_bytes += w_attr
                    else:
                        url_attr = getattr(p, "url", None)
                        if isinstance(url_attr, str) and url_attr:
                            transmitted_bytes += len(url_attr.encode("utf-8"))
                        else:
                            transmitted_bytes += estimate_data_uri_wire_bytes(b_len)
                else:
                    w_len = int(getattr(p, "wire_size", 0) or 0)
                    jpeg_payload_bytes += w_len
                    transmitted_bytes += w_len
            if (
                not all_raw_bytes
                and isinstance(pkt_jpeg_attr, int)
                and not isinstance(pkt_jpeg_attr, bool)
                and pkt_jpeg_attr >= 0
                and len(kept_items) == len(views)
            ):
                jpeg_payload_bytes = pkt_jpeg_attr
            transmitted_vis_tokens = sum(vt for _, vt in kept_items)
            if transmitted_bytes > 0 and transmitted_vis_tokens == 0:
                transmitted_vis_tokens = int(getattr(packet, "visual_tokens_est", 0) or 0)
            # Only advance reference history when ALL views of this packet survived intact in latest-8.
            if (
                not was_partial
                and state.cfg.r2_mode != "full"
                and state.motion_transport is not None
                and not self._is_upstream_baseline()
                and len(kept_items) == len(views)
                and len(kept_items) > 0
            ):
                if state.preencode_cache is not None and hasattr(state.preencode_cache, "commit_delivered"):
                    cur_step = getattr(getattr(ep, "session", None), "step", None)
                    try:
                        cparams = inspect.signature(state.preencode_cache.commit_delivered).parameters
                    except (TypeError, ValueError):
                        cparams = {}
                    ckw: dict[str, Any] = {}
                    if "packet" in cparams:
                        ckw["packet"] = packet
                    if "step_id" in cparams:
                        ckw["step_id"] = cur_step
                    state.preencode_cache.commit_delivered(kind, image, **ckw)
                with state.lock:
                    if decision == "delta_roi" and len(views) == 1:
                        crop_box = getattr(views[0], "crop_box", None)
                        prev_comp = state.prev_frames.get(kind)
                        if (
                            crop_box is not None
                            and len(crop_box) == 4
                            and prev_comp is not None
                            and prev_comp.shape == image.shape
                        ):
                            x0, y0, x1, y1 = [int(c) for c in crop_box]
                            updated = prev_comp.copy()
                            updated[y0:y1, x0:x1] = image[y0:y1, x0:x1]
                            state.prev_frames[kind] = updated
                    elif decision in ("keyframe", "full"):
                        state.prev_frames[kind] = image.copy()
                        first_kept = kept_items[0][0]
                        kfid = getattr(first_kept, "_flashcua_frame_id", None)
                        if isinstance(kfid, int):
                            state.live_keyframe_id_by_cam[kind] = kfid
            state.telemetry.record_r2(
                kind,
                transmitted_bytes,
                transmitted_vis_tokens,
                decision,
                jpeg_payload_bytes=jpeg_payload_bytes,
            )
        state.telemetry.attach_encode_s.append(max(0.0, time.perf_counter() - t_fl0))

    # ------------------------------------------------------------------
    # Episode._loop & single-execution streaming interception
    # ------------------------------------------------------------------

    def _sync_idle_compaction(self, ep: Any, state: _EpisodeRuntimeState) -> None:
        if state.compressor is None or getattr(ep, "conv", None) is None:
            return
        stats = state.compressor.await_if_running()
        pending = state.pending_compact_snapshot
        state.pending_compact_snapshot = None
        if stats is None:
            return
        merged_snapshot = True
        if pending is not None:
            cur_msgs = list(ep.conv.messages)
            cur_rev = int(getattr(ep.conv, "_flashcua_conv_rev", 0))
            cur_trim_rev = int(getattr(ep.conv, "_flashcua_trim_rev", 0))
            if len(pending) == 5:
                snap_rev, snap_trim_rev, snap_len, orig_sig, snap = pending
                prefix_matches = (
                    cur_trim_rev == snap_trim_rev
                    and not (cur_rev != snap_rev and len(cur_msgs) == snap_len)
                    and len(cur_msgs) >= snap_len
                    and _messages_prefix_sig(cur_msgs[:snap_len]) == orig_sig
                )
            elif len(pending) == 4:
                snap_rev, snap_len, orig_sig, snap = pending
                prefix_matches = (
                    not (cur_rev != snap_rev and len(cur_msgs) == snap_len)
                    and len(cur_msgs) >= snap_len
                    and _messages_prefix_sig(cur_msgs[:snap_len]) == orig_sig
                )
            elif len(pending) == 3:
                snap_len, orig_sig, snap = pending
                prefix_matches = (
                    len(cur_msgs) >= snap_len
                    and _messages_prefix_sig(cur_msgs[:snap_len]) == orig_sig
                )
            else:
                snap_len, snap = pending
                prefix_matches = len(cur_msgs) >= snap_len
            if prefix_matches:
                ep.conv.messages = snap + list(cur_msgs[snap_len:])
                setattr(ep.conv, "_flashcua_conv_rev", int(getattr(ep.conv, "_flashcua_conv_rev", 0)) + 1)
            else:
                merged_snapshot = False
        state.telemetry.record_compaction(stats, applied=merged_snapshot)
        if not merged_snapshot:
            if state.preencode_cache is not None and hasattr(state.preencode_cache, "invalidate"):
                state.preencode_cache.invalidate(None)
            with state.lock:
                state.prev_frames.clear()
                state.provisional_turn_frames.clear()
                state.live_keyframe_id_by_cam.clear()
                state.provisional_keyframe_id_by_cam.clear()
                state.delivered_frame_nodes.clear()
            return
        _sync_conv_live_pictures(ep.conv)
        ep._counted = None
        evicted_cams = list(getattr(stats, "evicted_cams", ()) or ())
        evicted_fids_raw = list(getattr(stats, "evicted_frame_ids", ()) or ())
        invalidated = self._invalidate_evicted_camera_refs(
            state,
            evicted_cams=evicted_cams,
            evicted_frame_ids=evicted_fids_raw,
            ep=ep,
        )
        if not invalidated and getattr(stats, "images_evicted", 0) > 0:
            # Fallback if CompactionStats lacks evicted_cams: invalidate cameras absent from live window.
            live_refs = list(getattr(ep.conv, "_live", []) or [])
            conv_pics = getattr(ep.conv, "pictures", None)
            live_kinds: set[str] = set()
            for n in live_refs:
                pic_obj = _lookup_picture(conv_pics, n)
                if pic_obj is not None:
                    k = str(getattr(pic_obj, "kind", "") or "")
                    if k:
                        live_kinds.add(k)
                elif hasattr(n, "kind"):
                    k = str(getattr(n, "kind", "") or "")
                    if k:
                        live_kinds.add(k)
            with state.lock:
                missing_cams = [c for c in state.prev_frames if c not in live_kinds]
            if missing_cams:
                self._invalidate_evicted_camera_refs(state, evicted_cams=missing_cams, ep=ep)

    def _schedule_idle_prefix_warmup(
        self,
        ep: Any,
        state: _EpisodeRuntimeState,
        compacted_msgs: list[dict[str, Any]],
        *,
        next_turn: int,
    ) -> None:
        if getattr(getattr(ep, "session", None), "over", False) or getattr(ep, "finish", None) is not None:
            return
        self._ensure_warmup_target(ep, state)
        mgr = state.warmup_manager
        if mgr is None or not getattr(mgr, "enabled", False):
            return
        enable_thinking, effort = resolve_turn_thinking(
            state.cfg,
            next_turn,
            escalated=state.escalated_next_turn,
        )
        use_raw_no_tools = bool(
            state.cfg.enable_ril_dsl and getattr(state.cfg, "raw_flashcua_no_tools", False)
        )
        req_tools = [] if use_raw_no_tools else list(getattr(ep, "tools", []) or [])
        wire_msgs = _wire_from_snapshot(getattr(ep, "conv", None), copy.deepcopy(compacted_msgs))
        gw = getattr(ep, "gateway", None) or getattr(ep, "gw", None)
        if gw is not None and callable(getattr(gw, "body", None)):
            try:
                warm_body = gw.body(wire_msgs, req_tools, "auto")
            except TypeError:
                warm_body = gw.body(wire_msgs, req_tools)
        else:
            warm_body = {
                "model": getattr(mgr, "model", "") or getattr(getattr(ep, "s", None), "model", ""),
                "messages": wire_msgs,
                **({"tools": req_tools, "tool_choice": "auto"} if req_tools else {}),
            }
        warm_body = self._apply_body_thinking_spec(
            warm_body,
            enable_thinking=enable_thinking,
            effort=effort,
            preserve=state.cfg.preserve_thinking,
        )
        warm_body["max_tokens"] = 1
        warm_body["stream"] = False
        warm_body.pop("stream_options", None)
        mgr.schedule_prefix_warmup(payload=warm_body)

    def _invalidate_evicted_camera_refs(
        self,
        state: _EpisodeRuntimeState,
        *,
        evicted_cams: Sequence[str] = (),
        evicted_frame_ids: Sequence[Any] = (),
        ep: Any | None = None,
    ) -> list[str]:
        """Invalidate any camera whose live keyframe or referenced parent_frame_id was evicted."""
        cams_to_invalidate: set[str] = {str(c) for c in (evicted_cams or ()) if c}
        evicted_fids: set[Any] = set()
        for efid in (evicted_frame_ids or ()):
            if efid is None:
                continue
            evicted_fids.add(efid)
            evicted_fids.add(str(efid))
            try:
                evicted_fids.add(int(efid))
            except (TypeError, ValueError):
                pass

        ep_obj = ep if ep is not None else getattr(state, "ep_ref", None)
        conv = getattr(ep_obj, "conv", None) if ep_obj is not None else None
        live_frame_ids = _conv_live_frame_ids(conv) if conv is not None else set()

        def _cam_from_pic_obj(obj: Any) -> str | None:
            if obj is None:
                return None
            k = str(getattr(obj, "kind", "") or "")
            if k:
                return k
            cap = str(getattr(obj, "caption", "") or "")
            return cap.split()[0] if cap else None

        with state.lock:
            for efid in list(evicted_fids):
                node = state.delivered_frame_nodes.pop(efid, None)
                if node and node.get("cam"):
                    cams_to_invalidate.add(str(node["cam"]))
            for fid_k, node in list(state.delivered_frame_nodes.items()):
                pfid = node.get("parent_frame_id")
                if (fid_k in evicted_fids or (pfid is not None and pfid in evicted_fids)) and node.get("cam"):
                    cams_to_invalidate.add(str(node["cam"]))
            for cam, kf_id in list(state.live_keyframe_id_by_cam.items()):
                if kf_id in evicted_fids or (live_frame_ids and kf_id not in live_frame_ids):
                    cams_to_invalidate.add(str(cam))
            for cam, kf_id in list(state.provisional_keyframe_id_by_cam.items()):
                if kf_id in evicted_fids:
                    cams_to_invalidate.add(str(cam))

        if evicted_fids and ep_obj is not None:
            for pic in list(getattr(ep_obj, "turn_pictures", []) or []):
                fid = getattr(pic, "_flashcua_frame_id", None)
                pfid = getattr(pic, "_flashcua_parent_frame_id", None)
                if (fid is not None and fid in evicted_fids) or (pfid is not None and pfid in evicted_fids):
                    cam_guess = _cam_from_pic_obj(pic)
                    if cam_guess:
                        cams_to_invalidate.add(cam_guess)
            if conv is not None and isinstance(getattr(conv, "messages", None), list):
                pictures = getattr(conv, "pictures", None)
                for msg in conv.messages:
                    content = msg.get("content") if isinstance(msg, Mapping) else None
                    if not isinstance(content, list):
                        continue
                    for part in content:
                        if not isinstance(part, Mapping):
                            continue
                        fid = part.get("frame_id")
                        pfid = part.get("parent_frame_id")
                        if (fid is not None and fid in evicted_fids) or (pfid is not None and pfid in evicted_fids):
                            pic_obj = _lookup_picture(pictures, part.get("_picture")) if "_picture" in part else None
                            cam_guess = _cam_from_pic_obj(pic_obj) or _cam_from_pic_obj(part.get("_picture"))
                            if cam_guess:
                                cams_to_invalidate.add(cam_guess)

        for cam in cams_to_invalidate:
            if state.preencode_cache is not None and hasattr(state.preencode_cache, "invalidate"):
                state.preencode_cache.invalidate(cam)
            with state.lock:
                state.prev_frames.pop(cam, None)
                state.provisional_turn_frames.pop(cam, None)
                state.live_keyframe_id_by_cam.pop(cam, None)
                state.provisional_keyframe_id_by_cam.pop(cam, None)
                for fid_rm in [
                    k
                    for k, v in state.delivered_frame_nodes.items()
                    if v.get("cam") == cam or k in evicted_fids or v.get("parent_frame_id") in evicted_fids
                ]:
                    state.delivered_frame_nodes.pop(fid_rm, None)
        return sorted(cams_to_invalidate)

    def _build_gateway_stream_fn(
        self,
        ep: Any,
        gateway: Any,
        *,
        deadline: float,
    ) -> Callable[[list[dict[str, Any]], list[dict[str, Any]]], Iterable[Any]]:
        adapter = self

        def stream_fn(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Iterable[Any]:
            # Support custom test/mock gateways implementing stream_ask / ask_stream directly.
            custom_stream = getattr(gateway, "stream_ask", None) or getattr(gateway, "ask_stream", None)
            if callable(custom_stream):
                return custom_stream(messages, tools)

            # Standard HexaShell Gateway with httpx.Client + body().
            if hasattr(gateway, "body") and hasattr(gateway, "_http") and hasattr(gateway, "url"):
                body = gateway.body(messages, tools, "auto")
                body["stream"] = True
                body["stream_options"] = {"include_usage": True}
                body = adapter._apply_body_thinking(gateway, body)
                payload = json.dumps(body, ensure_ascii=False).encode("utf-8", "replace")
                timeout_s = min(
                    float(getattr(gateway, "request_timeout_s", 900.0)),
                    max(1.0, deadline - time.monotonic()),
                )
                return _HttpxSSEStream(gateway._http, gateway.url, payload, timeout_s)

            # Fallback for non-streaming mock Gateway implementing ask(): wrap Reply into one SSE chunk.
            reply = gateway.ask(messages, tools, deadline=deadline, stop=lambda: ep.session.over)
            return _reply_to_sse_chunks(reply)

        return stream_fn

    def _make_episode_loop_wrapper(self, orig_loop: Callable[..., None]) -> Callable[..., None]:
        adapter = self

        @functools.wraps(orig_loop)
        def wrapped_loop(ep: Any) -> None:
            state = adapter._get_or_create_state(ep)
            gw = getattr(ep, "gateway", None) or getattr(ep, "gw", None)
            if gw is not None:
                state.gateway_id = id(gw)
            adapter._hook_session(ep, state)
            adapter._hook_pictures_shown(ep, state)
            if adapter._is_upstream_baseline():
                orig_loop(ep)
                return
            adapter._hook_session_frames(ep, state)
            adapter._hook_conv_trim(ep, state)
            if not state.cfg.stream_exec:
                adapter._run_nonstream_loop(ep, state, orig_loop)
                return
            adapter._run_streaming_loop(ep, state)

        return wrapped_loop

    def _prepare_turn_step(self, ep: Any, state: _EpisodeRuntimeState) -> str:
        """Run shared turn pre-checks, idle compaction sync, trim/compaction, and thinking setup.

        Returns ``"ready"``, ``"retry"`` (after compaction), or ``"stop"`` (``ep.end`` set).
        """
        s = ep.s
        if ep.session.over:
            ep.end = "episode_over"
            return "stop"
        if ep.turns >= s.max_turns:
            ep.end = "turn_limit"
            return "stop"
        if ep._agent_seconds() >= s.budget_s or time.monotonic() >= ep.deadline:
            ep.end = "time_limit"
            return "stop"

        self._sync_idle_compaction(ep, state)
        dropped = ep.conv.trim()
        if dropped:
            ep.rec.event({
                "kind": "pictures_dropped",
                "numbers": dropped,
                "total": ep.conv.dropped,
                "thinking_cleared": ep.conv.thinking_cleared,
            })
        if ep._compaction_due():
            if not ep._compact("context_limit"):
                return "stop"
            return "retry"

        state.current_turn = int(getattr(ep, "turns", 0)) + 1
        if getattr(state.cfg, "tri_speed_router", False) and state.brain_router is not None:
            dl = getattr(ep, "deadline", None)
            rem_s = (float(dl) - time.monotonic()) if isinstance(dl, (int, float)) else None
            rdec = state.brain_router.route(
                turn=state.current_turn - 1,
                last_tool_output=state.last_tool_output,
                had_error=bool(state.turn_had_error or state.escalated_next_turn),
                guard_aborted=state.last_guard_aborted,
                remaining_budget_s=rem_s,
            )
            if rdec.thinking_mode == "off":
                enable_thinking, effort = False, None
            elif rdec.thinking_mode == "medium":
                enable_thinking, effort = True, "medium"
            else:
                enable_thinking, effort = True, "low"
            state.telemetry.brain_router_stats = state.brain_router.stats_dict()
            state.last_tool_output = ""
            state.last_guard_aborted = False
        else:
            enable_thinking, effort = resolve_turn_thinking(
                state.cfg,
                state.current_turn,
                escalated=state.escalated_next_turn,
            )
        self._set_gateway_thinking(ep.gateway, enable_thinking, effort)
        return "ready"

    def _finish_turn_step(
        self,
        ep: Any,
        state: _EpisodeRuntimeState,
        *,
        finished_in_turn: bool = False,
    ) -> bool:
        """Finalize per-turn escalation, R2 retention/commits, and finish exit."""
        self._update_retry_escalation(state)
        self._append_turn_pictures(ep, state)
        ep.session.pictures_shown()
        if ep.finish is not None or finished_in_turn:
            ep.end = "finish"
            return True
        return False

    def _run_nonstream_loop(
        self,
        ep: Any,
        state: _EpisodeRuntimeState,
        orig_loop: Callable[..., None],
    ) -> None:
        """Non-streaming loop honoring thinking discipline, RIL, idle compaction, and retry escalation."""
        s = ep.s
        nudges = s.nudges
        while True:
            prep = self._prepare_turn_step(ep, state)
            if prep == "stop":
                return
            if prep == "retry":
                continue

            try:
                use_raw_no_tools = bool(
                    state.cfg.enable_ril_dsl and getattr(state.cfg, "raw_flashcua_no_tools", False)
                )
                req_tools = [] if use_raw_no_tools else ep.tools
                reply = ep.gateway.ask(
                    ep.conv.wire(),
                    req_tools,
                    deadline=ep.deadline,
                    stop=lambda: ep.session.over,
                )
                first_s = getattr(reply, "first_s", None)
                if first_s is not None and float(first_s) > 0.0:
                    state.telemetry.ttft_s.append(float(first_s))
            except Exception as exc:
                kind = getattr(exc, "kind", None)
                if kind == "context" and ep._can_compact():
                    if ep._compact("context_refused"):
                        continue
                    return
                if kind is not None:
                    ep.end = {"time": "time_limit", "stopped": "episode_over"}.get(kind, "gateway_error")
                    if kind in ("refused", "context", "failing"):
                        ep.errors.append(str(exc))
                    return
                raise

            ep.turns += 1
            for k in ep.tokens:
                ep.tokens[k] += reply.usage.get(k, 0)
            state.telemetry.record_usage(reply.usage)
            first_s = getattr(reply, "first_s", None)
            reply_secs = getattr(reply, "seconds", None)
            if isinstance(reply_secs, (int, float)) and float(reply_secs) >= 0.0:
                ttft_val = float(first_s) if isinstance(first_s, (int, float)) and float(first_s) > 0.0 else 0.0
                state.telemetry.llm_decode_s.append(max(0.0, float(reply_secs) - ttft_val))
            calls = [ep._normalise(c, i) for i, c in enumerate(reply.calls)]
            state.nonstream_ril_compiler = (
                CumulativeRILCompiler(
                    dual_arm=state.cfg.dual_arm,
                    enable_ril_dsl=state.cfg.enable_ril_dsl,
                    auto_print_unbound=use_raw_no_tools,
                    soft_guards=use_raw_no_tools,
                )
                if state.cfg.enable_ril_dsl
                else None
            )
            has_unclosed_flashcua = False
            if not calls and state.cfg.enable_ril_dsl and reply.text and "«" in reply.text:
                if not contains_flashcua_blocks(reply.text):
                    try:
                        compile_ril_or_python(reply.text, dual_arm=state.cfg.dual_arm)
                    except ValueError as exc:
                        if "Unterminated FlashCUA block" in str(exc):
                            has_unclosed_flashcua = True
                else:
                    try:
                        compile_ril_or_python(reply.text, dual_arm=state.cfg.dual_arm)
                    except ValueError as exc:
                        if "Unterminated FlashCUA block" in str(exc):
                            has_unclosed_flashcua = True
            reply_has_flashcua = bool(
                not calls
                and state.cfg.enable_ril_dsl
                and reply.text
                and (contains_flashcua_blocks(reply.text) or has_unclosed_flashcua)
            )
            if reply_has_flashcua:
                # Pure raw «...» execution without OpenAI <tool_call> wrapper in history.
                ep.conv.assistant(
                    reply.text,
                    [],
                    (reply.raw_message or {}).get("_blocks"),
                    reply.reasoning if s.history_reasoning and s.api == "openai" else None,
                )
                ep._count(reply)
                ep.rec.event({
                    "kind": "reply",
                    "turn": ep.turns,
                    "text": reply.text,
                    "reasoning": reply.reasoning,
                    "calls": [],
                    "finish_reason": reply.finish_reason,
                    "usage": reply.usage,
                    "seconds": round(reply.seconds, 2),
                    "attempts": reply.attempts,
                })
                ep.turn_pictures = []
                with state.lock:
                    state.provisional_turn_frames.clear()

                raw_blocks = extract_flashcua_blocks(reply.text)
                has_unclosed_tail = has_unclosed_flashcua
                raw_cid = f"raw_flashcua_{ep.turns}"
                raw_recs: list[dict[str, Any]] = []
                halted_raw = False
                raw_failed = False

                for blk_inner in raw_blocks:
                    if halted_raw or ep.finish is not None or getattr(ep.session, "over", False):
                        break
                    blk_src = f"«{blk_inner}»"
                    try:
                        compiled_blk = (
                            state.nonstream_ril_compiler.compile_next(blk_src)
                            if state.nonstream_ril_compiler is not None
                            else compile_ril_or_python(blk_src, dual_arm=state.cfg.dual_arm)
                        )
                    except (ValueError, SyntaxError) as exc:
                        raw_recs.append({
                            "raw": blk_src,
                            "compiled": blk_src,
                            "output": "",
                            "error": f"RIL compile error ({type(exc).__name__}): {exc}",
                            "calls": [],
                            "frames": [],
                            "stopped": False,
                            "restarted": False,
                            "elapsed": 0.0,
                            "step_before": getattr(ep.session, "step", None),
                            "step_after": getattr(ep.session, "step", None),
                        })
                        raw_failed = True
                        halted_raw = True
                        break

                    try:
                        state.telemetry.dsl_expanded += count_flashcua_actions(
                            blk_src,
                            dual_arm=state.cfg.dual_arm,
                        )
                    except (ValueError, SyntaxError):
                        pass

                    try:
                        exec_rec = self._execute_compiled_in_kernel(ep, state, compiled_blk, raw_src=blk_src)
                    except Exception as exc:
                        raw_recs.append({
                            "raw": blk_src,
                            "compiled": compiled_blk,
                            "output": "",
                            "error": f"{type(exc).__name__}: {exc}",
                            "calls": [],
                            "frames": [],
                            "stopped": False,
                            "restarted": False,
                            "elapsed": 0.0,
                            "step_before": getattr(ep.session, "step", None),
                            "step_after": getattr(ep.session, "step", None),
                        })
                        raw_failed = True
                        halted_raw = True
                        break

                    raw_recs.append(exec_rec["record"])
                    if not exec_rec["ok"]:
                        raw_failed = True
                        halted_raw = True
                    if exec_rec["restarted"] and state.cfg.enable_ril_dsl:
                        state.nonstream_ril_compiler = CumulativeRILCompiler(
                            dual_arm=state.cfg.dual_arm,
                            enable_ril_dsl=True,
                            auto_print_unbound=use_raw_no_tools,
                            soft_guards=use_raw_no_tools,
                        )
                    if exec_rec["finished"] or ep.finish is not None:
                        halted_raw = True
                        break

                if has_unclosed_tail and not halted_raw:
                    raw_recs.append({
                        "raw": reply.text,
                        "compiled": "",
                        "output": "",
                        "error": "truncated_flashcua_block",
                        "calls": [],
                        "frames": [],
                        "stopped": False,
                        "restarted": False,
                        "elapsed": 0.0,
                        "step_before": getattr(ep.session, "step", None),
                        "step_after": getattr(ep.session, "step", None),
                    })
                    raw_failed = True

                raw_buf = _records_to_buf(raw_cid, raw_recs)
                obs_text = self._finalize_streamed_call(
                    ep,
                    state,
                    {"id": raw_cid, "type": "function", "function": {"name": "python", "arguments": "{}"}},
                    buf_override=raw_buf,
                )
                if has_unclosed_tail and "truncated_flashcua_block" not in obs_text:
                    obs_text = f"{obs_text}\n[aborted: truncated_flashcua_block]"
                    raw_failed = True
                _, text_failed = _normalize_tool_outcome(obs_text)
                state.turn_had_error = raw_failed or text_failed
                ep.conv.user(obs_text)
                if self._finish_turn_step(ep, state, finished_in_turn=(getattr(ep, "finish", None) is not None)):
                    return
                continue

            ep.conv.assistant(
                reply.text,
                calls,
                (reply.raw_message or {}).get("_blocks"),
                reply.reasoning if s.history_reasoning and s.api == "openai" else None,
            )
            ep._count(reply)
            ep.rec.event({
                "kind": "reply",
                "turn": ep.turns,
                "text": reply.text,
                "reasoning": reply.reasoning,
                "calls": [c["function"]["name"] for c in calls],
                "finish_reason": reply.finish_reason,
                "usage": reply.usage,
                "seconds": round(reply.seconds, 2),
                "attempts": reply.attempts,
            })

            if not calls:
                if state.cfg.thinking_mode == "adaptive_turn1":
                    state.escalated_next_turn = True
                    state.telemetry.adaptive_escalations += 1
                if nudges <= 0:
                    ep.end = "no_tool_call"
                    return
                nudges -= 1
                ep.conv.user(_nudge_text_for_state(ep, state))
                ep.rec.event({"kind": "nudge", "left": nudges})
                continue

            ep.turn_pictures = []
            with state.lock:
                state.provisional_turn_frames.clear()
            state.turn_had_error = False
            halted_on_error = False
            finished_in_turn = False
            for call in calls:
                if finished_in_turn or ep.finish is not None:
                    ep.conv.tool(call["id"], "Not run: finish was called earlier in this reply.")
                    continue
                if halted_on_error:
                    ep.conv.tool(call["id"], "Not run: prior tool call failed.")
                    continue
                if (call.get("function") or {}).get("name") == "python":
                    if call["id"] in state.precompiled_nonstream_calls:
                        tool_out_raw = ep._answer(call)
                    else:
                        pre_chk = self._validate_python_call_structured(
                            call,
                            enable_ril_dsl=state.cfg.enable_ril_dsl,
                            dual_arm=state.cfg.dual_arm,
                            compiler=state.nonstream_ril_compiler,
                        )
                        if not pre_chk["ok"]:
                            tool_out_raw = pre_chk
                        else:
                            state.precompiled_nonstream_calls[call["id"]] = (
                                str(pre_chk["code"]),
                                str(pre_chk["compiled"]),
                            )
                            tool_out_raw = ep._answer(call)
                else:
                    tool_out_raw = ep._answer(call)
                tool_out, tool_failed = _normalize_tool_outcome(tool_out_raw)
                ep.conv.tool(call["id"], tool_out)
                if tool_failed:
                    state.turn_had_error = True
                    halted_on_error = True
                if (not tool_failed) and (getattr(ep, "finish", None) is not None):
                    finished_in_turn = True

            if self._finish_turn_step(ep, state, finished_in_turn=finished_in_turn):
                return

    def _run_streaming_loop(self, ep: Any, state: _EpisodeRuntimeState) -> None:
        """Streaming single-execution loop driven by StreamPipeline."""
        s = ep.s
        nudges = s.nudges

        while True:
            prep = self._prepare_turn_step(ep, state)
            if prep == "stop":
                return
            if prep == "retry":
                continue

            state.active_stream_result = None
            state.stream_call_bufs.clear()
            state.stream_call_bufs_by_idx.clear()
            state.stream_id_to_idx.clear()
            state.duplicate_call_id_error = None
            state.turn_ril_compiler = (
                CumulativeRILCompiler(
                    dual_arm=state.cfg.dual_arm,
                    enable_ril_dsl=state.cfg.enable_ril_dsl,
                    auto_print_unbound=bool(getattr(state.cfg, "raw_flashcua_no_tools", False)),
                    soft_guards=bool(getattr(state.cfg, "raw_flashcua_no_tools", False)),
                )
                if state.cfg.enable_ril_dsl
                else None
            )
            ep.turn_pictures = []
            with state.lock:
                state.provisional_turn_frames.clear()

            stream_fn = self._build_gateway_stream_fn(ep, ep.gateway, deadline=ep.deadline)
            try:
                stream_res = self._run_pipeline_with_stream_reconciliation(
                    ep,
                    state,
                    stream_fn,
                )
            except Exception as exc:
                kind = getattr(exc, "kind", None)
                if kind == "context" and ep._can_compact():
                    if ep._compact("context_refused"):
                        continue
                    return
                if kind is not None:
                    ep.end = {"time": "time_limit", "stopped": "episode_over"}.get(kind, "gateway_error")
                    if kind in ("refused", "context", "failing"):
                        ep.errors.append(str(exc))
                    return
                raise

            state.active_stream_result = stream_res
            state.telemetry.ttft_s.append(float(stream_res.ttft_s))
            if stream_res.aborted_early:
                state.telemetry.stream_aborted_early += 1
                if stream_res.abort_reason:
                    state.telemetry.stream_abort_reasons.append(str(stream_res.abort_reason)[:200])

            ep.turns += 1
            usage_norm = _normalize_usage(stream_res.usage)
            for k in ep.tokens:
                ep.tokens[k] += usage_norm.get(k, 0)
            state.telemetry.record_usage(usage_norm)
            state.telemetry.llm_decode_s.append(
                max(0.0, float(stream_res.total_s) - max(0.0, float(stream_res.ttft_s)))
            )

            calls, truncated_barrier_msg = _sanitize_stream_tool_calls_with_barrier(
                [ep._normalise(c, i) for i, c in enumerate(stream_res.tool_calls)],
                consumed_call_ids=stream_res.consumed_call_ids,
                call_bufs=state.stream_call_bufs,
                call_bufs_by_idx=state.stream_call_bufs_by_idx,
            )
            if state.duplicate_call_id_error and not truncated_barrier_msg:
                truncated_barrier_msg = state.duplicate_call_id_error

            raw_consumed_cids = (
                [cid for cid in sorted(stream_res.consumed_call_ids)]
                if (not calls and stream_res.consumed_call_ids)
                else []
            )

            assistant_reasoning = getattr(stream_res, "assistant_reasoning", None)
            ep.conv.assistant(
                stream_res.assistant_text,
                calls,
                None,
                assistant_reasoning if state.cfg.history_reasoning else None,
            )
            _update_episode_count(ep, usage_norm, ep.s)
            ep.rec.event({
                "kind": "reply",
                "turn": ep.turns,
                "text": stream_res.assistant_text,
                "reasoning": assistant_reasoning,
                "calls": [c["function"]["name"] for c in calls],
                "finish_reason": (
                    "aborted_early"
                    if (stream_res.aborted_early or truncated_barrier_msg)
                    else "stop"
                ),
                "usage": usage_norm,
                "seconds": round(stream_res.total_s, 2),
                "ttft_s": round(stream_res.ttft_s, 4),
                "attempts": 1,
            })

            if not calls and raw_consumed_cids:
                # Raw FlashCUA «...» blocks executed directly during SSE streaming without <tool_call>.
                raw_outputs_list: list[str] = []
                raw_failed = bool(stream_res.aborted_early or truncated_barrier_msg)
                for cid in raw_consumed_cids:
                    buf = state.stream_call_bufs.get(cid)
                    out_s = self._finalize_streamed_call(
                        ep,
                        state,
                        {"id": cid, "type": "function", "function": {"name": "python", "arguments": "{}"}},
                        call_idx=None,
                    )
                    if buf is not None and (buf.restarted or buf.errors):
                        raw_failed = True
                    raw_outputs_list.append(out_s)
                obs_text = "\n".join(o for o in raw_outputs_list if o) or "(no output)"
                if truncated_barrier_msg and truncated_barrier_msg not in obs_text:
                    obs_text = f"{obs_text}\n[aborted: {truncated_barrier_msg}]"
                    raw_failed = True
                _, text_failed = _normalize_tool_outcome(obs_text)
                state.turn_had_error = raw_failed or text_failed
                ep.conv.user(obs_text)
                if self._finish_turn_step(ep, state, finished_in_turn=(getattr(ep, "finish", None) is not None)):
                    return
                continue

            if not calls:
                if state.cfg.thinking_mode == "adaptive_turn1":
                    state.escalated_next_turn = True
                    state.telemetry.adaptive_escalations += 1
                if nudges <= 0:
                    ep.end = "no_tool_call"
                    return
                nudges -= 1
                nudge_msg = _nudge_text_for_state(ep, state)
                if truncated_barrier_msg:
                    nudge_msg = f"[aborted: {truncated_barrier_msg}] {nudge_msg}"
                elif stream_res.aborted_early and stream_res.abort_reason:
                    nudge_msg = f"[aborted: {stream_res.abort_reason}] {nudge_msg}"
                ep.conv.user(nudge_msg)
                ep.rec.event({"kind": "nudge", "left": nudges})
                continue

            state.turn_had_error = bool(stream_res.aborted_early or truncated_barrier_msg)
            halted_on_error = False
            for idx_call, call in enumerate(calls):
                cid = call["id"]
                executed_for_idx = (
                    (idx_call in state.stream_call_bufs_by_idx)
                    if state.stream_call_bufs_by_idx
                    else (cid in stream_res.consumed_call_ids)
                )
                tool_failed = False
                if ep.finish is not None and not executed_for_idx:
                    tool_out = "Not run: finish was called earlier in this reply."
                elif halted_on_error and not executed_for_idx:
                    tool_out = "Not run: prior tool call failed."
                elif stream_res.aborted_early and not executed_for_idx:
                    tool_out = "Not executed: streaming turn aborted early."
                elif executed_for_idx and idx_call in state.stream_call_bufs_by_idx:
                    tool_out = self._finalize_streamed_call(ep, state, call, call_idx=idx_call)
                    if state.stream_call_bufs_by_idx[idx_call].restarted or state.stream_call_bufs_by_idx[idx_call].errors:
                        tool_failed = True
                else:
                    raw_out = ep._answer(call)
                    tool_out, tool_failed = _normalize_tool_outcome(raw_out)
                if truncated_barrier_msg and idx_call == len(calls) - 1:
                    tool_out = f"{tool_out}\n[aborted: {truncated_barrier_msg}]"
                    tool_failed = True
                tool_out, text_failed = _normalize_tool_outcome(tool_out)
                tool_failed = tool_failed or text_failed
                ep.conv.tool(cid, tool_out)
                if tool_failed:
                    state.turn_had_error = True
                    halted_on_error = True

            if self._finish_turn_step(ep, state, finished_in_turn=False):
                return

    def _run_pipeline_with_stream_reconciliation(
        self,
        ep: Any,
        state: _EpisodeRuntimeState,
        stream_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], Iterable[Any]],
    ) -> StreamTurnResult:
        """Run M2 StreamPipeline with callback reconciliation (supports truncated calls & late IDs)."""
        session = ep.session
        records_by_idx: dict[int, list[dict[str, Any]]] = {}
        raw_records: list[dict[str, Any]] = []
        pending_record: list[dict[str, Any] | None] = [None]

        def flush_pending_to_raw() -> None:
            if pending_record[0] is not None:
                raw_records.append(pending_record[0])
                pending_record[0] = None

        def exec_stmt(compiled_stmt: str) -> dict[str, Any]:
            flush_pending_to_raw()
            try:
                exec_res = self._execute_compiled_in_kernel(ep, state, compiled_stmt)
            except Exception as exc:
                pending_record[0] = {
                    "raw": compiled_stmt,
                    "compiled": compiled_stmt,
                    "output": "",
                    "error": f"{type(exc).__name__}: {exc}",
                    "calls": [],
                    "stopped": False,
                    "restarted": False,
                    "elapsed": 0.0,
                    "step_before": getattr(session, "step", None),
                    "step_after": getattr(session, "step", None),
                }
                raise

            pending_record[0] = exec_res["record"]
            if exec_res["restarted"] and state.cfg.enable_ril_dsl:
                state.turn_ril_compiler = CumulativeRILCompiler(
                    dual_arm=state.cfg.dual_arm,
                    enable_ril_dsl=True,
                    auto_print_unbound=bool(getattr(state.cfg, "raw_flashcua_no_tools", False)),
                    soft_guards=bool(getattr(state.cfg, "raw_flashcua_no_tools", False)),
                )
            return {
                "ok": exec_res["ok"],
                "finished": exec_res["finished"],
                "output": exec_res["combined"],
                "error": exec_res["error"],
                "restarted": exec_res["restarted"],
                "pictures": [],
            }

        def on_stmt_exec(call_idx: int | None, compiled: str, exec_res: Any) -> None:
            rec = pending_record[0]
            pending_record[0] = None
            if rec is None:
                is_map = isinstance(exec_res, Mapping)
                rec = {
                    "raw": compiled,
                    "compiled": compiled,
                    "output": str(exec_res.get("output", "")) if is_map else "",
                    "error": str(exec_res.get("error")) if is_map and exec_res.get("error") else None,
                    "calls": list(exec_res.get("calls") or []) if is_map else [],
                    "stopped": bool(exec_res.get("stopped", False)) if is_map else False,
                    "restarted": bool(exec_res.get("restarted", False)) if is_map else False,
                    "elapsed": 0.0,
                    "step_before": getattr(session, "step", None),
                    "step_after": getattr(session, "step", None),
                }
            if call_idx is None:
                raw_records.append(rec)
            else:
                records_by_idx.setdefault(call_idx, []).append(rec)

        seen_call_ids: dict[str, int] = {}
        dup_id_errors: list[str] = []

        def on_reconcile(call_idx: int, final_cid: str) -> None:
            cid_str = str(final_cid or "")
            recs = records_by_idx.get(call_idx, [])
            if not cid_str or (cid_str in seen_call_ids and seen_call_ids[cid_str] != call_idx):
                dup_id_errors.append(
                    f"duplicate_tool_call_id:{cid_str} (indices {seen_call_ids[cid_str]} and {call_idx})"
                    if cid_str
                    else f"empty_tool_call_id_at_idx_{call_idx}"
                )
                if recs:
                    state.stream_call_bufs_by_idx[call_idx] = _records_to_buf(
                        f"{cid_str or 'call'}#idx{call_idx}", recs
                    )
                return
            seen_call_ids[cid_str] = call_idx
            if recs:
                buf = _records_to_buf(cid_str, recs)
                state.stream_call_bufs_by_idx[call_idx] = buf
                state.stream_call_bufs[cid_str] = buf
                state.stream_id_to_idx[cid_str] = call_idx

        turn_pipeline = StreamPipeline(
            enable_ril_dsl=state.cfg.enable_ril_dsl,
            dual_arm=state.cfg.dual_arm,
            compile_fn=None,
        )
        run_kwargs: dict[str, Any] = {
            "deadline": ep.deadline,
            "enable_ril_dsl": state.cfg.enable_ril_dsl,
            "on_statement_executed": on_stmt_exec,
            "on_call_reconcile": on_reconcile,
            "turn_compiler": state.turn_ril_compiler,
        }
        try:
            run_params = inspect.signature(turn_pipeline.run_streaming_turn).parameters
        except (TypeError, ValueError):
            run_params = {}
        if "perception_fn" in run_params:
            run_kwargs["perception_fn"] = _make_episode_perception_fn(ep, state)
        if "on_preencode_hook" in run_params:
            def _on_preencode_hook(stream_result: StreamTurnResult) -> None:
                if state.motion_transport is None:
                    return
                latest_map: Mapping[Any, Any] | None = None
                cur_step = getattr(getattr(ep, "session", None), "step", None)
                with state.lock:
                    pending_snap = list(state.pending_session_frames)
                for step_val, raw_item in reversed(pending_snap):
                    if isinstance(raw_item, Mapping):
                        latest_map = raw_item
                        cur_step = step_val
                        break
                    if isinstance(raw_item, (list, tuple)):
                        for sub in reversed(raw_item):
                            if isinstance(sub, Mapping):
                                latest_map = sub
                                cur_step = step_val
                                break
                        if latest_map is not None:
                            break
                if latest_map is None and getattr(stream_result, "consumed_call_ids", None):
                    sess = getattr(ep, "session", None)
                    frames_fn = state.raw_frames_fn if callable(state.raw_frames_fn) else getattr(sess, "frames", None)
                    if callable(frames_fn):
                        try:
                            raw_frames = frames_fn()
                        except Exception:
                            raw_frames = None
                        if raw_frames:
                            with state.lock:
                                state.pending_session_frames.append((cur_step, raw_frames))
                            if isinstance(raw_frames, Mapping):
                                latest_map = raw_frames
                            elif isinstance(raw_frames, (list, tuple)):
                                for sub in reversed(raw_frames):
                                    if isinstance(sub, Mapping):
                                        latest_map = sub
                                        break
                if latest_map:
                    self._submit_camera_map_preencode(ep, state, latest_map, step_id=cur_step)

            run_kwargs["on_preencode_hook"] = _on_preencode_hook
        use_raw_no_tools = bool(
            state.cfg.enable_ril_dsl and getattr(state.cfg, "raw_flashcua_no_tools", False)
        )
        req_tools = [] if use_raw_no_tools else ep.tools
        res = turn_pipeline.run_streaming_turn(
            stream_fn,
            ep.conv.wire(),
            req_tools,
            exec_stmt,
            **run_kwargs,
        )
        if getattr(res, "turn_compiler", None) is not None:
            state.turn_ril_compiler = res.turn_compiler
        flush_pending_to_raw()
        for raw_cid in ("raw_flashcua_1", "raw_ril_1"):
            if raw_records and raw_cid in res.consumed_call_ids:
                state.stream_call_bufs[raw_cid] = _records_to_buf(raw_cid, raw_records)
        seen_wire_ids: dict[str, int] = {}
        for tc_idx, tc in enumerate(res.tool_calls):
            tc_id = str(tc.get("id") or "")
            if not tc_id:
                continue
            if tc_id in seen_wire_ids:
                dup_id_errors.append(
                    f"duplicate_tool_call_id:{tc_id} (indices {seen_wire_ids[tc_id]} and {tc_idx})"
                )
            else:
                seen_wire_ids[tc_id] = tc_idx
        if dup_id_errors:
            state.duplicate_call_id_error = dup_id_errors[0]
            res.aborted_early = True
            if not res.abort_reason:
                res.abort_reason = dup_id_errors[0]
        if state.cfg.enable_ril_dsl and res.consumed_call_ids:
            confirmed_macros = getattr(res, "confirmed_ril_macro_count", None)
            if isinstance(confirmed_macros, int) and not isinstance(confirmed_macros, bool) and confirmed_macros >= 0:
                state.telemetry.dsl_expanded += confirmed_macros
            else:
                for tc in res.tool_calls:
                    cid = str(tc.get("id") or "")
                    fn = tc.get("function") or {}
                    if cid not in res.consumed_call_ids or fn.get("name") != "python":
                        continue
                    raw_args = fn.get("arguments")
                    try:
                        code_str = _extract_canonical_python_code(raw_args)
                    except Exception:
                        code_str = ""
                    if code_str:
                        state.telemetry.dsl_expanded += _count_ril_macros_in_source(
                            code_str,
                            dual_arm=state.cfg.dual_arm,
                        )
                for raw_cid in ("raw_flashcua_1", "raw_ril_1"):
                    if raw_cid in res.consumed_call_ids and not any(
                        str(tc.get("id") or "") == raw_cid for tc in res.tool_calls
                    ):
                        raw_buf = state.stream_call_bufs.get(raw_cid)
                        if raw_buf:
                            state.telemetry.dsl_expanded += _count_ril_macros_in_source(
                                "\n".join(raw_buf.raw_statements),
                                dual_arm=state.cfg.dual_arm,
                            )
        return res

    def _update_retry_escalation(self, state: _EpisodeRuntimeState) -> None:
        if state.epoch_ctrl is not None and not state.turn_had_error and not state.last_guard_aborted:
            state.epoch_ctrl.on_clean_turn()
        if state.cfg.thinking_mode != "adaptive_turn1":
            state.escalated_next_turn = False
            return
        if state.turn_had_error or state.last_guard_aborted:
            state.escalated_next_turn = True
            state.telemetry.adaptive_escalations += 1
        else:
            state.escalated_next_turn = False

    def _append_turn_pictures(self, ep: Any, state: _EpisodeRuntimeState | None = None) -> None:
        if state is not None:
            self._flush_turn_r2_commits(ep, state)
        turn_pics = getattr(ep, "turn_pictures", None)
        if not turn_pics:
            return
        pics = turn_pics[-PICTURES_PER_TURN:]
        skipped = len(turn_pics) - len(pics)
        intro = "Pictures from robot.look() in this turn" + (
            f" (the first {skipped} were left out: at most {PICTURES_PER_TURN} per turn)" if skipped else ""
        )
        ep.conv.user(intro + ":", pics)

    # ------------------------------------------------------------------
    # Single-execution Episode._answer interception
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_python_call_structured(
        call: Mapping[str, Any],
        *,
        enable_ril_dsl: bool,
        dual_arm: bool,
        compiler: CumulativeRILCompiler | None = None,
    ) -> dict[str, Any]:
        raw_args = (call.get("function") or {}).get("arguments") or "{}"
        try:
            code_src = _extract_canonical_python_code(raw_args)
        except ValueError as exc:
            return {
                "ok": False,
                "halt": "InvalidToolArgs",
                "output": f"Invalid python tool arguments (ValueError): {exc}",
            }
        if enable_ril_dsl:
            try:
                compiled = (
                    compiler.compile_next(code_src)
                    if compiler is not None
                    else compile_ril_or_python(code_src, dual_arm=dual_arm)
                )
            except (ValueError, SyntaxError) as exc:
                return {
                    "ok": False,
                    "halt": "RILCompileError",
                    "output": f"RIL compile error ({type(exc).__name__}): {exc}",
                }
            return {"ok": True, "code": code_src, "compiled": compiled}
        return {"ok": True, "code": code_src, "compiled": code_src}

    def _make_episode_answer_wrapper(self, orig_answer: Callable[..., str]) -> Callable[..., str]:
        adapter = self

        @functools.wraps(orig_answer)
        def wrapped_answer(ep: Any, call: dict[str, Any]) -> str:
            state = getattr(ep, "_flashcua_state", None)
            if state is None or adapter._is_upstream_baseline():
                return orig_answer(ep, call)

            call_id = call.get("id", "")
            stream_res = state.active_stream_result
            if (
                state.cfg.stream_exec
                and stream_res is not None
                and call_id in stream_res.consumed_call_ids
            ):
                return adapter._finalize_streamed_call(ep, state, call)

            # Non-streamed call (e.g. finish, or stream_exec=False): validate canonical `code` & compile RIL.
            if (call.get("function") or {}).get("name") == "python":
                pre_entry = state.precompiled_nonstream_calls.pop(call_id, None)
                if pre_entry is not None:
                    raw_code, compiled = pre_entry
                else:
                    active_compiler = (
                        state.turn_ril_compiler
                        if state.cfg.stream_exec
                        else state.nonstream_ril_compiler
                    )
                    if state.cfg.stream_exec and state.cfg.enable_ril_dsl and active_compiler is None:
                        active_compiler = CumulativeRILCompiler(
                            dual_arm=state.cfg.dual_arm,
                            enable_ril_dsl=True,
                        )
                        state.turn_ril_compiler = active_compiler
                    checked = adapter._validate_python_call_structured(
                        call,
                        enable_ril_dsl=state.cfg.enable_ril_dsl,
                        dual_arm=state.cfg.dual_arm,
                        compiler=active_compiler,
                    )
                    if not checked["ok"]:
                        return str(checked["output"])
                    raw_code = str(checked["code"])
                    compiled = str(checked["compiled"])
                if compiled != raw_code:
                    state.telemetry.dsl_expanded += _count_ril_macros_in_source(
                        raw_code,
                        dual_arm=state.cfg.dual_arm,
                    )
                    call = {
                        **call,
                        "function": {
                            **call["function"],
                            "arguments": json.dumps({"code": compiled}),
                        },
                    }
                if "__flashcua_finish__" in compiled:
                    exec_res = adapter._execute_compiled_in_kernel(ep, state, compiled, raw_src=raw_code)
                    ep.cells += 1
                    rec = exec_res["record"]
                    for c in rec["calls"]:
                        cname = c.get("name", "")
                        if cname:
                            ep.robot_calls[cname] = ep.robot_calls.get(cname, 0) + 1
                    ep.rec.cell(
                        ep.cells,
                        compiled,
                        {
                            "output": rec["output"],
                            "error": rec["error"],
                            "stopped": rec["stopped"],
                            "restarted": rec["restarted"],
                            "seconds": round(rec["elapsed"], 2),
                            "calls": rec["calls"],
                            "step_before": rec["step_before"],
                            "step_after": rec["step_after"],
                            "turn": ep.turns,
                            "streamed": False,
                        },
                    )
                    return exec_res["combined"] or "(no output)"

            return orig_answer(ep, call)

        return wrapped_answer

    def _execute_compiled_in_kernel(
        self,
        ep: Any,
        state: _EpisodeRuntimeState,
        compiled_stmt: str,
        *,
        raw_src: str | None = None,
    ) -> dict[str, Any]:
        """Execute one compiled statement in ``ep.kernel`` with ``__flashcua_finish__`` support."""
        session = ep.session
        before_step = getattr(session, "step", None)
        t0 = time.monotonic()
        exec_code = (
            (_FLASHCUA_FINISH_DEF + compiled_stmt)
            if "__flashcua_finish__" in compiled_stmt
            else compiled_stmt
        )
        result = ep.kernel.run(exec_code)
        elapsed = max(0.0, time.monotonic() - t0)
        out_text = str(result.output or "")
        err_text = result.error
        stopped = bool(getattr(result, "stopped", False))
        restarted = bool(getattr(result, "restarted", False))
        calls = list(getattr(result, "calls", []) or [])
        after_step = getattr(session, "step", None)

        pre_combined = out_text
        if err_text:
            pre_combined = (pre_combined.rstrip("\n") + "\n" if pre_combined.strip() else "") + str(err_text)
        pre_has_err = bool(err_text) or bool(_TOOL_ERROR_RE.search(pre_combined)) or stopped or restarted

        cleaned_out, finish_payload = _extract_flashcua_finish_from_exec(
            out_text,
            compiled_stmt,
            had_error=pre_has_err,
        )
        finished_ok = False
        if finish_payload is not None and not pre_has_err:
            f_ok = bool(finish_payload.get("ok", True))
            f_summary = str(finish_payload.get("summary") or "")
            ep.finish = {"status": ("done" if f_ok else "stuck"), "summary": f_summary}
            ep.end = "finish"
            rec_obj = getattr(ep, "rec", None)
            if rec_obj is not None and hasattr(rec_obj, "event"):
                rec_obj.event({"kind": "finish", **ep.finish})
            finished_ok = True
            if not cleaned_out.strip():
                fin_fn = getattr(session, "finished_text", None)
                cleaned_out = fin_fn() if callable(fin_fn) else "Episode finished."

        stmt_frames: list[Any] = []
        if (
            after_step is not None
            and before_step is not None
            and after_step != before_step
            and callable(getattr(session, "frames", None))
        ):
            drained = session.frames()
            if isinstance(drained, (list, tuple)):
                stmt_frames = list(drained)
            elif drained:
                stmt_frames = [drained]

        rec: dict[str, Any] = {
            "raw": raw_src if raw_src is not None else compiled_stmt,
            "compiled": compiled_stmt,
            "output": cleaned_out,
            "error": str(err_text) if err_text else None,
            "calls": calls,
            "frames": stmt_frames,
            "stopped": stopped,
            "restarted": restarted,
            "elapsed": float(getattr(result, "elapsed", elapsed) or elapsed),
            "step_before": before_step,
            "step_after": after_step,
        }

        combined = cleaned_out
        if err_text:
            combined = (combined.rstrip("\n") + "\n" if combined.strip() else "") + str(err_text)
        if restarted and not err_text:
            restart_msg = "Python session restarted; halting remaining statements."
            combined = (combined.rstrip("\n") + "\n" if combined.strip() else "") + restart_msg
            rec["error"] = restart_msg
        has_err = bool(err_text) or bool(_TOOL_ERROR_RE.search(combined))
        ok = (not has_err) and (not stopped) and (not restarted) and (not bool(getattr(session, "over", False)))
        return {
            "ok": ok,
            "finished": finished_ok,
            "combined": combined,
            "error": rec["error"] or ("episode over" if not ok and not has_err else None),
            "restarted": restarted,
            "record": rec,
        }

    def _finalize_streamed_call(
        self,
        ep: Any,
        state: _EpisodeRuntimeState,
        call: dict[str, Any],
        *,
        call_idx: int | None = None,
        buf_override: _StreamedCallBuf | None = None,
    ) -> str:
        """Record a call already executed during streaming WITHOUT re-running kernel/cell."""
        call_id = call.get("id", "")
        buf = (
            buf_override
            or (state.stream_call_bufs_by_idx.get(call_idx) if call_idx is not None else None)
            or state.stream_call_bufs.get(call_id)
        )
        session = ep.session

        if buf is None:
            # Synthesize from stream_res if caller set consumed_call_ids directly (e.g. unit test).
            stream_res = state.active_stream_result
            try:
                code = _extract_canonical_python_code((call.get("function") or {}).get("arguments") or "{}")
            except Exception:
                code = ""
            out_raw = str(getattr(stream_res, "tool_output", "") or "")
            buf = _StreamedCallBuf(
                call_id=call_id,
                statements=[code] if code else [],
                outputs=[out_raw] if out_raw else [],
                errors=[stream_res.abort_reason] if getattr(stream_res, "aborted_early", False) and stream_res.abort_reason else [],
                step_before=getattr(session, "step", None),
                step_after=getattr(session, "step", None),
            )
            for p in getattr(stream_res, "pictures", []) or []:
                if p not in ep.turn_pictures:
                    ep.turn_pictures.append(p)

        ep.cells += 1
        number = ep.cells
        for c in buf.calls:
            cname = c.get("name", "")
            if cname:
                ep.robot_calls[cname] = ep.robot_calls.get(cname, 0) + 1

        joined_output = "\n".join(o for o in buf.outputs if o)
        joined_error = "\n".join(e for e in buf.errors if e) if buf.errors else None
        text = joined_output
        if joined_error and joined_error not in text:
            text = (text.rstrip("\n") + "\n" if text.strip() else "") + joined_error
        text = _clip_text(text.strip("\n") or "(no output)")

        before = buf.step_before
        after = buf.step_after if buf.step_after is not None else getattr(session, "step", None)
        moved = after is not None and before is not None and after != before
        step_limit = getattr(session, "step_limit", None)
        status = [
            f"step {after} of {step_limit}" if after is not None else "",
            f"reply {ep.turns} of {ep.s.max_turns}",
        ]
        if buf.restarted:
            status.append("the Python session was restarted")
        text += "\n— " + " · ".join(x for x in status if x)

        note_fn = getattr(session, "cell_note", None)
        note = note_fn() if callable(note_fn) else None
        if note:
            text += "\n" + note
            ep.rec.event({"kind": "cell_note", "cell": number, "text": note})
        if buf.stopped or getattr(session, "over", False):
            text += "\n" + ep._over_text()
        if getattr(state.active_stream_result, "aborted_early", False):
            reason = str(getattr(state.active_stream_result, "abort_reason", None) or "stream_aborted")
            text += (
                "\n[partial execution — stream aborted early; later statements were not executed]"
                f"\n[aborted: {reason}]"
            )

        full_code = "\n".join(buf.statements)
        ep.rec.cell(
            number,
            full_code,
            {
                "output": joined_output,
                "error": joined_error,
                "stopped": buf.stopped,
                "restarted": buf.restarted,
                "seconds": round(buf.elapsed, 2),
                "calls": buf.calls,
                "step_before": before,
                "step_after": after,
                "turn": ep.turns,
                "streamed": True,
            },
        )
        if moved and hasattr(session, "frames"):
            captured_frames = list(getattr(buf, "frames", []) or [])
            tail = session.frames()
            if isinstance(tail, (list, tuple)):
                if tail:
                    captured_frames.extend(tail)
            elif isinstance(tail, Mapping):
                if tail and (not captured_frames or any(isinstance(v, (list, tuple)) and v for v in tail.values())):
                    captured_frames.append(tail)
            elif tail:
                captured_frames.append(tail)

            if captured_frames:
                has_mapping = any(isinstance(f, Mapping) for f in captured_frames)
                if has_mapping:
                    merged_dict = _merge_latest_camera_frames(captured_frames)
                    if merged_dict:
                        ep.rec.frames(f"cell{number:03d}", merged_dict)
                else:
                    non_mapping = [f for f in captured_frames if f is not None]
                    if non_mapping:
                        ep.rec.frames(f"cell{number:03d}", non_mapping)
        return text

    # ------------------------------------------------------------------
    # Telemetry persistence (Episode._wrap_up)
    # ------------------------------------------------------------------

    def _make_episode_wrap_up_wrapper(self, orig_wrap_up: Callable[..., None]) -> Callable[..., None]:
        adapter = self

        @functools.wraps(orig_wrap_up)
        def wrapped_wrap_up(ep: Any) -> None:
            state = getattr(ep, "_flashcua_state", None)
            try:
                if state is not None and state.compressor is not None:
                    state.compressor.await_if_running(timeout=2.0)
                    state.compressor.close()
            except Exception:
                pass

            try:
                orig_wrap_up(ep)
            finally:
                if state is not None:
                    adapter._flush_turn_r2_commits(ep, state)
                    session = getattr(ep, "session", None)
                    conv = getattr(ep, "conv", None)
                    for entry in list(adapter._installed_session_hooks):
                        target, attr, orig, had_instance_attr = entry
                        if target is session or target is conv:
                            adapter._restore_session_hook(target, attr, orig, had_instance_attr)
                            adapter._installed_session_hooks.remove(entry)
                    state.session_hooked = False
                    state.frames_hooked = False
                    state.conv_hooked = False
                    state.raw_frames_fn = None
                    with state.lock:
                        state.pending_session_frames.clear()
                    if state.preencode_cache is not None and callable(getattr(state.preencode_cache, "telemetry", None)):
                        state.telemetry.vision_cache_stats = dict(state.preencode_cache.telemetry())
                    adapter._shutdown_state_executors(state)
                    with adapter._lock:
                        if state.gateway_id is not None:
                            adapter._gw_thinking.pop(state.gateway_id, None)
                        for gw_attr in ("gw", "gateway"):
                            gw_cur = getattr(ep, gw_attr, None)
                            if gw_cur is not None:
                                adapter._gw_thinking.pop(id(gw_cur), None)
                        adapter._ep_states.pop(id(ep), None)
                    rec = getattr(ep, "rec", None)
                    if rec is not None and hasattr(rec, "write_json"):
                        rec.write_json("flashcua_telemetry.json", state.telemetry.to_dict())

        return wrapped_wrap_up


# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def install_harness_hooks(
    cfg: HarnessConfig,
    *,
    ablation_id: str = "",
    episode_cls: type[Any] | None = None,
    gateway_cls: type[Any] | None = None,
) -> FlashCUAHexaShellAdapter:
    """Install in-memory FlashCUA hooks onto HexaShell Episode/Gateway classes."""
    adapter = FlashCUAHexaShellAdapter(cfg, ablation_id=ablation_id)
    return adapter.install(episode_cls=episode_cls, gateway_cls=gateway_cls)


def _encode_full_keyframe_packet(
    state: _EpisodeRuntimeState,
    kind: str,
    image: np.ndarray,
) -> tuple[Any, Any, bytes, int] | None:
    cam_kind = _classify_camera(kind)
    kf_pkt = None
    if hasattr(state.motion_transport, "encode_observation"):
        cand = state.motion_transport.encode_observation(
            kind,
            image,
            camera_kind=cam_kind,
            tcp_delta=None,
            prev_frame=None,
        )
        if str(getattr(cand, "mode_decision", "")) == "keyframe":
            kf_pkt = cand
    if kf_pkt is None and MotionTransport is not None:
        kf_pkt = MotionTransport("full", quality=state.cfg.jpeg_quality).encode_observation(
            kind,
            image,
            camera_kind=cam_kind,
            prev_frame=None,
        )
    if kf_pkt is None or not getattr(kf_pkt, "views", None):
        return None
    kf_view = kf_pkt.views[0]
    jpeg_bytes = getattr(kf_view, "jpeg_bytes", None)
    if not jpeg_bytes:
        return None
    vw = int(getattr(kf_view, "width", 0) or 0)
    vh = int(getattr(kf_view, "height", 0) or 0)
    vis_tok = (
        estimate_visual_tokens(vw, vh)
        if vw > 0 and vh > 0
        else _visual_tokens_for_image(image)
    )
    return kf_pkt, kf_view, jpeg_bytes, vis_tok


def _insert_missing_skip_keyframe(
    ep: Any,
    state: _EpisodeRuntimeState,
    kind: str,
    image: np.ndarray,
    turn_pics: list[Any],
    *,
    later_pic_ids: set[int],
    conv: Any,
    rec: Any,
) -> tuple[Any, int, Any] | None:
    """Regenerate a skipped frame whose provisional/prior reference was lost by latest-8 retention or trim."""
    built = _encode_full_keyframe_packet(state, kind, image)
    if built is None:
        return None
    kf_pkt, kf_view, jpeg_bytes, vis_tok = built
    raw_caption = str(getattr(kf_view, "caption", None) or kind)
    if conv is None:
        return None
    new_pic = _make_preencoded_picture(conv, jpeg_bytes, raw_caption, kind=kind)
    if rec is not None and hasattr(rec, "picture"):
        new_pic.file = rec.picture(new_pic.number, new_pic.kind, new_pic.data)

    insert_at = len(turn_pics)
    for idx_tp, pic_tp in enumerate(turn_pics):
        if id(pic_tp) in later_pic_ids:
            insert_at = idx_tp
            break
    turn_pics.insert(insert_at, new_pic)
    if len(turn_pics) > PICTURES_PER_TURN:
        turn_pics[:] = turn_pics[-PICTURES_PER_TURN:]
    return new_pic, vis_tok, kf_pkt


def _regenerate_orphaned_keyframe(
    ep: Any,
    state: _EpisodeRuntimeState,
    kind: str,
    image: np.ndarray,
    kept_items: list[tuple[Any, int]],
    turn_pics: Any,
    retained_ids: set[int],
    *,
    conv: Any,
    rec: Any,
) -> tuple[Any, int, Any] | None:
    """Regenerate an orphaned delta/foveated view into a clean full keyframe inside turn_pics."""
    built = _encode_full_keyframe_packet(state, kind, image)
    if built is None:
        return None
    kf_pkt, kf_view, jpeg_bytes, vis_tok = built

    first_pic = kept_items[0][0]
    raw_caption = str(getattr(kf_view, "caption", None) or getattr(first_pic, "caption", None) or kind)
    if conv is not None and isinstance(getattr(conv, "pictures", None), dict) and hasattr(conv, "_count"):
        new_pic = _make_preencoded_picture(conv, jpeg_bytes, raw_caption, kind=kind)
        if rec is not None and hasattr(rec, "picture"):
            new_pic.file = rec.picture(new_pic.number, new_pic.kind, new_pic.data)
    else:
        first_pic.data = jpeg_bytes
        first_pic.caption = raw_caption
        new_pic = first_pic

    orphaned_ids = {id(p) for p, _ in kept_items}
    if isinstance(turn_pics, list):
        replaced = False
        new_list: list[Any] = []
        for p in turn_pics:
            if id(p) in orphaned_ids:
                if not replaced:
                    new_list.append(new_pic)
                    replaced = True
                retained_ids.discard(id(p))
            else:
                new_list.append(p)
        if not replaced:
            new_list.append(new_pic)
        turn_pics[:] = new_list[-PICTURES_PER_TURN:]
    retained_ids.add(id(new_pic))

    return new_pic, vis_tok, kf_pkt


def _canonical_json_digest(val: Any) -> str:
    def _default(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return {"__ndarray__": [list(obj.shape), str(obj.dtype), hashlib.sha256(obj.tobytes()).hexdigest()]}
        if isinstance(obj, (bytes, bytearray)):
            return {"__bytes__": hashlib.sha256(bytes(obj)).hexdigest()}
        try:
            attrs = vars(obj)
            if isinstance(attrs, dict):
                return {"__obj__": type(obj).__qualname__, "attrs": attrs}
        except TypeError:
            pass
        return str(obj)

    try:
        encoded = json.dumps(val, sort_keys=True, separators=(",", ":"), default=_default).encode("utf-8")
    except ValueError:
        encoded = json.dumps(val, sort_keys=True, separators=(",", ":"), default=repr).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _messages_prefix_sig(msgs: Sequence[Mapping[str, Any]]) -> list[str]:
    return [_canonical_json_digest(dict(m)) for m in msgs]


def _mapping_same_snapshot(a: Mapping[Any, Any], b: Mapping[Any, Any]) -> bool:
    if set(a.keys()) != set(b.keys()):
        return False
    for k in a:
        va, vb = a[k], b[k]
        if isinstance(va, np.ndarray) and isinstance(vb, np.ndarray):
            if va.shape != vb.shape or not np.array_equal(va, vb):
                return False
        elif type(va) is not type(vb):
            return False
        elif isinstance(va, list) or isinstance(vb, list):
            return False
        elif va != vb:
            return False
    return True


def _lookup_picture(pictures: Any, ref: Any) -> Any:
    """Safely look up ``ref`` (key or unhashable Picture object) in ``conv.pictures``."""
    if not isinstance(pictures, Mapping):
        return None
    if isinstance(ref, Hashable):
        try:
            if ref in pictures:
                return pictures[ref]
        except TypeError:
            pass
    num = getattr(ref, "number", None)
    if isinstance(num, Hashable):
        try:
            if num in pictures:
                return pictures[num]
        except TypeError:
            pass
    return None


def _unwrap_latest_frame_value(val: Any) -> Any:
    """Return the latest non-empty frame image when a camera entry is a list/tuple, else ``val``."""
    cur = val
    while isinstance(cur, (list, tuple)):
        non_none = [x for x in cur if x is not None]
        if not non_none:
            return None
        cur = non_none[-1]
    return cur


def _merge_latest_camera_frames(entries: Sequence[Any]) -> dict[str, Any]:
    """Merge chronological camera-frame dicts into one ``{cam: latest_image}`` dict."""
    merged: dict[str, Any] = {}

    def _visit(item: Any) -> None:
        if isinstance(item, Mapping):
            for fk, fv in item.items():
                latest = _unwrap_latest_frame_value(fv)
                if latest is not None:
                    merged[str(fk)] = latest
        elif isinstance(item, (list, tuple)):
            for sub in item:
                if isinstance(sub, Mapping):
                    _visit(sub)

    for entry in entries:
        _visit(entry)
    return merged


def _conv_live_camera_kinds(conv: Any) -> set[str]:
    pictures = getattr(conv, "pictures", None)
    kinds: set[str] = set()
    live = getattr(conv, "_live", None)
    if isinstance(live, (list, tuple, set)) and live:
        for item in live:
            pic_obj = _lookup_picture(pictures, item)
            if pic_obj is not None:
                k = str(getattr(pic_obj, "kind", "") or "")
                if k:
                    kinds.add(k)
            elif hasattr(item, "kind"):
                k = str(getattr(item, "kind", "") or "")
                if k:
                    kinds.add(k)
        return kinds
    messages = getattr(conv, "messages", None)
    if isinstance(messages, list):
        for msg in messages:
            content = msg.get("content") if isinstance(msg, Mapping) else None
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, Mapping) or "_picture" not in part:
                    continue
                pic_ref = part["_picture"]
                pic_obj = _lookup_picture(pictures, pic_ref)
                if pic_obj is not None:
                    k = str(getattr(pic_obj, "kind", "") or "")
                    if k:
                        kinds.add(k)
                elif hasattr(pic_ref, "kind"):
                    k = str(getattr(pic_ref, "kind", "") or "")
                    if k:
                        kinds.add(k)
    return kinds


def _sync_conv_live_pictures(conv: Any) -> None:
    messages = getattr(conv, "messages", None)
    if not isinstance(messages, list):
        return
    live = [
        p["_picture"]
        for m in messages
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if isinstance(p, dict) and "_picture" in p
    ]
    if hasattr(conv, "_live"):
        conv._live = live


def _make_preencoded_picture(conv: Any, jpeg_bytes: bytes, caption: str, *, kind: str) -> Any:
    """Create a HexaShell-compatible Picture without re-encoding JPEG bytes."""
    pictures = getattr(conv, "pictures", None)
    if hasattr(conv, "_count") and isinstance(pictures, dict):
        # Use Conversation's Picture dataclass if available via class of existing picture or import.
        conv._count += 1
        num = conv._count
        pic_cls = None
        if pictures:
            pic_cls = type(next(iter(pictures.values())))
        else:
            try:
                from hexashell.runtime.conversation import Picture as pic_cls  # type: ignore[no-redef]
            except ImportError:
                pic_cls = None
        if pic_cls is not None:
            pic = pic_cls(num, caption, jpeg_bytes, pinned=False, kind=kind)
        else:
            pic = _FallbackPicture(num, caption, jpeg_bytes, pinned=False, kind=kind)
        pictures[num] = pic
        return pic
    return _FallbackPicture(1, caption, jpeg_bytes, pinned=False, kind=kind)


@dataclass
class _FallbackPicture:
    number: int
    caption: str
    data: bytes
    pinned: bool = False
    kind: str = "look"
    file: str | None = None

    @property
    def url(self) -> str:
        return "data:image/jpeg;base64," + base64.b64encode(self.data).decode("ascii")

    @property
    def wire_size(self) -> int:
        return 23 + 4 * ((len(self.data) + 2) // 3)


def _wire_from_snapshot(conv: Any, msgs_snap: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if conv is None or not hasattr(conv, "wire"):
        return copy.deepcopy(msgs_snap)
    try:
        conv_clone = copy.copy(conv)
        conv_clone.messages = msgs_snap
        pics = getattr(conv, "pictures", None)
        if isinstance(pics, dict):
            conv_clone.pictures = dict(pics)
        return conv_clone.wire()
    except Exception:
        return copy.deepcopy(msgs_snap)


def _resolve_warmup_target(ep: Any) -> tuple[str, str, bool]:
    flag = os.environ.get("FLASHCUA_DISABLE_WARMUP", "").strip().lower()
    if flag in {"1", "true", "yes", "on"}:
        return ("", "", False)
    s = getattr(ep, "s", None)
    gw = getattr(ep, "gateway", None) or getattr(ep, "gw", None)
    api_base = str(getattr(s, "api_base", None) or getattr(gw, "api_base", None) or "").strip()
    if not api_base:
        gw_url = str(getattr(gw, "url", None) or "").strip()
        if gw_url.endswith("/chat/completions"):
            api_base = gw_url[: -len("/chat/completions")]
        elif gw_url:
            api_base = gw_url
    model_name = str(getattr(s, "model", None) or getattr(gw, "model", None) or "").strip()
    low = api_base.lower()
    if not api_base or "api.example.com" in low or not low.startswith(("http://", "https://")):
        return (api_base, model_name, False)
    return (api_base, model_name, True)


def _normalize_usage(raw_usage: Mapping[str, Any]) -> dict[str, int]:
    if not raw_usage:
        return {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0}
    if "prompt" in raw_usage or "completion" in raw_usage:
        return {
            "prompt": int(raw_usage.get("prompt") or 0),
            "completion": int(raw_usage.get("completion") or 0),
            "cached": int(raw_usage.get("cached") or 0),
            "reasoning": int(raw_usage.get("reasoning") or 0),
        }
    prompt_details = raw_usage.get("prompt_tokens_details") or {}
    compl_details = raw_usage.get("completion_tokens_details") or {}
    return {
        "prompt": int(raw_usage.get("prompt_tokens") or 0),
        "completion": int(raw_usage.get("completion_tokens") or 0),
        "cached": int(prompt_details.get("cached_tokens") or 0),
        "reasoning": int(compl_details.get("reasoning_tokens") or 0),
    }


def _update_episode_count(ep: Any, usage: Mapping[str, int], s: Any) -> None:
    if not usage.get("prompt"):
        ep._counted = None
        return
    back = int(usage.get("completion", 0))
    if getattr(s, "api", "openai") != "anthropic" and not getattr(s, "history_reasoning", False):
        back -= int(usage.get("reasoning", 0))
    ep._counted = int(usage["prompt"]) + max(0, back)
    ep._counted_upto = len(ep.conv.messages)


def _sanitize_stream_tool_calls_with_barrier(
    calls: list[dict[str, Any]],
    *,
    consumed_call_ids: set[str],
    call_bufs: Mapping[str, _StreamedCallBuf],
    call_bufs_by_idx: Mapping[int, _StreamedCallBuf] | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Sanitize streamed tool calls and halt on duplicate IDs or truncated barriers."""
    sanitized: list[dict[str, Any]] = []
    barrier_error: str | None = None
    seen_ids: set[str] = set()
    for idx, call in enumerate(calls):
        cid = str(call.get("id") or "")
        if cid and cid in seen_ids:
            if call_bufs_by_idx and idx in call_bufs_by_idx:
                buf = call_bufs_by_idx[idx]
                fn_dup = call.get("function") or {}
                sanitized.append({
                    **call,
                    "id": f"{cid}__dup{idx}",
                    "function": {
                        **fn_dup,
                        "name": str(fn_dup.get("name") or "python"),
                        "arguments": json.dumps({"code": "\n".join(buf.statements)}),
                    },
                })
            barrier_error = f"duplicate tool_call id ({cid})"
            break
        if not cid and call_bufs_by_idx and idx in call_bufs_by_idx:
            buf = call_bufs_by_idx[idx]
            fn_empty = call.get("function") or {}
            sanitized.append({
                **call,
                "id": f"call__idx{idx}",
                "function": {
                    **fn_empty,
                    "name": str(fn_empty.get("name") or "python"),
                    "arguments": json.dumps({"code": "\n".join(buf.statements)}),
                },
            })
            barrier_error = f"empty tool_call id at index {idx}"
            break
        if cid:
            seen_ids.add(cid)
        fn = call.get("function") or {}
        fn_name = str(fn.get("name") or "")
        raw_args = fn.get("arguments")
        valid_json = False
        if isinstance(raw_args, str):
            try:
                parsed = (
                    strict_json_loads(raw_args)
                    if fn_name == "python"
                    else json.loads(raw_args)
                )
                valid_json = isinstance(parsed, dict)
            except Exception:
                valid_json = False
        elif isinstance(raw_args, dict):
            valid_json = True

        if valid_json:
            if fn_name == "python":
                try:
                    _extract_canonical_python_code(raw_args)
                except ValueError as exc:
                    barrier_error = f"invalid python tool arguments ({exc})"
                    break
            sanitized.append(call)
        elif cid in consumed_call_ids:
            buf = (call_bufs_by_idx.get(idx) if call_bufs_by_idx else None) or call_bufs.get(cid)
            code_joined = "\n".join(buf.statements) if buf else ""
            sanitized.append({
                **call,
                "function": {
                    **fn,
                    "name": fn_name or "python",
                    "arguments": json.dumps({"code": code_joined}),
                },
            })
            # Truncated JSON on this call is a barrier against executing trailing deferred calls.
            barrier_error = (
                f"truncated partially-executed tool call ({fn_name or 'python'})"
            )
            break
        else:
            barrier_error = (
                f"truncated non-python tool call ({fn_name or 'unknown'})"
                if fn_name != "python"
                else "truncated unconsumed python tool call"
            )
            break
    return sanitized, barrier_error


def _sanitize_stream_tool_calls(
    calls: list[dict[str, Any]],
    *,
    consumed_call_ids: set[str],
    call_bufs: Mapping[str, _StreamedCallBuf],
) -> list[dict[str, Any]]:
    """Ensure every tool call persisted to conversation history has valid JSON arguments."""
    sanitized, _ = _sanitize_stream_tool_calls_with_barrier(
        calls,
        consumed_call_ids=consumed_call_ids,
        call_bufs=call_bufs,
    )
    return sanitized


def _records_to_buf(call_id: str, records: list[dict[str, Any]]) -> _StreamedCallBuf:
    buf = _StreamedCallBuf(
        call_id=call_id,
        step_before=records[0]["step_before"] if records else None,
        step_after=records[-1]["step_after"] if records else None,
    )
    for rec in records:
        buf.statements.append(rec["compiled"])
        buf.raw_statements.append(rec["raw"])
        if rec["output"]:
            buf.outputs.append(rec["output"])
        if rec["error"]:
            buf.errors.append(rec["error"])
        buf.calls.extend(rec["calls"])
        buf.frames.extend(rec.get("frames") or [])
        buf.stopped = buf.stopped or rec["stopped"]
        buf.restarted = buf.restarted or rec["restarted"]
        buf.elapsed += rec["elapsed"]
    return buf


class _HttpxSSEStream:
    """Context-managed httpx SSE stream wrapper that cleanly aborts on close()."""

    def __init__(self, http_client: Any, url: str, payload: bytes, timeout_s: float) -> None:
        self._http = http_client
        self._url = url
        self._payload = payload
        self._timeout_s = timeout_s
        self._cm: Any = None
        self._resp: Any = None

    def __enter__(self) -> Iterator[str]:
        self._cm = self._http.stream("POST", self._url, content=self._payload, timeout=self._timeout_s)
        self._resp = self._cm.__enter__()
        if self._resp.status_code != 200:
            self._resp.read()
            text = getattr(self._resp, "text", "")[:400]
            kind = "context" if self._resp.status_code in (400, 413) and "context" in text.lower() else "refused"
            try:
                from hexashell.runtime.llm import GatewayError

                raise GatewayError(f"Gateway HTTP {self._resp.status_code}: {text}", kind, self._resp.status_code)
            except ImportError:
                err = RuntimeError(f"Gateway HTTP {self._resp.status_code} ({kind}): {text}")
                err.kind = kind  # type: ignore[attr-defined]
                raise err
        return self._iter_lines()

    def _iter_lines(self) -> Iterator[str]:
        buf = b""
        for chunk in self._resp.iter_bytes():
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                yield line.decode("utf-8", "replace").rstrip("\r")
        if buf:
            yield buf.decode("utf-8", "replace").rstrip("\r")

    def close(self) -> None:
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._cm is not None:
            self._cm.__exit__(exc_type, exc, tb)


def _reply_to_sse_chunks(reply: Any) -> Iterator[dict[str, Any]]:
    """Fallback adapter converting a synchronous Reply into SSE delta chunks."""
    text = getattr(reply, "text", "") or ""
    if text:
        yield {"choices": [{"delta": {"content": text}}]}
    calls = list(getattr(reply, "calls", []) or [])
    for idx, call in enumerate(calls):
        fn = call.get("function") or {}
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps(args or {})
        yield {
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": idx,
                        "id": call.get("id") or f"call_{idx}",
                        "type": "function",
                        "function": {"name": fn.get("name", "python"), "arguments": args},
                    }]
                }
            }]
        }
    yield {"choices": [{"delta": {}}], "usage": dict(getattr(reply, "usage", {}) or {})}


def _tag_keyframe_node(state: _EpisodeRuntimeState, kind: str, pic: Any) -> int:
    with state.lock:
        fid = getattr(pic, "number", None)
        if not isinstance(fid, int) or isinstance(fid, bool) or fid in state.delivered_frame_nodes:
            state.next_frame_id += 1
            fid = state.next_frame_id
        setattr(pic, "_flashcua_frame_id", fid)
        setattr(pic, "_flashcua_parent_frame_id", None)
        setattr(pic, "_flashcua_view_type", "keyframe")
        state.delivered_frame_nodes[fid] = {
            "frame_id": fid,
            "parent_frame_id": None,
            "view_type": "keyframe",
            "cam": kind,
            "pic_obj": pic,
        }
        state.live_keyframe_id_by_cam[kind] = fid
    return fid


def _conv_live_frame_ids(conv: Any) -> set[int]:
    pictures = getattr(conv, "pictures", None)
    fids: set[int] = set()
    live = getattr(conv, "_live", None)
    if isinstance(live, (list, tuple, set)) and live:
        for item in live:
            pic_obj = _lookup_picture(pictures, item)
            target = pic_obj if pic_obj is not None else item
            fid = getattr(target, "_flashcua_frame_id", None)
            if isinstance(fid, int):
                fids.add(fid)
            elif isinstance(getattr(target, "number", None), int):
                fids.add(int(target.number))
        return fids
    messages = getattr(conv, "messages", None)
    if isinstance(messages, list):
        for msg in messages:
            content = msg.get("content") if isinstance(msg, Mapping) else None
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, Mapping) or "_picture" not in part:
                    continue
                pic_ref = part["_picture"]
                pic_obj = _lookup_picture(pictures, pic_ref)
                target = pic_obj if pic_obj is not None else pic_ref
                fid = getattr(target, "_flashcua_frame_id", None)
                if isinstance(fid, int):
                    fids.add(fid)
                elif isinstance(getattr(target, "number", None), int):
                    fids.add(int(target.number))
    return fids


def _normalize_tool_outcome(raw_out: Any) -> tuple[str, bool]:
    """Normalize string or Mapping tool outputs into ``(text, failed)`` consistently."""
    if isinstance(raw_out, Mapping):
        text = str(raw_out.get("output") or "")
        err = raw_out.get("error")
        if err and str(err) not in text:
            text = (text.rstrip("\n") + "\n" if text.strip() else "") + str(err)
        failed = (
            (not bool(raw_out.get("ok", True)))
            or bool(raw_out.get("halt"))
            or bool(err)
            or bool(_TOOL_ERROR_RE.search(text))
        )
        return text, failed
    text = str(raw_out)
    return text, bool(_TOOL_ERROR_RE.search(text))


def _is_pure_safe_expr(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Call, ast.Lambda, ast.Yield, ast.YieldFrom, ast.Await, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return False
    return True


_ALLOWED_COMPILED_ROBOT_METHODS = frozenset({
    "find", "move", "goto", "grip", "gripper", "both", "look", "to_world", "measure",
    "wait", "state", "home", "drive", "arc", "camera", "to_pixel", "push_arc", "rim_pick",
})


_ALLOWED_COMPILED_BUILTINS = frozenset({
    "RuntimeError", "__flashcua_finish__", "bool", "dict", "float", "getattr", "hasattr", "int", "isinstance", "len", "list", "print", "str", "tuple",
})


def _extract_flashcua_finish_from_exec(
    out_text: str,
    compiled_stmt: str,
    *,
    had_error: bool,
) -> tuple[str, dict[str, Any] | None]:
    """Parse ``__FLASHCUA_FINISH__=`` stdout sentinel (or direct literal AST call on stub kernels)."""
    payload: dict[str, Any] | None = None
    kept_lines: list[str] = []
    for ln in out_text.splitlines():
        s = ln.strip()
        if s.startswith(_FLASHCUA_FINISH_SENTINEL):
            raw_json = s[len(_FLASHCUA_FINISH_SENTINEL) :].strip()
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, Mapping):
                    payload = {"ok": bool(parsed.get("ok", True)), "summary": str(parsed.get("summary") or "")}
            except Exception:
                pass
        else:
            kept_lines.append(ln)
    cleaned_out = "\n".join(kept_lines)
    if out_text.endswith("\n") and cleaned_out and not cleaned_out.endswith("\n"):
        cleaned_out += "\n"

    if payload is None and not had_error and "__flashcua_finish__" in compiled_stmt:
        try:
            mod = ast.parse(compiled_stmt)
        except SyntaxError:
            mod = None
        if mod is not None:
            for stmt_node in mod.body:
                if (
                    isinstance(stmt_node, ast.Expr)
                    and isinstance(stmt_node.value, ast.Call)
                    and isinstance(stmt_node.value.func, ast.Name)
                    and stmt_node.value.func.id == "__flashcua_finish__"
                ):
                    c = stmt_node.value
                    f_ok = True
                    f_sum = ""
                    if c.args:
                        try:
                            f_ok = bool(ast.literal_eval(c.args[0]))
                        except Exception:
                            f_ok = True
                    if len(c.args) > 1:
                        try:
                            val_s = ast.literal_eval(c.args[1])
                            f_sum = "" if val_s is None else str(val_s)
                        except Exception:
                            pass
                    for kw in c.keywords:
                        if kw.arg in ("ok", "success"):
                            try:
                                f_ok = bool(ast.literal_eval(kw.value))
                            except Exception:
                                pass
                        elif kw.arg in ("summary", "message", "result"):
                            try:
                                val_s = ast.literal_eval(kw.value)
                                f_sum = "" if val_s is None else str(val_s)
                            except Exception:
                                pass
                    payload = {"ok": f_ok, "summary": f_sum}
    return cleaned_out, payload


def _is_compiled_ril_only_ast(compiled_code: str) -> bool:
    try:
        mod = ast.parse(compiled_code)
    except SyntaxError:
        return False
    for stmt in mod.body:
        for node in ast.walk(stmt):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                return False
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "robot":
                    if fn.attr not in _ALLOWED_COMPILED_ROBOT_METHODS:
                        return False
                elif isinstance(fn, ast.Name) and (fn.id.startswith(("_ril_", "_fc_")) or fn.id in _ALLOWED_COMPILED_BUILTINS):
                    continue
                else:
                    return False
    return True


def _nudge_text_for_state(ep: Any, state: _EpisodeRuntimeState) -> str:
    use_raw_no_tools = bool(
        state.cfg.enable_ril_dsl and getattr(state.cfg, "raw_flashcua_no_tools", False)
    )
    if use_raw_no_tools:
        if state.cfg.dual_arm:
            return (
                'The episode is still running. Continue with raw FlashCUA blocks such as '
                '«state!» / «find!"head","object"» / «goto!right,0.2,0.1,0.8» or «py!\n...\n», '
                'or finish with «finish!True,"summary"».'
            )
        return (
            'The episode is still running. Continue with raw FlashCUA blocks such as '
            '«find!"agentview","object"» / «goto!0.1,0.2,0.3» or «py!\n...\n», '
            'or finish with «finish!True,"summary"».'
        )
    return ep.session.nudge_text()


def _extract_safe_ril_fallback_source(raw_text: str, *, dual_arm: bool = False) -> str:
    """Extract only explicit FlashCUA ``«...»`` action blocks (outside strings/comments/thinking)."""
    if not raw_text or not contains_flashcua_blocks(raw_text):
        return ""
    blocks = extract_flashcua_blocks(raw_text)
    return "\n".join(f"«{b}»" for b in blocks if b.strip())


def _count_ril_macros_in_source(src: str, *, dual_arm: bool = False) -> int:
    """Count FlashCUA ``«...»`` actions outside strings, comments, and ``<think>`` blocks."""
    if not src:
        return 0
    try:
        return int(count_flashcua_actions(src, dual_arm=dual_arm))
    except (ValueError, SyntaxError):
        return 0


def _make_episode_perception_fn(ep: Any, state: _EpisodeRuntimeState) -> Callable[..., Any]:
    """Build an immutable host-side perception dispatch callback for mid-stream RIL perception (P0-06)."""
    orig_dispatch = state.orig_dispatch_fn

    def _to_jsonable_map(obj: Any) -> dict[str, Any] | None:
        if isinstance(obj, Mapping):
            raw = dict(obj)
        elif hasattr(obj, "__dict__") and isinstance(getattr(obj, "__dict__", None), Mapping):
            raw = {k: v for k, v in vars(obj).items() if not str(k).startswith("_")}
        else:
            raw = {}
            for attr in ("xyz", "center", "bbox", "pose", "position", "point", "ok", "output", "error", "found"):
                if hasattr(obj, attr):
                    raw[attr] = getattr(obj, attr)
        if not raw:
            return None
        try:
            json.dumps(raw)
            return raw
        except Exception:
            safe: dict[str, Any] = {}
            for k, v in raw.items():
                try:
                    json.dumps(v)
                    safe[str(k)] = v
                except Exception:
                    if isinstance(v, (tuple, list)):
                        try:
                            lv = list(v)
                            json.dumps(lv)
                            safe[str(k)] = lv
                        except Exception:
                            pass
            return safe or None

    def _find_kernel_ns(kernel_obj: Any) -> dict[str, Any] | None:
        if kernel_obj is None:
            return None
        try:
            kvars = vars(kernel_obj)
        except TypeError:
            return None
        for v in kvars.values():
            if isinstance(v, dict) and "robot" in v:
                return v
        return None

    def _perception_fn(
        op_name: str,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        target_var: str | None = None,
        compiled: str | None = None,
    ) -> Any:
        canon_op = "to_world" if op_name == "world" else op_name
        if not (is_flashcua_perception_action(op_name) or canon_op in ("find", "look", "to_world", "measure", "state")):
            raise ValueError(f"Disallowed perception operation: {op_name!r}")
        kernel = getattr(ep, "kernel", None)
        kernel_ns = _find_kernel_ns(kernel)
        is_hexashell_kernel = type(kernel).__module__.startswith("hexashell") if kernel is not None else False
        if (
            compiled
            and kernel is not None
            and (kernel_ns is not None or is_hexashell_kernel)
            and callable(getattr(kernel, "run", None))
            and _is_compiled_ril_only_ast(compiled)
        ):
            try:
                kres = kernel.run(compiled)
            except Exception as exc:
                return {
                    "ok": False,
                    "output": "",
                    "error": f"{type(exc).__name__}: {exc}",
                    "value": None,
                    "calls": [{"name": canon_op}],
                }
            k_out = str(getattr(kres, "output", "") or "")
            k_err = getattr(kres, "error", None)
            k_ok = not bool(k_err) and not bool(getattr(kres, "stopped", False)) and not bool(getattr(kres, "restarted", False))
            k_val = (
                kernel_ns.get(target_var)
                if (kernel_ns is not None and target_var and target_var in kernel_ns)
                else None
            )
            return {
                "ok": k_ok,
                "output": k_out,
                "error": str(k_err) if k_err else None,
                "value": k_val,
                "calls": list(getattr(kres, "calls", None) or [{"name": canon_op}]),
            }

        dispatch_fn = orig_dispatch if callable(orig_dispatch) else getattr(getattr(ep, "session", None), "dispatch", None)
        if not callable(dispatch_fn):
            raise RuntimeError("Episode session dispatch is unavailable for perception")
        t_p0 = time.perf_counter()
        try:
            res = dispatch_fn(canon_op, tuple(args), dict(kwargs or {}))
        except Exception as exc:
            t_p = max(0.0, time.perf_counter() - t_p0)
            if canon_op in ("find", "measure", "to_world"):
                state.telemetry.sam3_s.append(t_p)
            else:
                state.telemetry.sim_dispatch_s.append(t_p)
            return {
                "ok": False,
                "output": "",
                "error": f"{type(exc).__name__}: {exc}",
                "value": None,
                "calls": [{"name": op_name}],
            }
        t_p = max(0.0, time.perf_counter() - t_p0)
        if canon_op in ("find", "measure", "to_world"):
            state.telemetry.sam3_s.append(t_p)
        else:
            state.telemetry.sim_dispatch_s.append(t_p)
        if isinstance(res, Mapping):
            err = res.get("error")
            ok = bool(res.get("ok", err is None))
            out_text = str(res.get("output", "")) if res.get("output") is not None else json.dumps(res, default=str)
            val = res.get("value", res)
        else:
            err = getattr(res, "error", None)
            ok = bool(getattr(res, "ok", err is None))
            out_attr = getattr(res, "output", None)
            out_text = str(out_attr) if out_attr is not None else str(res)
            val = res
        if target_var and isinstance(target_var, str) and target_var.isidentifier():
            if kernel_ns is not None:
                kernel_ns[target_var] = res
            elif kernel is not None and callable(getattr(kernel, "run", None)):
                bind_map = _to_jsonable_map(res)
                bound_ok = False
                if bind_map is not None:
                    try:
                        encoded = json.dumps(bind_map)
                        kernel.run(
                            f"{target_var} = __import__('types').SimpleNamespace(**__import__('json').loads({encoded!r}))"
                        )
                        bound_ok = True
                    except Exception:
                        pass
                if not bound_ok:
                    try:
                        encoded_val = json.dumps(res)
                        kernel.run(f"{target_var} = __import__('json').loads({encoded_val!r})")
                        bound_ok = True
                    except Exception:
                        pass
                if not bound_ok:
                    try:
                        fallback_enc = json.dumps({"ok": bool(ok), "output": out_text[:4000]})
                        kernel.run(
                            f"{target_var} = __import__('types').SimpleNamespace(**__import__('json').loads({fallback_enc!r}))"
                        )
                    except Exception:
                        pass
        return {
            "ok": ok,
            "output": out_text,
            "error": str(err) if err else None,
            "value": val,
            "calls": [{"name": canon_op}],
        }

    return _perception_fn
