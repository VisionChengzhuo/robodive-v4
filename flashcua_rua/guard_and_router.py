"""Galbot-RUA-inspired Harness Upgrades for FlashCUA-RUA:
  1. ASTLookaheadPolicy: Static safety allowlist/blocklist for Stage-1 TailPrefillOverlap.
  2. CodeAsGuard (L0-L3) + EpochController: Zero-VLM <4 ms/frame pure-CPU physical guard
     with millisecond SSE preemption and anti-thrashing cooldown.
  3. TriSpeedBrainRouter: Single append-only KV prefix dynamic reasoning effort router
     (routine turns `off`, automatic escalation `low`/`medium` on errors or guard aborts).

Original FlashCUA-RUA implementation; zero `/dev/shm` writes; pure in-memory NumPy/PIL/OpenCV.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore


# ---------------------------------------------------------------------------
# 1. AST Lookahead Safety Policy (Zero-Drop Speculative Tail Prefill Gate)
# ---------------------------------------------------------------------------

_LOOKAHEAD_SAFE_OPS: frozenset[str] = frozenset(
    {"goto", "both", "home", "wait", "arc", "drive", "look", "state"}
)
_LOOKAHEAD_FORBIDDEN_OPS: frozenset[str] = frozenset(
    {
        "gripper",
        "grip",
        "find",
        "measure",
        "to_world",
        "world",
        "camera",
        "to_pixel",
        "push_arc",
        "rim_pick",
        "py",
        "finish",
        "done",
        "abort",
        "sync",
    }
)
_CLOSE_GRIP_VALUES: frozenset[str] = frozenset({"0", "0.0", "close", "'close'", '"close"', "false"})


@dataclass
class LookaheadDecision:
    allowed: bool
    reason: str
    op_name: str


@dataclass
class LookaheadStats:
    allowed_count: int = 0
    blocked_count: int = 0
    block_reasons: dict[str, int] = field(default_factory=dict)

    def record(self, dec: LookaheadDecision) -> None:
        if dec.allowed:
            self.allowed_count += 1
        else:
            self.blocked_count += 1
            self.block_reasons[dec.reason] = self.block_reasons.get(dec.reason, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "lookahead_allowed": self.allowed_count,
            "lookahead_blocked": self.blocked_count,
            "lookahead_block_reasons": dict(self.block_reasons),
        }


class ASTLookaheadPolicy:
    """Static safety gate deciding whether an executing robot call permits speculative tail prefill."""

    def __init__(self, *, dual_arm: bool = False, min_safe_z: float | None = None) -> None:
        self.dual_arm = bool(dual_arm)
        # Contact-adjacent z threshold: LIBERO tabletop z~0.0 (<0.04m is contact);
        # RoboDojo ARX-X5 tabletop z~0.76 (<0.805m is contact).
        self.min_safe_z = float(min_safe_z) if min_safe_z is not None else (0.805 if dual_arm else 0.04)
        self.stats = LookaheadStats()

    def evaluate_dispatch(
        self,
        op_name: str,
        args: Sequence[Any] = (),
        kwargs: dict[str, Any] | None = None,
        *,
        cooldown_active: bool = False,
    ) -> LookaheadDecision:
        op = str(op_name or "").strip().lower()
        kw = kwargs or {}

        if cooldown_active:
            dec = LookaheadDecision(False, "guard_cooldown_serial", op)
            self.stats.record(dec)
            return dec

        if op in _LOOKAHEAD_FORBIDDEN_OPS:
            dec = LookaheadDecision(False, f"forbidden_op:{op}", op)
            self.stats.record(dec)
            return dec

        if op not in _LOOKAHEAD_SAFE_OPS:
            dec = LookaheadDecision(False, f"unknown_op:{op}", op)
            self.stats.record(dec)
            return dec

        # Block any motion that simultaneously commands gripper close
        for gk in ("grip", "gripper", "close"):
            if gk in kw and kw[gk] is not None:
                val = str(kw[gk]).strip().lower()
                if gk == "close":
                    if bool(kw[gk]):
                        dec = LookaheadDecision(False, "contact_close_kwarg", op)
                        self.stats.record(dec)
                        return dec
                elif val in _CLOSE_GRIP_VALUES:
                    dec = LookaheadDecision(False, "contact_close_kwarg", op)
                    self.stats.record(dec)
                    return dec
                else:
                    try:
                        if float(val) <= 0.15:
                            dec = LookaheadDecision(False, "contact_close_numeric", op)
                            self.stats.record(dec)
                            return dec
                    except Exception:
                        pass

        # Block low-z final grasp/place descent (contact-sensitive)
        if op in ("goto", "both"):
            z_vals = self._extract_target_zs(args, kw)
            if z_vals and min(z_vals) < self.min_safe_z:
                dec = LookaheadDecision(False, f"low_z_contact:{min(z_vals):.3f}", op)
                self.stats.record(dec)
                return dec

        dec = LookaheadDecision(True, "safe_transit_tail", op)
        self.stats.record(dec)
        return dec

    @staticmethod
    def _extract_target_zs(args: Sequence[Any], kw: dict[str, Any]) -> list[float]:
        zs: list[float] = []
        candidates: list[Any] = list(args)
        for k in ("xyz", "pos", "target", "left", "right"):
            if k in kw and kw[k] is not None:
                candidates.append(kw[k])
        for c in candidates:
            if isinstance(c, (tuple, list)) and len(c) >= 3:
                try:
                    z = float(c[2])
                    if math.isfinite(z):
                        zs.append(z)
                except Exception:
                    pass
        return zs


# ---------------------------------------------------------------------------
# 2. EpochController + Code-as-Guard (L0-L3, <4 ms/frame Pure CPU)
# ---------------------------------------------------------------------------

_L0_MUTED_STAGE_RE = re.compile(
    r"(?:push|sweep|pour|wipe|fold|stir|drive|slide|drag|press|turn|screw|insert)",
    re.IGNORECASE,
)


@dataclass
class GuardVerdict:
    triggered: bool
    level: str  # "ok" | "L1_slip" | "L1_stall" | "L2_scene_diff" | "L3_ncc_drift"
    action: str  # "none" | "jit_steer" | "abort"
    reason: str
    cpu_ms: float
    metrics: dict[str, Any] = field(default_factory=dict)


class EpochController:
    """Monotonic epoch barrier with millisecond abort callbacks and anti-thrashing cooldown."""

    def __init__(self, *, rollback_cooldown_threshold: int = 2, cooldown_turns: int = 1) -> None:
        self._lock = threading.Lock()
        self._epoch: int = 1
        self._callbacks: list[Callable[[int, str], None]] = []
        self._consecutive_rollbacks: int = 0
        self._cooldown_remaining: int = 0
        self._cooldown_threshold = max(1, int(rollback_cooldown_threshold))
        self._cooldown_turns = max(1, int(cooldown_turns))
        self.abort_latencies_ms: list[float] = []
        self.cooldown_fallbacks: int = 0

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    @property
    def in_cooldown(self) -> bool:
        with self._lock:
            return self._cooldown_remaining > 0

    def register_abort_callback(self, cb: Callable[[int, str], None]) -> Callable[[], None]:
        with self._lock:
            self._callbacks.append(cb)

        def _unreg() -> None:
            with self._lock:
                try:
                    self._callbacks.remove(cb)
                except ValueError:
                    pass

        return _unreg

    def preempt(self, reason: str) -> int:
        t0 = time.perf_counter()
        with self._lock:
            self._epoch += 1
            new_epoch = self._epoch
            self._consecutive_rollbacks += 1
            if self._consecutive_rollbacks >= self._cooldown_threshold:
                self._cooldown_remaining = max(self._cooldown_remaining, self._cooldown_turns)
                self.cooldown_fallbacks += 1
            cbs = list(self._callbacks)
        for cb in cbs:
            try:
                cb(new_epoch, reason)
            except Exception:
                pass
        dt_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.abort_latencies_ms.append(round(dt_ms, 4))
        return new_epoch

    def on_clean_turn(self) -> None:
        with self._lock:
            self._consecutive_rollbacks = 0
            if self._cooldown_remaining > 0:
                self._cooldown_remaining -= 1


class CodeAsGuard:
    """Zero-VLM <4 ms/frame CPU physical safety guard (L0-L3)."""

    def __init__(
        self,
        *,
        epoch_ctrl: EpochController | None = None,
        stall_min_mm: float = 2.5,
        stall_cmd_min_mm: float = 30.0,
        blocked_streak_threshold: int = 1,
        scene_diff_threshold: float = 0.16,
        ncc_min_score: float = 0.45,
        ncc_jit_px: float = 4.0,
        ncc_abort_px: float = 22.0,
        mm_per_px: float = 2.5,
    ) -> None:
        self.epoch_ctrl = epoch_ctrl or EpochController()
        self.stall_min_mm = float(stall_min_mm)
        self.stall_cmd_min_mm = float(stall_cmd_min_mm)
        self.blocked_streak_threshold = max(1, int(blocked_streak_threshold))
        self._blocked_streak: int = 0
        self.scene_diff_threshold = float(scene_diff_threshold)
        self.ncc_min_score = float(ncc_min_score)
        self.ncc_jit_px = float(ncc_jit_px)
        self.ncc_abort_px = float(ncc_abort_px)
        self.mm_per_px = float(mm_per_px)

        self._prev_holding: dict[str, bool] = {}
        self._slip_streak: dict[str, int] = {}
        self._prev_gray_norm: np.ndarray | None = None
        self._target_patch: np.ndarray | None = None
        self._target_center_xy: tuple[int, int] | None = None

        self.frames_total: int = 0
        self.cpu_ms_samples: list[float] = []
        self.aborts_total: int = 0
        self.aborts_prop: int = 0
        self.aborts_diff: int = 0
        self.aborts_ncc: int = 0
        self.jit_rebind_hits: int = 0
        self.events: list[dict[str, Any]] = []

    def is_visual_muted_l0(self, stage_hint: str) -> bool:
        """L0 stage-semantic auto-muter: silence scene_diff during intentional scene changes."""
        return bool(_L0_MUTED_STAGE_RE.search(stage_hint or ""))

    def set_target_patch_l3(self, frame_rgb: np.ndarray, center_xy: tuple[int, int], half_size: int = 24) -> None:
        gray = self._to_small_gray(frame_rgb, target_w=frame_rgb.shape[1], target_h=frame_rgb.shape[0])
        h, w = gray.shape
        cx = max(half_size, min(w - half_size, int(center_xy[0])))
        cy = max(half_size, min(h - half_size, int(center_xy[1])))
        self._target_patch = gray[cy - half_size : cy + half_size, cx - half_size : cx + half_size].copy()
        self._target_center_xy = (cx, cy)

    def check_step(
        self,
        *,
        holding_by_arm: dict[str, bool] | None = None,
        commanded_open_arms: Sequence[str] = (),
        cmd_dist_mm: float | None = None,
        actual_dist_mm: float | None = None,
        blocked: bool = False,
        frame_rgb: np.ndarray | None = None,
        stage_hint: str = "",
        arm_mask_box_norm: tuple[float, float, float, float] = (0.35, 0.0, 0.65, 0.55),
    ) -> GuardVerdict:
        t0 = time.perf_counter()
        self.frames_total += 1
        opened = {str(a).lower() for a in commanded_open_arms}

        # --- L1a: Proprioceptive 2-tick slip/drop guard ---
        if holding_by_arm:
            for arm, now_hold in holding_by_arm.items():
                ak = str(arm).lower()
                was_hold = self._prev_holding.get(ak, False)
                if was_hold and (not now_hold) and (ak not in opened):
                    self._slip_streak[ak] = self._slip_streak.get(ak, 0) + 1
                    if self._slip_streak[ak] >= 2:
                        self._prev_holding[ak] = False
                        streak = self._slip_streak[ak]
                        self._slip_streak[ak] = 0
                        verdict = self._finalize(
                            t0, True, "L1_slip", "abort",
                            f"arm={ak} dropped held object (2-tick proprioceptive slip)",
                            {"arm": ak, "streak": streak},
                        )
                        self.aborts_prop += 1
                        self.epoch_ctrl.preempt(verdict.reason)
                        return verdict
                else:
                    self._slip_streak[ak] = 0
                    self._prev_holding[ak] = bool(now_hold)

        # --- L1b: Proprioceptive stall / wedged guard (<2.5 mm progress on >30 mm move) ---
        if blocked:
            self._blocked_streak += 1
        else:
            self._blocked_streak = 0
        blocked_tripped = blocked and (self._blocked_streak >= self.blocked_streak_threshold)
        if blocked_tripped or (
            cmd_dist_mm is not None
            and actual_dist_mm is not None
            and cmd_dist_mm >= self.stall_cmd_min_mm
            and actual_dist_mm < self.stall_min_mm
        ):
            self._blocked_streak = 0
            verdict = self._finalize(
                t0, True, "L1_stall", "abort",
                f"arm stalled/blocked (cmd={cmd_dist_mm}mm, actual={actual_dist_mm}mm, blocked={blocked})",
                {"cmd_dist_mm": cmd_dist_mm, "actual_dist_mm": actual_dist_mm, "blocked": blocked},
            )
            self.aborts_prop += 1
            self.epoch_ctrl.preempt(verdict.reason)
            return verdict

        # --- L2: Shadow-normalized arm-masked workspace scene_diff ---
        if frame_rgb is not None and not self.is_visual_muted_l0(stage_hint):
            small = self._to_small_gray(frame_rgb, target_w=160, target_h=120)
            norm = (small - float(small.mean())) / (float(small.std()) + 1e-5)
            if self._prev_gray_norm is not None and self._prev_gray_norm.shape == norm.shape:
                diff = np.abs(norm - self._prev_gray_norm)
                # Mask out robot arm entry corridor (normalized x0, y0, x1, y1)
                h, w = diff.shape
                x0, y0, x1, y1 = arm_mask_box_norm
                mask = np.ones((h, w), dtype=np.bool_)
                mask[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)] = False
                # Fraction of unmasked workspace pixels with >1.8 sigma normalized jump
                changed_frac = float((diff[mask] > 1.8).mean()) if mask.any() else 0.0
                self._prev_gray_norm = norm
                if changed_frac >= self.scene_diff_threshold:
                    verdict = self._finalize(
                        t0, True, "L2_scene_diff", "abort",
                        f"unexpected workspace disturbance (scene_diff={changed_frac:.3f} >= {self.scene_diff_threshold})",
                        {"scene_diff": round(changed_frac, 4)},
                    )
                    self.aborts_diff += 1
                    self.epoch_ctrl.preempt(verdict.reason)
                    return verdict
            else:
                self._prev_gray_norm = norm

        # --- L3: Fast Target-Patch NCC Drift Tracker ---
        if frame_rgb is not None and self._target_patch is not None and self._target_center_xy is not None:
            drift = self._track_patch_ncc(frame_rgb)
            if drift is not None:
                score, dx, dy, dist_px = drift
                dist_mm = dist_px * self.mm_per_px
                if score >= self.ncc_min_score:
                    if dist_px >= self.ncc_abort_px:
                        verdict = self._finalize(
                            t0, True, "L3_ncc_drift", "abort",
                            f"target drifted {dist_mm:.1f}mm ({dist_px:.1f}px, ncc={score:.2f})",
                            {"dx_px": dx, "dy_px": dy, "dist_mm": round(dist_mm, 1), "ncc": round(score, 3)},
                        )
                        self.aborts_ncc += 1
                        self.epoch_ctrl.preempt(verdict.reason)
                        return verdict
                    if dist_px >= self.ncc_jit_px:
                        self.jit_rebind_hits += 1
                        return self._finalize(
                            t0, False, "L3_ncc_drift", "jit_steer",
                            f"target shifted {dist_mm:.1f}mm ({dist_px:.1f}px); JIT steer advised",
                            {"dx_px": dx, "dy_px": dy, "dist_mm": round(dist_mm, 1), "ncc": round(score, 3)},
                        )

        return self._finalize(t0, False, "ok", "none", "ok", {})

    def _track_patch_ncc(self, frame_rgb: np.ndarray) -> tuple[float, float, float, float] | None:
        assert self._target_patch is not None and self._target_center_xy is not None
        gray = self._to_small_gray(frame_rgb, target_w=frame_rgb.shape[1], target_h=frame_rgb.shape[0])
        ph, pw = self._target_patch.shape
        cx, cy = self._target_center_xy
        # Local search window (+/- 40 px) keeps latency < 1.5 ms
        rad = 40
        h, w = gray.shape
        x0 = max(0, cx - pw // 2 - rad)
        y0 = max(0, cy - ph // 2 - rad)
        x1 = min(w, cx + pw // 2 + rad)
        y1 = min(h, cy + ph // 2 + rad)
        roi = gray[y0:y1, x0:x1]
        if roi.shape[0] < ph or roi.shape[1] < pw:
            return None
        if cv2 is not None:
            res = cv2.matchTemplate(roi, self._target_patch, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            new_cx = x0 + max_loc[0] + pw / 2.0
            new_cy = y0 + max_loc[1] + ph / 2.0
            dx, dy = new_cx - cx, new_cy - cy
            return float(max_val), float(dx), float(dy), float(math.hypot(dx, dy))
        return None

    @staticmethod
    def _to_small_gray(frame_rgb: np.ndarray, *, target_w: int, target_h: int) -> np.ndarray:
        arr = np.asarray(frame_rgb)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            # Fast integer luma approximation
            gray = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)
        else:
            gray = arr.astype(np.float32)
        h, w = gray.shape[:2]
        if w != target_w or h != target_h:
            if cv2 is not None:
                gray = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
            else:
                ys = np.linspace(0, h - 1, target_h).astype(np.int32)
                xs = np.linspace(0, w - 1, target_w).astype(np.int32)
                gray = gray[np.ix_(ys, xs)]
        return gray

    def _finalize(
        self, t0: float, triggered: bool, level: str, action: str, reason: str, metrics: dict[str, Any]
    ) -> GuardVerdict:
        cpu_ms = (time.perf_counter() - t0) * 1000.0
        self.cpu_ms_samples.append(round(cpu_ms, 4))
        if triggered:
            self.aborts_total += 1
            self.events.append({"level": level, "action": action, "reason": reason, "cpu_ms": round(cpu_ms, 3), **metrics})
        return GuardVerdict(triggered=triggered, level=level, action=action, reason=reason, cpu_ms=cpu_ms, metrics=metrics)

    def stats_dict(self) -> dict[str, Any]:
        s = sorted(self.cpu_ms_samples)
        med = s[len(s) // 2] if s else 0.0
        p95 = s[int(0.95 * (len(s) - 1))] if s else 0.0
        ab = sorted(self.epoch_ctrl.abort_latencies_ms)
        ab_med = ab[len(ab) // 2] if ab else 0.0
        return {
            "guard_frames_total": self.frames_total,
            "guard_cpu_ms_med": round(med, 3),
            "guard_cpu_ms_p95": round(p95, 3),
            "guard_aborts_total": self.aborts_total,
            "guard_aborts_prop": self.aborts_prop,
            "guard_aborts_diff": self.aborts_diff,
            "guard_aborts_ncc": self.aborts_ncc,
            "jit_rebind_hits": self.jit_rebind_hits,
            "tcp_abort_ms_med": round(ab_med, 3),
            "guard_cooldown_fallbacks": self.epoch_ctrl.cooldown_fallbacks,
            "epoch": self.epoch_ctrl.epoch,
        }


# ---------------------------------------------------------------------------
# 3. Single-Prefix Tri-Speed BrainRouter (`shared_append_only` KV Cache)
# ---------------------------------------------------------------------------

_RECOVERY_ERROR_RE = re.compile(
    r"(?:NotExecuted|BLOCKED|missed|slipped out|closed fully|ValueError|RuntimeError|Traceback|NOT FOUND|short of target)",
    re.IGNORECASE,
)


@dataclass
class BrainRouteDecision:
    thinking_mode: str  # "off" | "low" | "medium"
    reason: str
    turn: int


class TriSpeedBrainRouter:
    """Routes per-turn reasoning effort (`off` / `low` / `medium`) over ONE shared KV prefix.

    Designed for SFT models (`thinking=off` on routine turns for ~1-2s/turn speed) that still
    benefit from targeted brief reasoning on turn 0 (optional) or immediately after a failure,
    blocked move, missed grasp, or Code-as-Guard preemption.
    """

    def __init__(
        self,
        *,
        base_mode: str = "off",
        turn0_mode: str = "low",
        recovery_mode: str = "low",
        deep_recovery_mode: str = "medium",
        min_remaining_budget_s: float = 45.0,
    ) -> None:
        self.base_mode = str(base_mode)
        self.turn0_mode = str(turn0_mode)
        self.recovery_mode = str(recovery_mode)
        self.deep_recovery_mode = str(deep_recovery_mode)
        self.min_remaining_budget_s = float(min_remaining_budget_s)
        self._consecutive_failures: int = 0
        self.route_counts: dict[str, int] = {"off": 0, "low": 0, "medium": 0}
        self.escalations: int = 0

    def route(
        self,
        *,
        turn: int,
        last_tool_output: str = "",
        had_error: bool = False,
        guard_aborted: bool = False,
        remaining_budget_s: float | None = None,
    ) -> BrainRouteDecision:
        if remaining_budget_s is not None and remaining_budget_s < self.min_remaining_budget_s:
            return self._record(BrainRouteDecision("off", "low_wall_budget_fast", turn))

        is_failure = bool(had_error or guard_aborted or _RECOVERY_ERROR_RE.search(last_tool_output or ""))
        if is_failure:
            self._consecutive_failures += 1
            self.escalations += 1
            if self._consecutive_failures >= 2 or guard_aborted:
                return self._record(
                    BrainRouteDecision(
                        self.deep_recovery_mode,
                        f"deep_recovery:streak={self._consecutive_failures},guard={guard_aborted}",
                        turn,
                    )
                )
            return self._record(BrainRouteDecision(self.recovery_mode, "single_failure_recovery", turn))

        # Clean turn resets failure streak immediately so routine turns return to fast `off`
        self._consecutive_failures = 0
        if turn == 0 and self.turn0_mode != self.base_mode:
            return self._record(BrainRouteDecision(self.turn0_mode, "turn0_initial_plan", turn))
        return self._record(BrainRouteDecision(self.base_mode, "routine_fast", turn))

    def _record(self, dec: BrainRouteDecision) -> BrainRouteDecision:
        self.route_counts[dec.thinking_mode] = self.route_counts.get(dec.thinking_mode, 0) + 1
        return dec

    def stats_dict(self) -> dict[str, Any]:
        return {
            "route_counts": dict(self.route_counts),
            "escalations": self.escalations,
            "consecutive_failures": self._consecutive_failures,
        }
