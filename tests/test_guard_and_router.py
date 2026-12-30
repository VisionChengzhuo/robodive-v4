"""Unit tests for ASTLookaheadPolicy, CodeAsGuard (L0-L3), EpochController, and TriSpeedBrainRouter."""

from __future__ import annotations

import numpy as np

from flashcua_rua.config import HarnessConfig
from flashcua_rua.guard_and_router import (
    ASTLookaheadPolicy,
    CodeAsGuard,
    EpochController,
    TriSpeedBrainRouter,
)


def test_ast_lookahead_allows_safe_transit_blocks_contact_and_perception() -> None:
    pol = ASTLookaheadPolicy(dual_arm=False)
    assert pol.evaluate_dispatch("home").allowed is True
    assert pol.evaluate_dispatch("goto", ((0.45, 0.0, 0.22),), {"grip": 1}).allowed is True
    # Forbidden ops
    assert pol.evaluate_dispatch("gripper", (0,)).allowed is False
    assert pol.evaluate_dispatch("find", ("agentview", "bowl")).allowed is False
    assert pol.evaluate_dispatch("measure", ("bowl",)).allowed is False
    # Contact-close kwarg & low-z descent blocked
    assert pol.evaluate_dispatch("goto", ((0.45, 0.0, 0.20),), {"grip": 0}).allowed is False
    assert pol.evaluate_dispatch("goto", ((0.45, 0.0, 0.015),), {}).allowed is False
    # Cooldown forces serial
    assert pol.evaluate_dispatch("home", cooldown_active=True).allowed is False
    stats = pol.stats.to_dict()
    assert stats["lookahead_allowed"] == 2
    assert stats["lookahead_blocked"] == 6


def test_ast_lookahead_dual_arm_robodojo_z_threshold() -> None:
    pol = ASTLookaheadPolicy(dual_arm=True)
    assert pol.evaluate_dispatch("goto", ("left", (-0.25, -0.10, 0.92)), {}).allowed is True
    assert pol.evaluate_dispatch("goto", ("left", (-0.25, -0.10, 0.775)), {}).allowed is False
    assert pol.evaluate_dispatch("both", (), {"left": (-0.25, 0.0, 0.90), "right": (0.25, 0.0, 0.90)}).allowed is True


def test_code_as_guard_l0_l1_l2_and_epoch_preempt_under_4ms() -> None:
    epoch = EpochController(rollback_cooldown_threshold=2, cooldown_turns=1)
    aborted: list[tuple[int, str]] = []
    epoch.register_abort_callback(lambda ep, reason: aborted.append((ep, reason)))
    guard = CodeAsGuard(epoch_ctrl=epoch)

    # L1a: 2-tick unexpected slip triggers abort
    assert guard.check_step(holding_by_arm={"left": True}).triggered is False
    assert guard.check_step(holding_by_arm={"left": False}).triggered is False  # tick 1
    v_slip = guard.check_step(holding_by_arm={"left": False})  # tick 2 -> abort
    assert v_slip.triggered is True
    assert v_slip.level == "L1_slip"
    assert v_slip.cpu_ms < 4.0
    assert epoch.epoch == 2
    assert len(aborted) == 1

    # L1b: stall guard triggers abort + enters cooldown (2 consecutive rollbacks)
    v_stall = guard.check_step(cmd_dist_mm=80.0, actual_dist_mm=1.2)
    assert v_stall.triggered is True
    assert v_stall.level == "L1_stall"
    assert epoch.in_cooldown is True
    epoch.on_clean_turn()
    assert epoch.in_cooldown is False

    # L0 auto-muter suppresses L2 visual diff during push/sweep
    rng = np.random.default_rng(7)
    f0 = rng.integers(40, 80, size=(240, 320, 3), dtype=np.uint8)
    f1 = f0.copy()
    f1[120:230, 10:150] = 240  # large scene change outside arm mask
    assert guard.check_step(frame_rgb=f0, stage_hint="move").triggered is False
    assert guard.check_step(frame_rgb=f1, stage_hint="push_T sweeping block").triggered is False  # muted by L0!
    v_diff = guard.check_step(frame_rgb=f1, stage_hint="transit carry")
    assert v_diff.triggered is True
    assert v_diff.level == "L2_scene_diff"
    assert v_diff.cpu_ms < 25.0  # fast CPU path (typically <2 ms)


def test_tri_speed_brain_router_shared_prefix_escalation_and_recovery() -> None:
    router = TriSpeedBrainRouter(base_mode="off", turn0_mode="off", recovery_mode="low", deep_recovery_mode="medium")
    assert router.route(turn=0).thinking_mode == "off"
    assert router.route(turn=1, last_tool_output="Move: ok").thinking_mode == "off"
    # Single failure -> low
    assert router.route(turn=2, last_tool_output="NotExecuted: out of reach").thinking_mode == "low"
    # Consecutive failure -> medium
    assert router.route(turn=3, last_tool_output="BLOCKED by table").thinking_mode == "medium"
    # Clean recovery -> immediately drops back to fast off
    assert router.route(turn=4, last_tool_output="Move: ok").thinking_mode == "off"
    # Guard abort -> immediate medium
    assert router.route(turn=5, guard_aborted=True).thinking_mode == "medium"
    # Low wall budget overrides to off
    assert router.route(turn=6, had_error=True, remaining_budget_s=20.0).thinking_mode == "off"


def test_config_flags_validate() -> None:
    cfg = HarnessConfig.from_ablation_id(
        "A5",
        bench="robodojo",
        duplex_tail_prefill=True,
        ast_lookahead=True,
        code_as_guard=True,
        tri_speed_router=True,
    )
    assert cfg.ast_lookahead is True
    assert cfg.code_as_guard is True
    assert cfg.tri_speed_router is True


def test_code_as_guard_dual_arm_hold_isolation_and_blocked_streak() -> None:
    guard = CodeAsGuard(blocked_streak_threshold=2)
    # Left arm holds object; right arm closes empty -> separate arms must NOT trigger L1_slip!
    v1 = guard.check_step(holding_by_arm={"left": True})
    assert not v1.triggered
    v2 = guard.check_step(holding_by_arm={"right": False})
    assert not v2.triggered
    v3 = guard.check_step(holding_by_arm={"right": False})
    assert not v3.triggered
    # Single transient BLOCKED on dual-arm does NOT trigger L1_stall, 2 consecutive BLOCKEDs DO trigger
    vb1 = guard.check_step(blocked=True)
    assert not vb1.triggered
    vb2 = guard.check_step(blocked=True)
    assert vb2.triggered and vb2.level == "L1_stall"
