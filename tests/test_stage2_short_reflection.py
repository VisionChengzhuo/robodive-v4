"""Unit tests for Stage-2 motion-level short-reflection builder & <reflect> DSL stripping."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from flashcua_rua.action_dsl import compile_ril_or_python, extract_flashcua_blocks
from scripts.build_stage2_short_reflection_data import (
    MAX_REFLECT_CHARS,
    classify_failure_cause,
    inject_short_reflection_into_record,
    synthesize_motion_short_reflection,
)


def test_reflect_tag_stripped_cleanly_by_compiler() -> None:
    src = (
        "<state>t=18; phase=recover; hold=0,0; ok=0; budget=deep</state>\n"
        "<reflect>prior target unreachable/collided; adjust waypoint (dz=+6mm) to clear obstacle/align</reflect>\n"
        "«goto!right,0.244,-0.228,0.780,pitch=90,yaw=0 > grip!right,0»"
    )
    blks = extract_flashcua_blocks(src)
    assert len(blks) == 1
    compiled = compile_ril_or_python(src, dual_arm=True)
    ast.parse(compiled)
    assert "robot.goto('right', (0.244, -0.228, 0.780)" in compiled


def test_inject_short_reflection_only_on_causal_error_turn() -> None:
    rec = {
        "id": "rd/recover_case",
        "images": [],
        "tools": [],
        "meta": {"benchmark": "robodojo", "dual_arm": True},
        "messages": [
            {"role": "system", "content": "Role: Real-time Robot-Use Agent."},
            {"role": "user", "content": "Stack the blocks."},
            {
                "role": "assistant",
                "content": "<state>t=0; phase=move; hold=0,0; ok=1; budget=fast</state>\n«goto!right,0.244,-0.228,0.774,pitch=90,yaw=0»",
            },
            {
                "role": "user",
                "content": "Traceback (cell lines): ValueError: unreachable target / collision at z=0.774",
            },
            {
                "role": "assistant",
                "content": "<state>t=1; phase=recover; hold=0,0; ok=0; budget=deep</state>\n«goto!right,0.244,-0.228,0.782,pitch=90,yaw=0 > grip!right,0»",
            },
        ],
    }
    out, reason = inject_short_reflection_into_record(rec, only_if_recovery_on_final_turn=True)
    assert out is not None and reason == "ok"
    assert "<reflect>" not in out["messages"][2]["content"]  # clean turn untouched!
    final_asst = out["messages"][4]["content"]
    assert "<reflect>" in final_asst and "</reflect>" in final_asst
    assert "dz=+8mm" in final_asst
    refl_inner = final_asst.split("<reflect>", 1)[1].split("</reflect>", 1)[0]
    assert len(refl_inner) <= MAX_REFLECT_CHARS
    ast.parse(compile_ril_or_python(final_asst, dual_arm=True))


def test_classify_guard_abort_and_perception_miss() -> None:
    assert classify_failure_cause("CodeAsGuard L1a_slip triggered: gripper opened") == "gripper_slip"
    assert classify_failure_cause("Nothing found for 'coin'") == "perception_miss"
    assert classify_failure_cause("Move right: at (0.3, -0.1, 0.9) ok") is None
    r = synthesize_motion_short_reflection(
        cause="gripper_slip",
        prev_action="«goto!left,-0.2,0.1,0.78 > grip!left,0»",
        recovery_action="«goto!left,-0.2,0.1,0.772 > grip!left,0»",
        dual_arm=True,
    )
    assert r.startswith("<reflect>grasp slipped;") and "dz=-8mm" in r


def test_failed_prefix_loss_mask_and_tier2_dagger_slicer(tmp_path: Path) -> None:
    import json
    from scripts.build_stage2_short_reflection_data import mine_rollout_dagger_reflections

    ep_dir = tmp_path / "ep_recover_01"
    ep_dir.mkdir()
    (ep_dir / "result.json").write_text(json.dumps({"success": True}), encoding="utf-8")
    (ep_dir / "flashcua_telemetry.json").write_text(
        json.dumps({"guard": {"guard_aborts_total": 1}}), encoding="utf-8"
    )
    transcript = {
        "messages": [
            {"role": "system", "content": "Role: Real-time Robot-Use Agent."},
            {"role": "user", "content": "Pick up the red cup."},
            {
                "role": "assistant",
                "content": "<state>t=0; phase=grasp; hold=0,0; ok=1; budget=fast</state>\n«goto!right,0.20,-0.20,0.78 > grip!right,0»",
            },
            {
                "role": "user",
                "content": "CodeAsGuard L1a_slip triggered: gripper slipped out",
            },
            {
                "role": "assistant",
                "content": "<state>t=1; phase=recover; hold=0,0; ok=0; budget=deep</state>\n«goto!right,0.20,-0.20,0.772 > grip!right,0»",
            },
        ]
    }
    (ep_dir / "transcript.json").write_text(json.dumps(transcript), encoding="utf-8")

    dst = tmp_path / "stage2_dagger.jsonl"
    summary = mine_rollout_dagger_reflections([tmp_path], dst, dual_arm=True)
    assert summary["dagger_recovery_records"] == 1
    rec = json.loads(dst.read_text(encoding="utf-8").strip())
    assert rec["meta"]["mask_failed_prefix_value"] == -100
    assert rec["meta"]["failed_turn_indices"] == [2]
    assert rec["meta"]["supervised_turn_indices"] == [4]
    assert rec["messages"][2]["loss_mask"] == 0
    assert rec["messages"][4]["loss_mask"] == 1
    assert "<reflect>grasp slipped;" in rec["messages"][4]["content"]


def test_unified_stage2_cli_combines_tier1_tier2_vqa_and_blocks_eval_leak(tmp_path: Path) -> None:
    import json
    from scripts.build_stage2_short_reflection_data import build_unified_stage2_dataset

    # Tier-1 JSONL: 1 recovery, 1 held-out _l0 leak (must be dropped), 3 clean replay records
    src_jsonl = tmp_path / "tier1.jsonl"
    rec_ok = {
        "id": "rd/task_a_l3_s1",
        "images": [],
        "tools": [],
        "meta": {"benchmark": "robodojo", "dual_arm": True, "layout": 3, "seed": 1},
        "messages": [
            {"role": "system", "content": "Role: Real-time Robot-Use Agent."},
            {"role": "user", "content": "Move cube."},
            {"role": "assistant", "content": "<state>t=0; phase=move; hold=0,0; ok=1; budget=fast</state>\n«goto!right,0.2,0.1,0.78»"},
            {"role": "user", "content": "ValueError: collision at z=0.78"},
            {"role": "assistant", "content": "<state>t=1; phase=recover; hold=0,0; ok=0; budget=deep</state>\n«goto!right,0.2,0.1,0.79»"},
        ],
    }
    rec_leak = dict(rec_ok, id="rd/task_a_l0_s0", meta={"benchmark": "robodojo", "dual_arm": True, "layout": 0, "seed": 0})
    clean_rec = {
        "id": "rd/clean_l2_s2",
        "images": [],
        "tools": [],
        "meta": {"benchmark": "robodojo", "dual_arm": True, "layout": 2, "seed": 2},
        "messages": [
            {"role": "system", "content": "Role: Real-time Robot-Use Agent."},
            {"role": "user", "content": "Clean task."},
            {"role": "assistant", "content": "<state>t=0; phase=move; hold=0,0; ok=1; budget=fast</state>\n«goto!right,0.2,0.1,0.80»"},
        ],
    }
    with src_jsonl.open("w", encoding="utf-8") as f:
        for r in (rec_ok, rec_leak, clean_rec, dict(clean_rec, id="rd/clean2"), dict(clean_rec, id="rd/clean3")):
            f.write(json.dumps(r) + "\n")

    # Tier-2 DAgger rollout dir (with a teacher hint that must be stripped)
    rollout_root = tmp_path / "rollouts"
    ep_dir = rollout_root / "ep_l4_s5"
    ep_dir.mkdir(parents=True)
    (ep_dir / "result.json").write_text(json.dumps({"success": True}), encoding="utf-8")
    (ep_dir / "transcript.json").write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "system", "content": "Role: Real-time Robot-Use Agent."},
                    {"role": "user", "content": "Pick cup."},
                    {"role": "assistant", "content": "<state>t=0; phase=grasp; hold=0,0; ok=1; budget=fast</state>\n«goto!left,-0.2,0.1,0.78 > grip!left,0»"},
                    {"role": "user", "content": "CodeAsGuard L1a_slip triggered\n[GUIDED_DAGGER_HINT]\nLower z by 8mm\n[/GUIDED_DAGGER_HINT]"},
                    {"role": "assistant", "content": "<state>t=1; phase=recover; hold=0,0; ok=0; budget=deep</state>\n«goto!left,-0.2,0.1,0.772 > grip!left,0»"},
                ]
            }
        ),
        encoding="utf-8",
    )

    vqa_jsonl = tmp_path / "vqa.jsonl"
    vqa_jsonl.write_text(json.dumps({"id": "vqa/1", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}) + "\n", encoding="utf-8")

    dst = tmp_path / "unified_stage2.jsonl"
    summary = build_unified_stage2_dataset(
        dst,
        src_jsonl=src_jsonl,
        rollout_dirs=[rollout_root],
        vqa_jsonl=vqa_jsonl,
        clean_replay_min_frac=0.40,
        vqa_frac=0.10,
    )
    assert summary["tier1_recovery_records"] == 1
    assert summary["tier2_recovery_records"] == 1
    assert summary["skipped_eval_leak"] == 1
    assert summary["clean_replay_frac"] >= 0.40
    assert summary["mask_failed_prefix_value"] == -100
    raw_out = dst.read_text(encoding="utf-8")
    assert "[GUIDED_DAGGER_HINT]" not in raw_out
    assert "task_a_l0_s0" not in raw_out


def test_controlled_perturbation_and_guided_dagger_controller() -> None:
    import pytest
    from flashcua_rua.stage2_perturbation import (
        ControlledPerturbationController,
        GuidedDaggerHintController,
        PerturbationConfig,
        assert_training_only_episode,
    )

    # 1. Hard isolation guard blocks eval_mode, layout=0, _l0, seed=0
    for kw in (
        {"eval_mode": True, "layout": 2, "seed": 5},
        {"eval_mode": False, "layout": 0, "seed": 5},
        {"eval_mode": False, "layout": "task_l0", "seed": 5},
        {"eval_mode": False, "layout": 2, "seed": 0},
    ):
        with pytest.raises(RuntimeError):
            assert_training_only_episode(**kw)

    # 2. Mock RoboDojo EvalEnv verifying object_shift (5-10cm), rollback on instability, gripper_slip, subtask_rollback
    class _MockLayoutMgr:
        def __init__(self, stable: bool = True) -> None:
            self.stable = stable
            self.saved: dict[int, dict] = {}
        def set_saved_layout(self, idx: int, info: dict) -> None:
            self.saved[idx] = info
        def check_layout_stability(self, env: object) -> bool:
            return self.stable

    class _MockSceneMgr:
        def __init__(self, stable: bool = True) -> None:
            self.layout_manager = _MockLayoutMgr(stable=stable)
            self.applied: list[list[int]] = []
        def apply_saved_poses(self, env_idx_list: list[int]) -> None:
            self.applied.append(list(env_idx_list))

    class _MockRewardMgr:
        def __init__(self, scores: list[float]) -> None:
            self._scores = list(scores)
        def step(self, env_idx_list: list[int]) -> list[float]:
            return [self._scores.pop(0)]

    class _MockEnv:
        def __init__(self, stable: bool = True, scores: list[float] | None = None) -> None:
            self.scene_manager = _MockSceneMgr(stable=stable)
            self.reward_manager = _MockRewardMgr(scores or [0.0, 1.0])
            self.steps = 0
        def sim_step(self) -> None:
            self.steps += 1

    # Object shift 5-10 cm (stable)
    env = _MockEnv(stable=True)
    ctrl = ControlledPerturbationController(
        PerturbationConfig(enabled=True, max_perturbations_per_episode=3),
        eval_mode=False,
        layout=3,
        seed=7,
    )
    scene = {"objects": {"red_cup": {"pose": [0.20, -0.10, 0.78, 0, 0, 0, 1]}}}
    ev_shift = ctrl.inject_object_shift(env, env_idx=0, scene_info=scene, target_object="red_cup")
    assert ev_shift.applied is True
    assert 0.05 <= ev_shift.details["dist_m"] <= 0.10

    # Gripper slip
    opened: list[tuple[int, str]] = []
    ev_slip = ctrl.inject_gripper_slip(
        env, env_idx=0, arm="right", open_command_fn=lambda e, i, a: opened.append((i, a))
    )
    assert ev_slip.applied is True and len(opened) == 3

    # Subtask rollback triggered on score jump 0.0 -> 1.0
    ctrl.record_snapshot(scene)
    ev_rb0 = ctrl.maybe_inject_subtask_rollback(env, env_idx=0, current_scene=scene)
    assert ev_rb0.applied is False and ev_rb0.reason == "no_subtask_progress"
    ev_rb1 = ctrl.maybe_inject_subtask_rollback(env, env_idx=0, current_scene=scene)
    assert ev_rb1.applied is True

    # Unstable shift rolls back automatically
    env_bad = _MockEnv(stable=False)
    ctrl_bad = ControlledPerturbationController(
        PerturbationConfig(enabled=True), eval_mode=False, layout=4, seed=9
    )
    ev_bad = ctrl_bad.inject_object_shift(env_bad, env_idx=0, scene_info=scene, target_object="red_cup")
    assert ev_bad.applied is False and ev_bad.reason == "unstable_rolled_back"
    assert env_bad.scene_manager.layout_manager.saved[0]["objects"]["red_cup"]["pose"][0] == 0.20

    # 3. Guided DAgger hint inject & strip round-trip
    msgs = [{"role": "user", "content": "Obs frame"}]
    injected = GuidedDaggerHintController.inject_teacher_hint(msgs, "Re-grasp 6mm lower")
    assert GuidedDaggerHintController.has_teacher_hint(injected) is True
    stripped = GuidedDaggerHintController.strip_teacher_hints(injected)
    assert GuidedDaggerHintController.has_teacher_hint(stripped) is False
    assert stripped[0]["content"] == "Obs frame"
