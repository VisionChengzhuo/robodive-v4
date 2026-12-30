#!/usr/bin/env python3
"""Stage-2 Motion-Level Short-Reflection Flywheel Dataset Builder (Phoenix + AHA + RELAY).

Constructs concise, causal short-reflection recovery trajectories for Stage-2 SFT once
Stage-1 (`v4-hybrid`) passes the RoboDojo >=30% SR gate:

- Clean turns (`ok=1`, no Guard abort): ZERO reflection overhead — keeps fast `<state> + «...»`
  throughput (`~70-80 tok/turn`) intact.
- Anomaly / recovery turns (`ok=0`, tool error, `Nothing found`, IK/collision error, or
  `CodeAsGuard` L1 slip / L1 stall / L2 scene diff / L3 target drift): injects ONE ultra-short
  motion-level reflection line (`<= 180 chars`, ~20-30 tokens) between `<state>` and the verified
  corrective `«...»` / `«py!...»` action:

      <state>t=18; phase=recover; hold=0,0; ok=0; budget=deep</state>
      <reflect>collision/IK error on prior goto; raise z +6mm and re-approach with open grip</reflect>
      «goto!right,0.244,-0.228,0.780,pitch=90,yaw=0,grip=1 > grip!right,0»

Supports two complementary sources:
  1. Tier-1 Expert Self-Recovery Mining: extracts verified error -> recovery transitions from
     existing lossless `v4-hybrid` SFT datasets.
  2. Tier-2 On-Policy Flywheel Rollouts: slices Stage-1 Student rollout directories
     (`transcript.json` + `result.json` + `flashcua_telemetry.json`) at exact failure/guard-abort
     turns and pairs them with verified recovery continuations.

Strictly causal (zero future-frame leakage); zero `/dev/shm` writes.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from flashcua_rua.action_dsl import compile_ril_or_python, extract_flashcua_blocks
from flashcua_rua.config import is_tool_error_output
from flashcua_rua.config import is_heldout_eval_episode

_HINT_BLOCK_RE = re.compile(r"\n?\[GUIDED_DAGGER_HINT\].*?\[/GUIDED_DAGGER_HINT\]", re.DOTALL)


def _strip_dagger_hints(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        m2 = dict(m)
        c = m2.get("content")
        if isinstance(c, str):
            m2["content"] = _HINT_BLOCK_RE.sub("", c).strip()
        elif isinstance(c, list):
            parts = []
            for p_item in c:
                if isinstance(p_item, Mapping) and p_item.get("type") == "text":
                    cleaned = _HINT_BLOCK_RE.sub("", str(p_item.get("text") or "")).strip()
                    if cleaned:
                        parts.append({**p_item, "text": cleaned})
                else:
                    parts.append(p_item)
            m2["content"] = parts
        out.append(m2)
    return out

MAX_REFLECT_CHARS = 180

_GOTO_XYZ_RE = re.compile(
    r"goto!(?:(?:left|right|'left'|'right'|\"left\"|\"right\")\s*,\s*)?"
    r"([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)"
)
_PY_GOTO_XYZ_RE = re.compile(
    r"robot\.goto\(\s*(?:['\"](?:left|right)['\"]\s*,\s*)?\(\s*"
    r"([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)"
)


def _extract_first_xyz(action_text: str) -> tuple[float, float, float] | None:
    m = _GOTO_XYZ_RE.search(action_text) or _PY_GOTO_XYZ_RE.search(action_text)
    if not m:
        return None
    try:
        return (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    except ValueError:
        return None


def classify_failure_cause(prev_obs: str) -> str | None:
    """Causally classify a failure / anomaly strictly from prior observation / guard feedback."""
    if not prev_obs:
        return None
    low = prev_obs.lower()
    if "guard_abort" in low or "l1a_slip" in low or "slipped" in low or "dropped" in low:
        return "gripper_slip"
    if "l1b_stall" in low or "wedged" in low or "stalled" in low:
        return "motion_stall"
    if "l2_scene_diff" in low or "knocked" in low:
        return "scene_disturbance"
    if "l3_target_drift" in low:
        return "target_drift"
    if "nothing found" in low or "no mask" in low or "0 masks" in low:
        return "perception_miss"
    if "unreachable" in low or "ik" in low or "joint limit" in low or "collision" in low:
        return "ik_or_collision"
    if "syntaxerror" in low or "typeerror" in low or "valueerror" in low or "nameerror" in low or "traceback" in low:
        return "tool_exception"
    if is_tool_error_output(prev_obs):
        return "execution_error"
    return None


def synthesize_motion_short_reflection(
    *,
    cause: str,
    prev_action: str,
    recovery_action: str,
    dual_arm: bool,
) -> str:
    """Build a compact (<=180 char) Phoenix-style motion-level reflection linking cause -> delta."""
    p_xyz = _extract_first_xyz(prev_action)
    r_xyz = _extract_first_xyz(recovery_action)
    delta_hint = ""
    if p_xyz and r_xyz:
        dx = round((r_xyz[0] - p_xyz[0]) * 1000.0)
        dy = round((r_xyz[1] - p_xyz[1]) * 1000.0)
        dz = round((r_xyz[2] - p_xyz[2]) * 1000.0)
        parts = []
        if abs(dx) >= 3:
            parts.append(f"dx={dx:+d}mm")
        if abs(dy) >= 3:
            parts.append(f"dy={dy:+d}mm")
        if abs(dz) >= 3:
            parts.append(f"dz={dz:+d}mm")
        if parts:
            delta_hint = " (" + ", ".join(parts) + ")"

    uses_py = "«py!" in recovery_action
    uses_look = "look!" in recovery_action or "robot.look(" in recovery_action
    uses_find = "find!" in recovery_action or "measure!" in recovery_action or "robot.find(" in recovery_action or "robot.measure(" in recovery_action
    uses_grip = "grip!" in recovery_action or "robot.gripper(" in recovery_action
    uses_home = "home!" in recovery_action or "robot.home(" in recovery_action

    cause_label = {
        "gripper_slip": "grasp slipped",
        "motion_stall": "arm stalled/wedged",
        "scene_disturbance": "object shifted unexpectedly",
        "target_drift": "target drifted in view",
        "perception_miss": "object query missed",
        "ik_or_collision": "prior target unreachable/collided",
        "tool_exception": "prior command errored",
        "execution_error": "prior step failed",
    }.get(cause, "prior step failed")

    if uses_home:
        fix = "retract to home and reset approach"
    elif uses_find and not delta_hint:
        fix = "re-ground target with refined query/view before moving"
    elif uses_look and not delta_hint and not uses_grip:
        fix = "inspect workspace/wrist view to verify alignment"
    elif delta_hint and uses_grip:
        fix = f"adjust pose{delta_hint} and re-execute grasp/release"
    elif delta_hint:
        fix = f"adjust waypoint{delta_hint} to clear obstacle/align"
    elif uses_py:
        fix = "compute exact offset/branching recovery in compact py block"
    elif uses_grip:
        fix = "reset gripper state and re-attempt contact"
    else:
        fix = "re-plan clean recovery primitive"

    arm_tag = "dual-arm " if dual_arm and ("left" in recovery_action and "right" in recovery_action) else ""
    text = f"{cause_label}; {arm_tag}{fix}"
    if len(text) > MAX_REFLECT_CHARS:
        text = text[: MAX_REFLECT_CHARS - 3].rstrip() + "..."
    return f"<reflect>{text}</reflect>"


def inject_short_reflection_into_record(
    record: Mapping[str, Any],
    *,
    only_if_recovery_on_final_turn: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    """Inject `<reflect>...</reflect>` ONLY on causal recovery turns of a verified v4-hybrid record."""
    msgs = list(record.get("messages") or [])
    if len(msgs) < 4 or msgs[-1].get("role") != "assistant":
        return None, "too_short"

    meta = dict(record.get("meta") or {})
    bench = str(meta.get("benchmark") or "unknown").lower()
    dual_arm = bool(meta.get("dual_arm", bench in ("robodojo", "robotwin", "unknown")))

    new_msgs: list[dict[str, Any]] = []
    last_asst_text = ""
    last_asst_idx: int | None = None
    last_obs_text = ""
    injected_indices: list[int] = []
    failed_turn_indices: list[int] = []
    supervised_turn_indices: list[int] = []

    for idx, m in enumerate(msgs):
        role = str(m.get("role") or "")
        if role == "user":
            c = m.get("content")
            if isinstance(c, list):
                last_obs_text = "\n".join(
                    str(p.get("text") or "") for p in c if isinstance(p, Mapping) and p.get("type") == "text"
                )
            else:
                last_obs_text = str(c or "")
            new_msgs.append(dict(m))
        elif role == "assistant":
            content = str(m.get("content") or "")
            cause = classify_failure_cause(last_obs_text) if last_asst_text else None
            if cause is not None and "<reflect>" not in content and extract_flashcua_blocks(content):
                # Mark preceding failed assistant turn for -100 loss masking so SFT never imitates failures
                if last_asst_idx is not None:
                    new_msgs[last_asst_idx]["loss_mask"] = 0
                    if last_asst_idx not in failed_turn_indices:
                        failed_turn_indices.append(last_asst_idx)
                    if last_asst_idx in supervised_turn_indices:
                        supervised_turn_indices.remove(last_asst_idx)
                refl = synthesize_motion_short_reflection(
                    cause=cause,
                    prev_action=last_asst_text,
                    recovery_action=content,
                    dual_arm=dual_arm,
                )
                # Place <reflect> right after <state>...</state> if present, else at top
                if content.startswith("<state>") and "</state>" in content:
                    st_end = content.index("</state>") + len("</state>")
                    rest = content[st_end:].lstrip("\n")
                    new_content = f"{content[:st_end]}\n{refl}\n{rest}"
                else:
                    new_content = f"{refl}\n{content}"
                # Verify compile + AST round-trip still passes cleanly with <reflect> present!
                try:
                    compiled = compile_ril_or_python(new_content, dual_arm=dual_arm)
                    ast.parse(compiled)
                except Exception as exc:
                    return None, f"compile_fail:{exc}"
                m2 = dict(m)
                m2["content"] = new_content
                m2["loss_mask"] = 1
                new_msgs.append(m2)
                injected_indices.append(idx)
                supervised_turn_indices.append(idx)
                last_asst_text = new_content
                last_asst_idx = idx
            else:
                m2 = dict(m)
                m2.setdefault("loss_mask", 0 if only_if_recovery_on_final_turn else 1)
                if m2["loss_mask"] == 1:
                    supervised_turn_indices.append(idx)
                new_msgs.append(m2)
                last_asst_text = content
                last_asst_idx = idx
        else:
            new_msgs.append(dict(m))

    final_idx = len(msgs) - 1
    if only_if_recovery_on_final_turn and final_idx not in injected_indices:
        return None, "no_final_turn_recovery"
    if not injected_indices:
        return None, "no_recovery_turn"

    out = dict(record)
    out["messages"] = new_msgs
    out["meta"] = {
        **meta,
        "stage2_short_reflection": True,
        "reflection_turn_indices": injected_indices,
        "failed_turn_indices": failed_turn_indices,
        "supervised_turn_indices": supervised_turn_indices,
        "mask_failed_prefix_value": -100,
    }
    return out, "ok"


def mine_stage2_short_reflections(
    src_jsonl: Path,
    dst_jsonl: Path,
    *,
    clean_replay_ratio: float = 1.0,
    max_recovery: int = 0,
) -> dict[str, Any]:
    """Mine verified recovery turns with short reflections + balanced clean replay turns."""
    stats = Counter()
    recovery_recs: list[dict[str, Any]] = []
    clean_recs: list[dict[str, Any]] = []

    with src_jsonl.open("r", encoding="utf-8") as fin:
        for ln in fin:
            ln = ln.strip()
            if not ln:
                continue
            rec = json.loads(ln)
            stats["scanned"] += 1
            out, reason = inject_short_reflection_into_record(rec, only_if_recovery_on_final_turn=True)
            if out is not None:
                recovery_recs.append(out)
                stats["recovery_mined"] += 1
                if max_recovery > 0 and len(recovery_recs) >= max_recovery:
                    break
            else:
                stats[f"skip:{reason.split(':')[0]}"] += 1
                if len(clean_recs) < max(5000, int(len(recovery_recs) * clean_replay_ratio) + 500):
                    clean_recs.append(rec)

    n_replay = min(len(clean_recs), int(round(len(recovery_recs) * clean_replay_ratio)))
    combined = recovery_recs + clean_recs[:n_replay]
    dst_jsonl.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with dst_jsonl.open("w", encoding="utf-8") as fout:
        for r in combined:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            fout.write(line)
            h.update(line.encode("utf-8"))

    return {
        "src": str(src_jsonl),
        "dst": str(dst_jsonl),
        "recovery_records": len(recovery_recs),
        "clean_replay_records": n_replay,
        "total_records": len(combined),
        "sha256": h.hexdigest(),
        "stats": dict(stats),
    }


def mine_rollout_dagger_reflections(
    rollout_dirs: Sequence[Path],
    dst_jsonl: Path,
    *,
    dual_arm: bool = True,
    benchmark: str = "robodojo",
    require_success: bool = True,
) -> dict[str, Any]:
    """Tier-2 Guided Student DAgger & Controlled-Perturbation rollout slicer.

    Scans episode directories containing ``result.json`` + ``transcript.json`` (and optional
    ``flashcua_telemetry.json``), keeps only verified recoveries (``success=True`` when
    ``require_success=True``), slices prefixes up to each causal recovery turn, tags failed
    student prefix turns with ``loss_mask=0`` (trainer masks to ``-100``), injects one
    ``<reflect>...</reflect>`` line, and validates ``compile_ril_or_python`` + ``ast.parse``.
    """
    stats = Counter()
    mined: list[dict[str, Any]] = []

    for root in rollout_dirs:
        root_p = Path(root)
        if not root_p.exists():
            stats["missing_root"] += 1
            continue
        candidates = [root_p] if (root_p / "transcript.json").is_file() else sorted(
            p.parent for p in root_p.rglob("transcript.json")
        )
        for ep_dir in candidates:
            stats["episodes_scanned"] += 1
            res_p = ep_dir / "result.json"
            if require_success:
                if not res_p.is_file():
                    stats["skip:no_result"] += 1
                    continue
                res = json.loads(res_p.read_text(encoding="utf-8"))
                if not bool(res.get("success", False)):
                    stats["skip:unsuccessful"] += 1
                    continue
            raw_t = json.loads((ep_dir / "transcript.json").read_text(encoding="utf-8"))
            msgs = raw_t.get("messages") if isinstance(raw_t, Mapping) else raw_t
            if not isinstance(msgs, list) or len(msgs) < 4:
                stats["skip:short_transcript"] += 1
                continue
            telem_p = ep_dir / "flashcua_telemetry.json"
            guard_aborts = 0
            if telem_p.is_file():
                try:
                    t_obj = json.loads(telem_p.read_text(encoding="utf-8"))
                    guard_aborts = int((t_obj.get("guard") or {}).get("guard_aborts_total", 0))
                except Exception:
                    guard_aborts = 0

            for end_idx in range(3, len(msgs)):
                if str(msgs[end_idx].get("role") or "") != "assistant":
                    continue
                prefix_rec = {
                    "id": f"dagger/{ep_dir.name}/t{end_idx}",
                    "images": [],
                    "tools": [],
                    "meta": {
                        "benchmark": benchmark,
                        "dual_arm": dual_arm,
                        "source": "tier2_guided_student_dagger",
                        "episode_dir": ep_dir.name,
                        "guard_aborts_total": guard_aborts,
                    },
                    "messages": msgs[: end_idx + 1],
                }
                out, reason = inject_short_reflection_into_record(
                    prefix_rec, only_if_recovery_on_final_turn=True
                )
                if out is not None:
                    mined.append(out)
                    stats["dagger_recovery_mined"] += 1
                else:
                    stats[f"slice_skip:{reason.split(':')[0]}"] += 1

    dst_jsonl.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with dst_jsonl.open("w", encoding="utf-8") as fout:
        for r in mined:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            fout.write(line)
            h.update(line.encode("utf-8"))

    return {
        "rollout_dirs": [str(p) for p in rollout_dirs],
        "dst": str(dst_jsonl),
        "dagger_recovery_records": len(mined),
        "sha256": h.hexdigest(),
        "stats": dict(stats),
    }


def _record_is_eval_leak(rec: Mapping[str, Any]) -> bool:
    meta = rec.get("meta") if isinstance(rec.get("meta"), Mapping) else {}
    blocked, _ = is_heldout_eval_episode(
        eval_mode=False,
        layout=meta.get("layout"),
        seed=meta.get("seed"),
        episode_id=str(rec.get("id") or meta.get("episode_dir") or ""),
    )
    return blocked


def build_unified_stage2_dataset(
    dst_jsonl: Path,
    *,
    src_jsonl: Path | None = None,
    rollout_dirs: Sequence[Path] = (),
    vqa_jsonl: Path | None = None,
    clean_replay_min_frac: float = 0.40,
    vqa_frac: float = 0.10,
    max_recovery: int = 0,
    dual_arm: bool = True,
    benchmark: str = "robodojo",
    forbid_eval_leak: bool = True,
) -> dict[str, Any]:
    """Unified Stage-2 builder combining Tier-1 offline recoveries, Tier-2 DAgger rollouts,
    >=40% clean successful replay, and optional VQA co-train with strict -100 prefix masking
    and zero _l0/seed=0 eval leakage.
    """
    stats = Counter()
    recovery_recs: list[dict[str, Any]] = []
    clean_recs: list[dict[str, Any]] = []
    vqa_recs: list[dict[str, Any]] = []

    # 1. Tier-1 offline recovery + clean replay pool
    if src_jsonl is not None and Path(src_jsonl).is_file():
        with Path(src_jsonl).open("r", encoding="utf-8") as fin:
            for ln in fin:
                ln = ln.strip()
                if not ln:
                    continue
                rec = json.loads(ln)
                stats["tier1_scanned"] += 1
                if forbid_eval_leak and _record_is_eval_leak(rec):
                    stats["skipped_eval_leak"] += 1
                    continue
                rec["messages"] = _strip_dagger_hints(rec.get("messages") or [])
                out, reason = inject_short_reflection_into_record(rec, only_if_recovery_on_final_turn=True)
                if out is not None:
                    if max_recovery <= 0 or len(recovery_recs) < max_recovery:
                        recovery_recs.append(out)
                        stats["tier1_recovery_mined"] += 1
                else:
                    stats[f"tier1_clean_or_skip:{reason.split(':')[0]}"] += 1
                    clean_recs.append(rec)

    # 2. Tier-2 online Guided Student DAgger & controlled-perturbation rollouts
    if rollout_dirs:
        tmp_dagger = dst_jsonl.parent / f".{dst_jsonl.name}.tmp_dagger"
        d_sum = mine_rollout_dagger_reflections(
            rollout_dirs,
            tmp_dagger,
            dual_arm=dual_arm,
            benchmark=benchmark,
            require_success=True,
        )
        stats["tier2_episodes_scanned"] += int(d_sum.get("stats", {}).get("episodes_scanned", 0))
        if tmp_dagger.is_file():
            with tmp_dagger.open("r", encoding="utf-8") as fin:
                for ln in fin:
                    ln = ln.strip()
                    if not ln:
                        continue
                    rec = json.loads(ln)
                    if forbid_eval_leak and _record_is_eval_leak(rec):
                        stats["skipped_eval_leak"] += 1
                        continue
                    rec["messages"] = _strip_dagger_hints(rec.get("messages") or [])
                    if max_recovery <= 0 or len(recovery_recs) < max_recovery:
                        recovery_recs.append(rec)
                        stats["tier2_recovery_mined"] += 1
            tmp_dagger.unlink(missing_ok=True)

    # 3. Optional VQA co-train pool
    if vqa_jsonl is not None and Path(vqa_jsonl).is_file():
        with Path(vqa_jsonl).open("r", encoding="utf-8") as fin:
            for ln in fin:
                ln = ln.strip()
                if not ln:
                    continue
                vqa_recs.append(json.loads(ln))

    # 4. Enforce >= clean_replay_min_frac (default 40%) clean replay + optional VQA fraction
    n_rec = len(recovery_recs)
    eff_vqa_frac = vqa_frac if vqa_recs else 0.0
    non_rec_frac = min(0.85, max(0.0, clean_replay_min_frac + eff_vqa_frac))
    target_total = int(math.ceil(n_rec / max(1e-6, 1.0 - non_rec_frac))) if n_rec > 0 else len(clean_recs)
    target_clean = int(math.ceil(target_total * clean_replay_min_frac)) if n_rec > 0 else len(clean_recs)
    target_vqa = int(math.floor(target_total * eff_vqa_frac)) if vqa_recs and n_rec > 0 else 0

    sel_clean = clean_recs[: min(len(clean_recs), target_clean)]
    sel_vqa = vqa_recs[: min(len(vqa_recs), target_vqa)]
    combined = recovery_recs + sel_clean + sel_vqa

    dst_jsonl.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with dst_jsonl.open("w", encoding="utf-8") as fout:
        for r in combined:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            fout.write(line)
            h.update(line.encode("utf-8"))

    total = len(combined)
    return {
        "dst": str(dst_jsonl),
        "recovery_records": n_rec,
        "tier1_recovery_records": stats["tier1_recovery_mined"],
        "tier2_recovery_records": stats["tier2_recovery_mined"],
        "clean_replay_records": len(sel_clean),
        "clean_replay_frac": round(len(sel_clean) / total, 4) if total else 0.0,
        "vqa_records": len(sel_vqa),
        "total_records": total,
        "skipped_eval_leak": stats["skipped_eval_leak"],
        "mask_failed_prefix_value": -100,
        "sha256": h.hexdigest(),
        "stats": dict(stats),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Stage-2 Short-Reflection Flywheel SFT dataset")
    ap.add_argument("--src", default="", help="Source Tier-1 v4-hybrid JSONL")
    ap.add_argument(
        "--rollout-dir",
        action="append",
        default=[],
        help="Tier-2 Guided Student DAgger / perturbation rollout directory (repeatable)",
    )
    ap.add_argument("--dst", required=True, help="Output Stage-2 short-reflection JSONL")
    ap.add_argument("--vqa-src", default="", help="Optional VQA co-train JSONL")
    ap.add_argument("--clean-replay-ratio", type=float, default=1.0)
    ap.add_argument("--clean-replay-min-frac", type=float, default=0.40)
    ap.add_argument("--vqa-frac", type=float, default=0.10)
    ap.add_argument("--max-recovery", type=int, default=0)
    ap.add_argument("--single-arm", action="store_true", help="Set dual_arm=False for Tier-2 rollout slicing")
    ap.add_argument("--benchmark", default="robodojo")
    args = ap.parse_args(argv)
    if args.src or args.rollout_dir:
        summary = build_unified_stage2_dataset(
            Path(args.dst),
            src_jsonl=Path(args.src) if args.src else None,
            rollout_dirs=[Path(d) for d in args.rollout_dir],
            vqa_jsonl=Path(args.vqa_src) if args.vqa_src else None,
            clean_replay_min_frac=args.clean_replay_min_frac,
            vqa_frac=args.vqa_frac,
            max_recovery=args.max_recovery,
            dual_arm=not args.single_arm,
            benchmark=args.benchmark,
        )
    else:
        ap.error("Provide --src and/or --rollout-dir")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
