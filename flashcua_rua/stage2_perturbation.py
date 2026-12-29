"""Controlled Physical Perturbation & Guided Student DAgger Controller for Stage-2 Reflection.

Aligns directly with RoboDojo ``EvalEnv`` hooks:
  - ``env.scene_manager.apply_saved_poses(env_idx_list=...)``
  - ``env.scene_manager.layout_manager.set_saved_layout(idx, scene_info)``
  - ``env.scene_manager.layout_manager.check_layout_stability(env)``
  - ``env.sim_step()``
  - ``env.reward_manager.step(env_idx_list=...)``

Supports three toggleable perturbations (disabled by default):
  1. ``object_shift``: 5-10 cm planar target displacement with PhysX stability rollback.
  2. ``gripper_slip``: brief k-step gripper release after grasp closure.
  3. ``subtask_rollback``: restores an earlier scene snapshot upon subtask completion.

Hard safety invariants:
  - Strictly forbidden in evaluation mode (``eval_mode=True``) or on held-out eval layouts/seeds
    (``layout == 0``, ``_l0``/``l0``, or ``seed == 0``).
  - Guided Student DAgger hints are injected with explicit delimiters during rollout and
    deterministically stripped before Stage-2 SFT export (with failed prefix marked ``loss_mask=0``
    for ``-100`` loss masking).
  - Zero ``/dev/shm`` writes; pure in-memory Python/NumPy.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
import random
import re
from typing import Any, Literal, Mapping, Sequence

PerturbationKind = Literal["object_shift", "gripper_slip", "subtask_rollback"]
VALID_PERTURBATION_KINDS: tuple[PerturbationKind, ...] = (
    "object_shift",
    "gripper_slip",
    "subtask_rollback",
)

_HINT_OPEN = "[GUIDED_DAGGER_HINT]"
_HINT_CLOSE = "[/GUIDED_DAGGER_HINT]"
_HINT_BLOCK_RE = re.compile(
    r"\n?\[GUIDED_DAGGER_HINT\].*?\[/GUIDED_DAGGER_HINT\]",
    re.DOTALL,
)
_EVAL_LAYOUT_L0_RE = re.compile(r"(?:^|[_\-/])l0(?:$|[_\-/])", re.IGNORECASE)


def is_heldout_eval_episode(
    *,
    eval_mode: bool = False,
    layout: int | str | None = None,
    seed: int | None = None,
    episode_id: str = "",
) -> tuple[bool, str]:
    """Return ``(True, reason)`` if an episode belongs to held-out eval (must never be perturbed/trained)."""
    if eval_mode:
        return True, "eval_mode=True"
    if seed is not None and int(seed) == 0:
        return True, "seed=0"
    if layout is not None:
        if isinstance(layout, int) and not isinstance(layout, bool) and layout == 0:
            return True, "layout=0"
        lstr = str(layout).strip()
        if lstr == "0" or _EVAL_LAYOUT_L0_RE.search(lstr):
            return True, f"layout={lstr}"
    if episode_id and _EVAL_LAYOUT_L0_RE.search(str(episode_id)):
        return True, f"episode_id={episode_id}"
    return False, ""


def assert_training_only_episode(
    *,
    eval_mode: bool = False,
    layout: int | str | None = None,
    seed: int | None = None,
    episode_id: str = "",
) -> None:
    """Hard isolation gate: forbid perturbations/DAgger on eval mode, layout=0/_l0, or seed=0."""
    blocked, reason = is_heldout_eval_episode(
        eval_mode=eval_mode, layout=layout, seed=seed, episode_id=episode_id
    )
    if blocked:
        raise RuntimeError(
            f"Controlled perturbation / Guided DAgger forbidden on held-out eval episode ({reason})"
        )


@dataclass
class PerturbationConfig:
    enabled: bool = False
    kinds: tuple[PerturbationKind, ...] = VALID_PERTURBATION_KINDS
    shift_min_m: float = 0.05
    shift_max_m: float = 0.10
    slip_steps: int = 3
    max_perturbations_per_episode: int = 1
    rng_seed: int = 1234

    def __post_init__(self) -> None:
        for k in self.kinds:
            if k not in VALID_PERTURBATION_KINDS:
                raise ValueError(f"Unsupported perturbation kind {k!r}")
        if not (0.0 < self.shift_min_m <= self.shift_max_m <= 0.25):
            raise ValueError(
                f"Require 0 < shift_min_m <= shift_max_m <= 0.25 (got {self.shift_min_m}, {self.shift_max_m})"
            )
        if self.slip_steps < 1:
            raise ValueError(f"slip_steps must be >= 1, got {self.slip_steps}")


@dataclass
class PerturbationEvent:
    kind: PerturbationKind
    applied: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


class ControlledPerturbationController:
    """Lightweight toggleable controller injecting verified PhysX perturbations on training rollouts."""

    def __init__(
        self,
        cfg: PerturbationConfig,
        *,
        eval_mode: bool = False,
        layout: int | str | None = None,
        seed: int | None = None,
        episode_id: str = "",
    ) -> None:
        self.cfg = cfg
        self.eval_mode = bool(eval_mode)
        self.layout = layout
        self.seed = seed
        self.episode_id = str(episode_id or "")
        self._rng = random.Random(int(cfg.rng_seed))
        self.events: list[PerturbationEvent] = []
        self._saved_snapshots: list[dict[str, Any]] = []
        self._last_subtask_score: float = 0.0
        if cfg.enabled:
            assert_training_only_episode(
                eval_mode=self.eval_mode,
                layout=self.layout,
                seed=self.seed,
                episode_id=self.episode_id,
            )

    @property
    def can_inject(self) -> bool:
        return self.cfg.enabled and len(self.events) < self.cfg.max_perturbations_per_episode

    def record_snapshot(self, scene_info: Mapping[str, Any]) -> None:
        """Save a deep copy of a clean scene snapshot for potential ``subtask_rollback``."""
        if not self.cfg.enabled:
            return
        self._saved_snapshots.append(copy.deepcopy(dict(scene_info)))

    def _apply_and_verify_scene(
        self,
        env: Any,
        *,
        env_idx: int,
        new_scene: dict[str, Any],
        backup_scene: dict[str, Any],
        settle_steps: int = 2,
    ) -> bool:
        sm = env.scene_manager
        lm = sm.layout_manager
        lm.set_saved_layout(env_idx, new_scene)
        sm.apply_saved_poses(env_idx_list=[env_idx])
        for _ in range(max(1, int(settle_steps))):
            env.sim_step()
        stable = bool(lm.check_layout_stability(env))
        if not stable:
            # Roll back immediately to prevent PhysX explosion
            lm.set_saved_layout(env_idx, backup_scene)
            sm.apply_saved_poses(env_idx_list=[env_idx])
            env.sim_step()
        return stable

    def inject_object_shift(
        self,
        env: Any,
        *,
        env_idx: int,
        scene_info: Mapping[str, Any],
        target_object: str,
    ) -> PerturbationEvent:
        """Displace ``target_object`` in XY by 5-10 cm via ``apply_saved_poses`` + stability check."""
        assert_training_only_episode(
            eval_mode=self.eval_mode, layout=self.layout, seed=self.seed, episode_id=self.episode_id
        )
        if not self.can_inject or "object_shift" not in self.cfg.kinds:
            return PerturbationEvent("object_shift", False, "disabled_or_budget_exhausted")

        backup = copy.deepcopy(dict(scene_info))
        objs = backup.get("objects")
        if not isinstance(objs, Mapping) or target_object not in objs:
            return PerturbationEvent("object_shift", False, f"missing_target:{target_object}")

        radius = self._rng.uniform(self.cfg.shift_min_m, self.cfg.shift_max_m)
        angle = self._rng.uniform(0.0, 2.0 * math.pi)
        dx = radius * math.cos(angle)
        dy = radius * math.sin(angle)

        shifted = copy.deepcopy(backup)
        pose = list(shifted["objects"][target_object]["pose"])
        pose[0] = float(pose[0]) + dx
        pose[1] = float(pose[1]) + dy
        shifted["objects"][target_object]["pose"] = pose

        stable = self._apply_and_verify_scene(
            env, env_idx=env_idx, new_scene=shifted, backup_scene=backup
        )
        ev = PerturbationEvent(
            kind="object_shift",
            applied=stable,
            reason="ok" if stable else "unstable_rolled_back",
            details={
                "target_object": target_object,
                "dx_m": round(dx, 4),
                "dy_m": round(dy, 4),
                "dist_m": round(radius, 4),
            },
        )
        if stable:
            self.events.append(ev)
        return ev

    def inject_gripper_slip(
        self,
        env: Any,
        *,
        env_idx: int,
        arm: str,
        open_command_fn: Any,
    ) -> PerturbationEvent:
        """Inject brief k-step gripper release after grasp closure (emulating slip/drop)."""
        assert_training_only_episode(
            eval_mode=self.eval_mode, layout=self.layout, seed=self.seed, episode_id=self.episode_id
        )
        if not self.can_inject or "gripper_slip" not in self.cfg.kinds:
            return PerturbationEvent("gripper_slip", False, "disabled_or_budget_exhausted")

        steps_run = 0
        for _ in range(self.cfg.slip_steps):
            open_command_fn(env, env_idx, arm)
            env.sim_step()
            steps_run += 1
        ev = PerturbationEvent(
            kind="gripper_slip",
            applied=True,
            reason="ok",
            details={"arm": arm, "slip_steps": steps_run},
        )
        self.events.append(ev)
        return ev

    def maybe_inject_subtask_rollback(
        self,
        env: Any,
        *,
        env_idx: int,
        current_scene: Mapping[str, Any],
    ) -> PerturbationEvent:
        """Check ``reward_manager.step``; on subtask progress, roll back to an earlier snapshot."""
        assert_training_only_episode(
            eval_mode=self.eval_mode, layout=self.layout, seed=self.seed, episode_id=self.episode_id
        )
        if not self.can_inject or "subtask_rollback" not in self.cfg.kinds:
            return PerturbationEvent("subtask_rollback", False, "disabled_or_budget_exhausted")
        if not self._saved_snapshots:
            return PerturbationEvent("subtask_rollback", False, "no_saved_snapshot")

        rew_out = env.reward_manager.step(env_idx_list=[env_idx])
        score = float(rew_out[0] if isinstance(rew_out, (list, tuple)) and rew_out else rew_out)
        progressed = score > self._last_subtask_score
        self._last_subtask_score = max(self._last_subtask_score, score)
        if not progressed:
            return PerturbationEvent("subtask_rollback", False, "no_subtask_progress")

        target_snap = copy.deepcopy(self._saved_snapshots[0])
        backup = copy.deepcopy(dict(current_scene))
        stable = self._apply_and_verify_scene(
            env, env_idx=env_idx, new_scene=target_snap, backup_scene=backup
        )
        ev = PerturbationEvent(
            kind="subtask_rollback",
            applied=stable,
            reason="ok" if stable else "unstable_rolled_back",
            details={"trigger_score": round(score, 4)},
        )
        if stable:
            self.events.append(ev)
        return ev


class GuidedDaggerHintController:
    """Injects temporary teacher recovery hints during DAgger rollouts and strips them before SFT."""

    @staticmethod
    def inject_teacher_hint(
        messages: Sequence[Mapping[str, Any]],
        hint_text: str,
    ) -> list[dict[str, Any]]:
        """Append a delimited teacher recovery hint to the latest user observation (non-mutating)."""
        out = [copy.deepcopy(dict(m)) for m in messages]
        block = f"{_HINT_OPEN}\n{hint_text.strip()}\n{_HINT_CLOSE}"
        for idx in range(len(out) - 1, -1, -1):
            if str(out[idx].get("role") or "") == "user":
                c = out[idx].get("content")
                if isinstance(c, list):
                    out[idx]["content"] = list(c) + [{"type": "text", "text": block}]
                else:
                    base = str(c or "")
                    sep = "\n" if base else ""
                    out[idx]["content"] = f"{base}{sep}{block}"
                return out
        out.append({"role": "user", "content": block})
        return out

    @staticmethod
    def strip_teacher_hints(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Remove all ``[GUIDED_DAGGER_HINT]...[/GUIDED_DAGGER_HINT]`` blocks before SFT export."""
        out: list[dict[str, Any]] = []
        for m in messages:
            m2 = copy.deepcopy(dict(m))
            c = m2.get("content")
            if isinstance(c, str):
                m2["content"] = _HINT_BLOCK_RE.sub("", c).strip()
            elif isinstance(c, list):
                new_parts: list[Any] = []
                for p in c:
                    if isinstance(p, Mapping) and p.get("type") == "text":
                        cleaned = _HINT_BLOCK_RE.sub("", str(p.get("text") or "")).strip()
                        if cleaned:
                            p2 = dict(p)
                            p2["text"] = cleaned
                            new_parts.append(p2)
                    else:
                        new_parts.append(p)
                m2["content"] = new_parts
            out.append(m2)
        return out

    @staticmethod
    def has_teacher_hint(messages: Sequence[Mapping[str, Any]]) -> bool:
        for m in messages:
            c = m.get("content")
            if isinstance(c, str) and _HINT_OPEN in c:
                return True
            if isinstance(c, list):
                for p in c:
                    if isinstance(p, Mapping) and _HINT_OPEN in str(p.get("text") or ""):
                        return True
        return False
