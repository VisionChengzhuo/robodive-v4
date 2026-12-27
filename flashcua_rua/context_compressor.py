"""Idle-time KV-prefix-friendly context compressor for flashcua_rua."""

from __future__ import annotations

import base64
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import io
import re
import threading
import time
from typing import Any, Iterable, Iterator, Mapping

from PIL import Image

from .config import HarnessConfig

_PINNED_TEXT_RE = re.compile(r"(?:\bstart_[a-z0-9_]+|\btask[_\s-]?card\b|\[PINNED\])", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_DATA_URI_RE = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,(.+)$", re.DOTALL)
_PRUNED_PREFIX = "[pruned tool output"


_CROP_OR_SCALED_RE = re.compile(
    r"(?:"
    r"\b(?:delta_roi|fovea|global\s+context)\b"
    r"|\bx0\.\d+\b"
    r"|\[(?:delta_roi|fovea|crop|0\.\d+x|global_0\.\d+x)"
    r"|\[\d+\.\.\d+\]x\[\d+\.\.\d+\]"
    r")",
    re.IGNORECASE,
)
_CAM_BRACKET_RE = re.compile(
    r"\b([A-Za-z0-9_.-]+)\s*(?:\[(?:keyframe|delta_roi|fovea|0\.\d+x|global)|\b(?:delta_roi|fovea|global\s+context)\b)",
    re.IGNORECASE,
)
_CAM_KEY_RE = re.compile(r"\b(?:cam|camera)\s*[:=]\s*([A-Za-z0-9_.-]+)", re.IGNORECASE)
_KNOWN_CAM_RE = re.compile(
    r"\b(agentview|left_wrist|right_wrist|wrist|eye_in_hand|front_rgb|front|overhead|side|top)\b",
    re.IGNORECASE,
)


@dataclass
class CompactionStats:
    """Telemetry returned by ContextCompressor.compact_idle."""

    images_before: int
    images_after: int
    images_evicted: int
    images_downscaled: int
    tool_outputs_pruned: int
    reasoning_stripped: int
    bytes_saved_est: int
    elapsed_ms: float
    r2_mode: str
    evicted_cams: list[str] = field(default_factory=list)
    evicted_frame_ids: list[str] = field(default_factory=list)
    batch_triggered: bool = False


class ContextCompressor:
    """Compacts multi-turn chat histories during simulator idle windows.

    Design invariants:
    - Batched eviction (`images_max -> images_low`) to avoid per-turn KV-prefix thrashing.
    - Preserves `system` prompts, pinned `start_*` / task-card frames, and latest `N` frames.
    - Downscales intermediate non-pinned frames by 0.5x in-memory via Pillow + BytesIO.
    - Prunes stale tool outputs / tracebacks older than `keep_tool_turns`.
    - Strips prior-turn reasoning while preserving `preserve_thinking=True` empty `<think>` shells.
    - Zero `/dev/shm` usage anywhere.
    """

    def __init__(
        self,
        cfg: HarnessConfig,
        *,
        keep_tool_turns: int = 3,
        keep_latest_images: int = 4,
        max_hash_cache: int = 4096,
        batched_only: bool = False,
    ) -> None:
        if keep_tool_turns < 1:
            raise ValueError(f"keep_tool_turns must be >= 1, got {keep_tool_turns}")
        if keep_latest_images < 1:
            raise ValueError(f"keep_latest_images must be >= 1, got {keep_latest_images}")
        if max_hash_cache < 0:
            raise ValueError(f"max_hash_cache must be >= 0, got {max_hash_cache}")
        self.cfg = cfg
        self.keep_tool_turns = keep_tool_turns
        self.keep_latest_images = keep_latest_images
        self.batched_only = bool(batched_only)
        self._max_hash_cache = max_hash_cache
        self._downscaled_hashes: set[str] = set()
        self._downscaled_order: deque[str] = deque()
        self._resized_cache: OrderedDict[str, str] = OrderedDict()
        self._max_resized_cache = min(max_hash_cache, 256)
        self._lock = threading.Lock()
        self._sched_lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._worker_future: Future[None] | None = None
        self._worker_active: bool = False
        self._closed: bool = False
        self._queued_request: tuple[
            list[dict[str, Any]],
            int,
            str | None,
            tuple[Any, ...] | None,
            dict[Any, Any] | None,
            bool | None,
            Future[CompactionStats | None],
        ] | None = None
        self._completed_stats: list[CompactionStats] = []
        self._cumulative_stats: CompactionStats | None = None
        self._last_error: BaseException | None = None

    def _record_downscaled_hash(self, digest: str) -> None:
        if digest in self._downscaled_hashes:
            return
        self._downscaled_hashes.add(digest)
        self._downscaled_order.append(digest)
        while len(self._downscaled_order) > self._max_hash_cache:
            oldest = self._downscaled_order.popleft()
            self._downscaled_hashes.discard(oldest)

    @staticmethod
    def _coerce_meta_dict(obj: Any) -> dict[str, Any]:
        """Extract metadata fields from a Mapping or attribute-bearing picture object."""
        if obj is None or isinstance(obj, (int, str, float, bool)):
            return {}
        if isinstance(obj, Mapping):
            return dict(obj)
        meta: dict[str, Any] = {}
        for attr in (
            "pinned",
            "pin",
            "number",
            "id",
            "pic_id",
            "picture_id",
            "frame_id",
            "parent_frame_id",
            "view_type",
            "kind",
            "cam",
            "camera",
            "caption",
            "label",
            "name",
            "tag",
        ):
            if hasattr(obj, attr):
                val = getattr(obj, attr)
                if val is not None:
                    meta[attr] = val
        return meta

    @classmethod
    def _extract_picture_meta(
        cls,
        part: dict[str, Any],
        picture_metadata: Mapping[Any, Any] | None = None,
    ) -> dict[str, Any]:
        """Extract metadata from inline `_picture` and/or scalar ID via `picture_metadata`."""
        pic = part.get("_picture")
        inline_meta = cls._coerce_meta_dict(pic)

        resolved_meta: dict[str, Any] = {}
        if picture_metadata:
            candidates: list[Any] = []
            if isinstance(pic, (int, str)) and not isinstance(pic, bool):
                candidates.append(pic)
            for src in (part, inline_meta):
                for id_key in ("picture_id", "pic_id", "number", "id"):
                    val = src.get(id_key)
                    if val is not None and not isinstance(val, bool):
                        candidates.append(val)
            for cand in candidates:
                lookup_keys: list[Any] = [cand]
                if isinstance(cand, str):
                    s = cand.strip()
                    if s and s != cand:
                        lookup_keys.append(s)
                    if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
                        lookup_keys.append(int(s))
                elif isinstance(cand, int):
                    lookup_keys.append(str(cand))
                matched = None
                for k in lookup_keys:
                    if k in picture_metadata:
                        matched = picture_metadata[k]
                        break
                if matched is not None:
                    resolved_meta.update(cls._coerce_meta_dict(matched))
                    break

        if resolved_meta and inline_meta:
            merged = dict(resolved_meta)
            merged.update(inline_meta)
            return merged
        return inline_meta or resolved_meta

    @staticmethod
    def _normalize_pinned_ids(pinned_picture_ids: Iterable[Any] | None) -> set[str]:
        """Normalize caller-supplied pinned picture IDs into stripped string tokens."""
        out: set[str] = set()
        if pinned_picture_ids is None:
            return out
        for item in pinned_picture_ids:
            if item is None:
                continue
            if hasattr(item, "number") and getattr(item, "number") is not None:
                out.add(str(getattr(item, "number")).strip())
            if hasattr(item, "id") and getattr(item, "id") is not None:
                out.add(str(getattr(item, "id")).strip())
            if not hasattr(item, "number") and not hasattr(item, "id"):
                s = str(item).strip()
                if s:
                    out.add(s)
        return out

    @classmethod
    def _is_pinned_part(
        cls,
        msg: dict[str, Any],
        part: dict[str, Any],
        nearby_text: str,
        *,
        pinned_ids: set[str] | None = None,
        picture_metadata: Mapping[Any, Any] | None = None,
    ) -> bool:
        if msg.get("pinned") is True or msg.get("pin") is True:
            return True
        if part.get("pinned") is True or part.get("pin") is True:
            return True
        pic_meta = cls._extract_picture_meta(part, picture_metadata=picture_metadata)
        if pic_meta.get("pinned") is True or pic_meta.get("pin") is True:
            return True
        if pinned_ids:
            raw_pic = part.get("_picture")
            if (
                isinstance(raw_pic, (int, str))
                and not isinstance(raw_pic, bool)
                and str(raw_pic).strip() in pinned_ids
            ):
                return True
            for id_key in ("picture_id", "pic_id", "number", "id"):
                for src in (part, pic_meta):
                    raw_id = src.get(id_key)
                    if raw_id is not None and str(raw_id).strip() in pinned_ids:
                        return True
        for meta_key in ("label", "name", "tag", "cam", "camera", "kind", "caption", "id"):
            for src in (part, pic_meta):
                val = src.get(meta_key)
                if isinstance(val, str) and _PINNED_TEXT_RE.search(val):
                    return True
        if nearby_text and _PINNED_TEXT_RE.search(nearby_text):
            return True
        return False

    @staticmethod
    def _extract_msg_text(msg: dict[str, Any]) -> str:
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                p.get("text", "")
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            )
        return ""

    @staticmethod
    def _is_tool_message(msg: dict[str, Any]) -> bool:
        role = msg.get("role")
        if role == "tool":
            return True
        if role == "user" and msg.get("is_tool_output") is True:
            return True
        return False

    @staticmethod
    def _summarize_tool_text(text: str, turn_num: int) -> str | None:
        if text.startswith(_PRUNED_PREFIX):
            return None
        has_tb = "Traceback (most recent call last):" in text
        if not has_tb and len(text) <= 200:
            return None
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return None
        if has_tb:
            summary = lines[-1][:140]
        else:
            head = lines[0][:70]
            tail = lines[-1][:70] if len(lines) > 1 else ""
            summary = f"{head} ... {tail}" if tail and tail != head else head
        return f"{_PRUNED_PREFIX} (turn {turn_num}): {summary}]"

    @staticmethod
    def _infer_message_turns(messages: list[dict[str, Any]], current_turn: int) -> list[int]:
        assistant_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
        total_groups = len(assistant_indices)
        turns: list[int] = []
        group = 0
        for msg in messages:
            if msg.get("role") == "assistant":
                group += 1
            explicit = msg.get("turn")
            if isinstance(explicit, int):
                turns.append(explicit)
            elif total_groups > 0 and group > 0:
                turns.append(max(0, current_turn - (total_groups - group)))
            else:
                turns.append(0)
        return turns

    def _strip_prior_reasoning(self, messages: list[dict[str, Any]]) -> tuple[int, int]:
        if self.cfg.history_reasoning:
            return 0, 0
        stripped_count = 0
        bytes_saved = 0
        last_idx = len(messages) - 1

        for idx, msg in enumerate(messages):
            if msg.get("role") != "assistant":
                continue
            # Preserve an active trailing assistant turn if still at tail of messages.
            if idx == last_idx:
                continue

            rc = msg.get("reasoning_content")
            if isinstance(rc, str) and rc:
                bytes_saved += len(rc.encode("utf-8", errors="ignore"))
                msg["reasoning_content"] = ""
                stripped_count += 1

            content = msg.get("content")
            if isinstance(content, str) and "<think>" in content:
                new_content, changed, saved = self._collapse_think_blocks(content)
                if changed:
                    msg["content"] = new_content
                    bytes_saved += saved
                    stripped_count += 1
            elif isinstance(content, list):
                msg_changed = False
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        txt = part.get("text")
                        if isinstance(txt, str) and "<think>" in txt:
                            new_txt, changed, saved = self._collapse_think_blocks(txt)
                            if changed:
                                part["text"] = new_txt
                                bytes_saved += saved
                                msg_changed = True
                if msg_changed:
                    stripped_count += 1

        return stripped_count, bytes_saved

    @staticmethod
    def _collapse_think_blocks(text: str) -> tuple[str, bool, int]:
        changed = False
        saved = 0

        def _repl(match: re.Match[str]) -> str:
            nonlocal changed, saved
            inner = match.group(1)
            if inner.strip():
                changed = True
                saved += len(inner.encode("utf-8", errors="ignore"))
                return "<think>\n\n</think>"
            return match.group(0)

        new_text = _THINK_RE.sub(_repl, text)
        return new_text, changed, saved

    def _downscale_image_part(self, part: dict[str, Any]) -> tuple[bool, int]:
        img_obj = part.get("image_url")
        if not isinstance(img_obj, dict):
            return False, 0
        url = img_obj.get("url")
        if not isinstance(url, str):
            return False, 0
        match = _DATA_URI_RE.match(url.strip())
        if not match:
            return False, 0
        b64_data = match.group(1)
        try:
            raw_bytes = base64.b64decode(b64_data, validate=False)
        except Exception:
            return False, 0

        digest_in = hashlib.blake2b(raw_bytes, digest_size=12).hexdigest()
        if digest_in in self._downscaled_hashes:
            return False, 0

        orig_url_bytes = len(url.encode("utf-8", errors="ignore"))
        cached_url = self._resized_cache.get(digest_in)
        if cached_url is not None:
            self._resized_cache.move_to_end(digest_in)
            cached_bytes = len(cached_url.encode("utf-8", errors="ignore"))
            if cached_bytes >= orig_url_bytes:
                self._record_downscaled_hash(digest_in)
                return False, 0
            img_obj["url"] = cached_url
            return True, orig_url_bytes - cached_bytes

        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                w, h = im.size
                if min(w, h) <= 64:
                    self._record_downscaled_hash(digest_in)
                    return False, 0
                new_w = max(32, w // 2)
                new_h = max(32, h // 2)
                resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
                resized = im.convert("RGB").resize((new_w, new_h), resample)
                buf = io.BytesIO()
                resized.save(buf, format="JPEG", quality=self.cfg.jpeg_quality, optimize=True)
                new_bytes = buf.getvalue()
        except Exception:
            return False, 0

        new_b64 = base64.b64encode(new_bytes).decode("ascii")
        new_url = f"data:image/jpeg;base64,{new_b64}"
        new_url_bytes = len(new_url.encode("utf-8", errors="ignore"))
        if new_url_bytes >= orig_url_bytes:
            self._record_downscaled_hash(digest_in)
            return False, 0

        digest_out = hashlib.blake2b(new_bytes, digest_size=12).hexdigest()
        # Only record the downscaled output digest for idempotency so duplicate
        # full-res source frames are still downscaled on every occurrence.
        self._record_downscaled_hash(digest_out)
        if self._max_resized_cache > 0:
            self._resized_cache[digest_in] = new_url
            self._resized_cache.move_to_end(digest_in)
            while len(self._resized_cache) > self._max_resized_cache:
                self._resized_cache.popitem(last=False)

        img_obj["url"] = new_url
        return True, orig_url_bytes - new_url_bytes

    @classmethod
    def _extract_cam_and_is_keyframe(
        cls,
        msg: dict[str, Any],
        part: dict[str, Any],
        nearby_text: str,
        *,
        picture_metadata: Mapping[Any, Any] | None = None,
    ) -> tuple[str | None, bool]:
        """Infer camera name and whether the part is a full keyframe (vs crop/downscaled view)."""
        pic_meta = cls._extract_picture_meta(part, picture_metadata=picture_metadata)
        cam: str | None = None
        for key in ("cam", "camera", "kind"):
            val = part.get(key) or pic_meta.get(key) or msg.get(key)
            if isinstance(val, str) and val.strip():
                cam = val.strip()
                break

        meta_texts: list[str] = []
        for meta_key in ("label", "name", "tag", "caption", "kind", "id"):
            for src in (part, pic_meta):
                val = src.get(meta_key)
                if isinstance(val, str) and val.strip():
                    meta_texts.append(val.strip())
        if nearby_text:
            meta_texts.append(nearby_text)
        combined = "\n".join(meta_texts)

        if cam is None and combined:
            m = _CAM_BRACKET_RE.search(combined) or _CAM_KEY_RE.search(combined) or _KNOWN_CAM_RE.search(combined)
            if m:
                cam = m.group(1)

        is_crop_or_scaled = bool(combined and _CROP_OR_SCALED_RE.search(combined))
        view_type_raw = part.get("view_type") or pic_meta.get("view_type") or msg.get("view_type")
        if isinstance(view_type_raw, str) and view_type_raw.strip().lower() in (
            "delta",
            "delta_roi",
            "fovea",
            "foveated_roi",
            "crop",
            "downscaled",
        ):
            is_crop_or_scaled = True
        return cam, not is_crop_or_scaled

    @classmethod
    def _extract_frame_deps(
        cls,
        msg: dict[str, Any],
        part: dict[str, Any],
        is_full_keyframe: bool,
        *,
        picture_metadata: Mapping[Any, Any] | None = None,
    ) -> tuple[str | None, str | None, str]:
        """Return (frame_id, parent_frame_id, view_type) from part or picture_metadata."""
        pic_meta = cls._extract_picture_meta(part, picture_metadata=picture_metadata)
        frame_id: str | None = None
        for key in ("frame_id", "picture_id", "pic_id", "number", "id"):
            val = part.get(key) if part.get(key) is not None else pic_meta.get(key)
            if val is not None and not isinstance(val, bool) and str(val).strip():
                frame_id = str(val).strip()
                break
        parent_id: str | None = None
        for key in ("parent_frame_id", "parent_id", "ref_frame_id"):
            val = part.get(key) if part.get(key) is not None else pic_meta.get(key)
            if val is not None and not isinstance(val, bool) and str(val).strip():
                parent_id = str(val).strip()
                break
        vt_raw = part.get("view_type") or pic_meta.get("view_type") or msg.get("view_type")
        if isinstance(vt_raw, str) and vt_raw.strip():
            view_type = vt_raw.strip().lower()
        else:
            view_type = "keyframe" if is_full_keyframe else "delta"
        return frame_id, parent_id, view_type

    def _iter_message_image_records(
        self,
        messages: list[dict[str, Any]],
        *,
        pinned_picture_ids: Iterable[Any] | None = None,
        picture_metadata: Mapping[Any, Any] | None = None,
    ) -> Iterator[
        tuple[int, int, bool, str | None, bool, str | None, str | None, str]
    ]:
        """Yield (msg_idx, part_idx, is_pinned, cam, is_full_kf, frame_id, parent_frame_id, view_type)."""
        pinned_ids = self._normalize_pinned_ids(pinned_picture_ids)
        for msg_idx, msg in enumerate(messages):
            if msg.get("role") == "system":
                continue
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            last_text = ""
            for part_idx, part in enumerate(content):
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    last_text = str(part.get("text") or "")
                elif part.get("type") == "image_url":
                    # Use only the immediate preceding text part for per-image metadata isolation.
                    pinned = self._is_pinned_part(
                        msg,
                        part,
                        last_text,
                        pinned_ids=pinned_ids,
                        picture_metadata=picture_metadata,
                    )
                    cam, is_kf = self._extract_cam_and_is_keyframe(
                        msg, part, last_text, picture_metadata=picture_metadata
                    )
                    frame_id, parent_frame_id, view_type = self._extract_frame_deps(
                        msg, part, is_kf, picture_metadata=picture_metadata
                    )
                    last_text = ""
                    yield (
                        msg_idx,
                        part_idx,
                        pinned,
                        cam,
                        is_kf,
                        frame_id,
                        parent_frame_id,
                        view_type,
                    )

    def _iter_message_images(
        self,
        messages: list[dict[str, Any]],
        *,
        pinned_picture_ids: Iterable[Any] | None = None,
        picture_metadata: Mapping[Any, Any] | None = None,
    ) -> Iterator[tuple[int, int, bool, str | None, bool]]:
        """Yield (msg_idx, part_idx, is_pinned, cam, is_full_keyframe) for non-system image_url parts."""
        for (
            msg_idx,
            part_idx,
            pinned,
            cam,
            is_kf,
            _,
            _,
            _,
        ) in self._iter_message_image_records(
            messages,
            pinned_picture_ids=pinned_picture_ids,
            picture_metadata=picture_metadata,
        ):
            yield (msg_idx, part_idx, pinned, cam, is_kf)

    @staticmethod
    def _merge_stats(stats_list: list[CompactionStats]) -> CompactionStats:
        first = stats_list[0]
        last = stats_list[-1]
        merged_cams = list(dict.fromkeys(cam for s in stats_list for cam in s.evicted_cams))
        merged_frame_ids = list(
            dict.fromkeys(fid for s in stats_list for fid in s.evicted_frame_ids)
        )
        return CompactionStats(
            images_before=first.images_before,
            images_after=last.images_after,
            images_evicted=sum(s.images_evicted for s in stats_list),
            images_downscaled=sum(s.images_downscaled for s in stats_list),
            tool_outputs_pruned=sum(s.tool_outputs_pruned for s in stats_list),
            reasoning_stripped=sum(s.reasoning_stripped for s in stats_list),
            bytes_saved_est=sum(s.bytes_saved_est for s in stats_list),
            elapsed_ms=round(sum(s.elapsed_ms for s in stats_list), 2),
            r2_mode=last.r2_mode,
            evicted_cams=merged_cams,
            evicted_frame_ids=merged_frame_ids,
            batch_triggered=any(s.batch_triggered for s in stats_list),
        )

    @property
    def cumulative_stats(self) -> CompactionStats | None:
        """Return cumulative retained compaction statistics across all runs."""
        with self._sched_lock:
            return self._cumulative_stats

    def compact_idle(
        self,
        messages: list[dict[str, Any]],
        *,
        current_turn: int,
        r2_mode: str | None = None,
        pinned_picture_ids: Iterable[Any] | None = None,
        picture_metadata: Mapping[Any, Any] | None = None,
        batched_only: bool | None = None,
    ) -> CompactionStats:
        """Compact chat history in-place with prefix-friendly batched eviction."""
        t0 = time.monotonic()
        effective_r2 = r2_mode or self.cfg.r2_mode
        use_batched_only = self.batched_only if batched_only is None else bool(batched_only)
        # Materialize one-shot iterables once so Pass 1/Pass 2 scans see identical pins.
        pinned_ids_tuple = (
            tuple(pinned_picture_ids) if pinned_picture_ids is not None else None
        )

        with self._lock:
            if use_batched_only:
                pre_refs = list(
                    self._iter_message_image_records(
                        messages,
                        pinned_picture_ids=pinned_ids_tuple,
                        picture_metadata=picture_metadata,
                    )
                )
                pre_count = len(pre_refs)
                if pre_count <= self.cfg.images_max:
                    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    return CompactionStats(
                        images_before=pre_count,
                        images_after=pre_count,
                        images_evicted=0,
                        images_downscaled=0,
                        tool_outputs_pruned=0,
                        reasoning_stripped=0,
                        bytes_saved_est=0,
                        elapsed_ms=elapsed_ms,
                        r2_mode=effective_r2,
                        batch_triggered=False,
                    )

            bytes_saved = 0

            # 1. Strip prior-turn reasoning while preserving empty <think> shells.
            reasoning_stripped, reas_saved = self._strip_prior_reasoning(messages)
            bytes_saved += reas_saved

            # 2. Prune stale tool outputs / tracebacks older than keep_tool_turns.
            inferred_turns = self._infer_message_turns(messages, current_turn)
            cutoff_turn = current_turn - self.keep_tool_turns
            tool_outputs_pruned = 0

            for idx, msg in enumerate(messages):
                if msg.get("role") == "system" or not self._is_tool_message(msg):
                    continue
                msg_turn = inferred_turns[idx]
                if msg_turn > cutoff_turn:
                    continue
                content = msg.get("content")
                if isinstance(content, str):
                    summary = self._summarize_tool_text(content, msg_turn)
                    if summary is not None:
                        bytes_saved += max(
                            0,
                            len(content.encode("utf-8", errors="ignore"))
                            - len(summary.encode("utf-8", errors="ignore")),
                        )
                        msg["content"] = summary
                        tool_outputs_pruned += 1
                elif isinstance(content, list):
                    pruned_any = False
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            txt = part.get("text")
                            if isinstance(txt, str):
                                summary = self._summarize_tool_text(txt, msg_turn)
                                if summary is not None:
                                    bytes_saved += max(
                                        0,
                                        len(txt.encode("utf-8", errors="ignore"))
                                        - len(summary.encode("utf-8", errors="ignore")),
                                    )
                                    part["text"] = summary
                                    pruned_any = True
                    if pruned_any:
                        tool_outputs_pruned += 1

            # 3. Collect all non-system image parts in chronological order.
            image_refs = list(
                self._iter_message_image_records(
                    messages,
                    pinned_picture_ids=pinned_ids_tuple,
                    picture_metadata=picture_metadata,
                )
            )

            images_before = len(image_refs)
            keep_latest_n = min(self.keep_latest_images, self.cfg.images_low)
            protected_tail_start = max(0, images_before - keep_latest_n)

            # When R2 transport is active, identify the most recent full keyframe per camera
            # AND any parent_frame_id required by pinned/tail delta frames.
            latest_kf_pos_by_cam: dict[str, int] = {}
            protected_parent_ids: set[str] = set()
            if effective_r2 != "full":
                for pos, (_, _, is_pinned, cam, is_kf, _, parent_fid, _) in enumerate(
                    image_refs
                ):
                    if cam and is_kf:
                        latest_kf_pos_by_cam[cam] = pos
                    if (is_pinned or pos >= protected_tail_start) and parent_fid:
                        protected_parent_ids.add(parent_fid)
            protected_kf_positions = set(latest_kf_pos_by_cam.values())

            # 4. Batched prefix-friendly eviction when images_before > images_max.
            evict_set: set[tuple[int, int]] = set()
            evicted_cams_list: list[str] = []
            evicted_cams_seen: set[str] = set()
            evicted_frame_ids_list: list[str] = []
            evicted_fids_seen: set[str] = set()

            def _record_evicted(cam_name: str | None, fid: str | None) -> None:
                if effective_r2 != "full" and cam_name and cam_name not in evicted_cams_seen:
                    evicted_cams_seen.add(cam_name)
                    evicted_cams_list.append(cam_name)
                if fid and fid not in evicted_fids_seen:
                    evicted_fids_seen.add(fid)
                    evicted_frame_ids_list.append(fid)

            if images_before > self.cfg.images_max:
                need_evict = images_before - self.cfg.images_low
                # Pass 1: evict non-pinned, non-latest frames while protecting each camera's
                # latest keyframe and parent frames referenced by protected/retained deltas.
                for pos, (
                    msg_idx,
                    part_idx,
                    is_pinned,
                    cam,
                    is_kf,
                    fid,
                    _,
                    _,
                ) in enumerate(image_refs):
                    if len(evict_set) >= need_evict:
                        break
                    if (
                        is_pinned
                        or pos >= protected_tail_start
                        or pos in protected_kf_positions
                        or (fid is not None and fid in protected_parent_ids)
                    ):
                        continue
                    evict_set.add((msg_idx, part_idx))
                    _record_evicted(cam, fid)

                # Pass 2: if budget strictly requires more evictions, allow evicting older
                # keyframes/parents and cascade-evict any non-protected orphaned deltas.
                if len(evict_set) < need_evict:
                    for pos, (
                        msg_idx,
                        part_idx,
                        is_pinned,
                        cam,
                        is_kf,
                        fid,
                        _,
                        _,
                    ) in enumerate(image_refs):
                        if len(evict_set) >= need_evict:
                            break
                        if (
                            is_pinned
                            or pos >= protected_tail_start
                            or (msg_idx, part_idx) in evict_set
                        ):
                            continue
                        evict_set.add((msg_idx, part_idx))
                        _record_evicted(cam, fid)

                if evicted_fids_seen and effective_r2 != "full":
                    # Dependency closure: remove non-pinned/non-tail orphaned deltas whose
                    # parent keyframe was evicted, and mark remaining affected cameras/frames.
                    changed = True
                    while changed:
                        changed = False
                        for pos, (
                            msg_idx,
                            part_idx,
                            is_pinned,
                            cam,
                            _,
                            fid,
                            parent_fid,
                            _,
                        ) in enumerate(image_refs):
                            if parent_fid and parent_fid in evicted_fids_seen:
                                if (
                                    not is_pinned
                                    and pos < protected_tail_start
                                    and (msg_idx, part_idx) not in evict_set
                                ):
                                    evict_set.add((msg_idx, part_idx))
                                    _record_evicted(cam, fid)
                                    changed = True
                                elif (msg_idx, part_idx) not in evict_set:
                                    _record_evicted(cam, fid)

            # Apply evictions per message (reverse part order to preserve indices).
            images_evicted = 0
            if evict_set:
                by_msg: dict[int, list[int]] = {}
                for msg_idx, part_idx in evict_set:
                    by_msg.setdefault(msg_idx, []).append(part_idx)
                for msg_idx, part_indices in by_msg.items():
                    content = messages[msg_idx]["content"]
                    for part_idx in sorted(part_indices, reverse=True):
                        part = content[part_idx]
                        url = (part.get("image_url") or {}).get("url", "")
                        url_bytes = len(str(url).encode("utf-8", errors="ignore"))
                        has_other_parts = len(content) > 1
                        if has_other_parts:
                            bytes_saved += url_bytes
                            content.pop(part_idx)
                        else:
                            bytes_saved += max(0, url_bytes - len(b"[evicted frame]"))
                            content[part_idx] = {"type": "text", "text": "[evicted frame]"}
                        images_evicted += 1

            # 5. Downscale remaining intermediate non-pinned, non-latest frames (0.5x JPEG).
            images_downscaled = 0
            remaining_refs = list(
                self._iter_message_image_records(
                    messages,
                    pinned_picture_ids=pinned_ids_tuple,
                    picture_metadata=picture_metadata,
                )
            )
            rem_latest_kf_pos: dict[str, int] = {}
            rem_needed_parents: set[str] = set()
            if effective_r2 != "full":
                for pos, (_, _, _, cam, is_kf, _, parent_fid, _) in enumerate(remaining_refs):
                    if cam and is_kf:
                        rem_latest_kf_pos[cam] = pos
                    if parent_fid:
                        rem_needed_parents.add(parent_fid)

            images_after = len(remaining_refs)
            rem_tail_start = max(0, images_after - keep_latest_n)
            for pos, (
                msg_idx,
                part_idx,
                is_pinned,
                cam,
                is_kf,
                fid,
                _,
                _,
            ) in enumerate(remaining_refs):
                if is_pinned or pos >= rem_tail_start:
                    continue
                # Preserve each camera's most recent full keyframe and active parent frames under R2.
                if effective_r2 != "full" and (
                    (cam and is_kf and pos == rem_latest_kf_pos.get(cam))
                    or (fid is not None and fid in rem_needed_parents)
                ):
                    continue
                part = messages[msg_idx]["content"][part_idx]
                did_scale, saved = self._downscale_image_part(part)
                if did_scale:
                    images_downscaled += 1
                    bytes_saved += saved
                    _record_evicted(cam, fid)

            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
            return CompactionStats(
                images_before=images_before,
                images_after=images_after,
                images_evicted=images_evicted,
                images_downscaled=images_downscaled,
                tool_outputs_pruned=tool_outputs_pruned,
                reasoning_stripped=reasoning_stripped,
                bytes_saved_est=bytes_saved,
                elapsed_ms=elapsed_ms,
                r2_mode=effective_r2,
                evicted_cams=evicted_cams_list,
                evicted_frame_ids=evicted_frame_ids_list,
                batch_triggered=(images_before > self.cfg.images_max),
            )

    def _run_scheduled_compaction(self) -> None:
        while True:
            with self._sched_lock:
                req = self._queued_request
                if req is None:
                    self._worker_active = False
                    self._worker_future = None
                    return
                self._queued_request = None
            msgs, turn, mode, pinned_ids, pic_meta, batch_only, req_future = req
            try:
                stats = self.compact_idle(
                    msgs,
                    current_turn=turn,
                    r2_mode=mode,
                    pinned_picture_ids=pinned_ids,
                    picture_metadata=pic_meta,
                    batched_only=batch_only,
                )
            except BaseException as exc:
                with self._sched_lock:
                    self._last_error = exc
                    self._worker_active = False
                    self._worker_future = None
                    queued_pending = self._queued_request
                    self._queued_request = None
                if not req_future.done():
                    req_future.set_exception(exc)
                if queued_pending is not None and not queued_pending[6].done():
                    queued_pending[6].set_result(None)
                raise
            with self._sched_lock:
                self._completed_stats.append(stats)
                self._cumulative_stats = (
                    stats
                    if self._cumulative_stats is None
                    else self._merge_stats([self._cumulative_stats, stats])
                )
            if not req_future.done():
                req_future.set_result(stats)

    def schedule_idle_compact(
        self,
        messages: list[dict[str, Any]],
        *,
        current_turn: int,
        r2_mode: str | None = None,
        pinned_picture_ids: Iterable[Any] | None = None,
        picture_metadata: Mapping[Any, Any] | None = None,
        batched_only: bool | None = None,
    ) -> Future[CompactionStats | None]:
        """Schedule idle compaction with a per-request Future and explicit supersession."""
        pinned_tuple = tuple(pinned_picture_ids) if pinned_picture_ids is not None else None
        pic_meta_copy = dict(picture_metadata) if picture_metadata is not None else None
        req_future: Future[CompactionStats | None] = Future()
        superseded_fut: Future[CompactionStats | None] | None = None
        with self._sched_lock:
            if self._closed:
                raise RuntimeError("ContextCompressor is closed")
            if self._queued_request is not None:
                superseded_fut = self._queued_request[6]
            self._queued_request = (
                messages,
                current_turn,
                r2_mode,
                pinned_tuple,
                pic_meta_copy,
                batched_only,
                req_future,
            )
            if not (self._worker_active and self._worker_future is not None):
                if self._executor is None:
                    self._executor = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="ctx-compact"
                    )
                self._worker_active = True
                self._worker_future = self._executor.submit(
                    self._run_scheduled_compaction
                )
        if superseded_fut is not None and not superseded_fut.done():
            superseded_fut.set_result(None)
        return req_future

    def await_if_running(self, timeout: float | None = None) -> CompactionStats | None:
        """Wait for any in-flight background compaction and drain accumulated stats."""
        while True:
            with self._sched_lock:
                wf = self._worker_future
            if wf is not None:
                try:
                    wf.result(timeout=timeout)
                except BaseException as exc:
                    with self._sched_lock:
                        if self._last_error is exc:
                            self._last_error = None
                    raise
            with self._sched_lock:
                if self._last_error is not None:
                    err = self._last_error
                    self._last_error = None
                    raise err
                if self._worker_future is not None or self._worker_active:
                    continue
                if not self._completed_stats:
                    return None
                merged = self._merge_stats(self._completed_stats)
                self._completed_stats.clear()
                return merged

    def close(self) -> None:
        queued_fut: Future[CompactionStats | None] | None = None
        executor_to_shutdown: ThreadPoolExecutor | None = None
        worker_fut: Future[None] | None = None
        with self._sched_lock:
            self._closed = True
            if self._queued_request is not None:
                queued_fut = self._queued_request[6]
            self._queued_request = None
            executor_to_shutdown = self._executor
            self._executor = None
            worker_fut = self._worker_future
        if queued_fut is not None and not queued_fut.done():
            queued_fut.set_result(None)
        if worker_fut is not None:
            try:
                worker_fut.result()
            except BaseException:
                pass
        if executor_to_shutdown is not None:
            executor_to_shutdown.shutdown(wait=True)
        with self._sched_lock:
            self._worker_active = False
            self._worker_future = None
            self._last_error = None
