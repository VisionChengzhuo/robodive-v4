"""Deterministic frame canonicalization and thread-safe pre-encode cache.

Enables:
1. Canonical frame dimensions (32-pixel alignment for Qwen3.5-VL ``patch_size=16``,
   ``spatial_merge_size=2``) so vLLM's ``--mm-processor-cache-gb`` achieves high
   cache hit rates across turns.
2. Thread-safe ``PreEncodeCache`` populated inside ``session.dispatch`` idle hooks
   (``goto`` / ``both`` / ``arc`` / ``look``) so JPEG & R2 motion-transport encoding
   overlaps with simulator step completion before ``Gateway.ask()`` begins.
   Speculative ``preencode()`` calls never advance the delivered ``_prev_frames``
   reference history; only ``get_or_encode(..., commit_history=True)`` or explicit
   ``commit_delivered()`` updates the reference frame seen by the model.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import base64
import copy
import hashlib
import json
import math
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from dataclasses import replace
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image

from .motion_transport import (
    CameraKind,
    MotionTransport,
    TransportPacket,
    _encode_jpeg,
    _ensure_rgb_uint8,
)

CacheKey = tuple[
    str,
    str,
    str | None,
    str,
    tuple[float, float] | None,
    bool,
    tuple[int, int, int, int] | None,
    tuple[Any, ...],
    tuple[bool, tuple[int, int] | None, bool, bool],
]


def _align_dim_32(val: int) -> int:
    return max(32, int(round(val / 32.0)) * 32)


def canonicalize_frame(
    image: np.ndarray,
    *,
    target_size: tuple[int, int] | None = None,
    align_32: bool = True,
    preserve_coords: bool = False,
) -> np.ndarray:
    """Normalize an image to contiguous RGB uint8 with optional 32-px VL alignment.

    Args:
        image: Input array (HxW, HxWx3, or HxWx4).
        target_size: Optional ``(width, height)`` target size.
        align_32: If True, align output width and height to multiples of 32 for
            deterministic Qwen3.5-VL visual patch caching.
        preserve_coords: If True and ``target_size is None``, skip resizing non-32-aligned
            frames (e.g. ``1280x720``) so 1:1 ``(u, v)`` coordinates remain unshifted.
    """
    rgb = _ensure_rgb_uint8(image)
    h, w = rgb.shape[:2]

    if target_size is not None:
        tw, th = max(1, int(target_size[0])), max(1, int(target_size[1]))
    else:
        tw, th = w, h

    if align_32 and not (preserve_coords and target_size is None):
        tw = _align_dim_32(tw)
        th = _align_dim_32(th)

    if tw == w and th == h:
        return np.ascontiguousarray(rgb)

    pil_img = Image.fromarray(rgb, mode="RGB")
    resized = pil_img.resize((tw, th), resample=Image.Resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8))


def compute_frame_hash(image: np.ndarray) -> str:
    """Compute a fast deterministic content hash for an image array."""
    arr = np.ascontiguousarray(image)
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{arr.shape}:{arr.dtype.str}:".encode("ascii"))
    h.update(memoryview(arr))
    return h.hexdigest()


def _clone_packet(packet: TransportPacket) -> TransportPacket:
    """Return a defensive deep copy so callers cannot mutate cached packet or views."""
    cloned_views = [
        replace(
            v,
            crop_box=tuple(v.crop_box) if v.crop_box is not None else None,
        )
        for v in packet.views
    ]
    return replace(
        packet,
        views=cloned_views,
        telemetry=copy.deepcopy(packet.telemetry),
    )


class PreEncodeCache:
    """Thread-safe bounded LRU cache for pre-encoded ``TransportPacket`` objects."""

    def __init__(
        self,
        *,
        max_entries: int = 128,
        transport: MotionTransport | None = None,
        canonicalize: bool = False,
        target_size: tuple[int, int] | None = None,
        align_32: bool = True,
        preserve_coords: bool = True,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.transport = transport
        self.canonicalize = canonicalize
        self.target_size = target_size
        self.align_32 = align_32
        self.preserve_coords = bool(preserve_coords)

        self._lock = threading.RLock()
        self._entries: OrderedDict[CacheKey, TransportPacket] = OrderedDict()
        self._prev_frames: dict[str, np.ndarray] = {}
        self._cam_gen: dict[str, int] = {}
        self._global_gen: int = 0
        self._next_seq: int = 0
        self._last_committed_seq: dict[str, int] = {}
        self._last_committed_step: dict[str, int] = {}

        self._hits = 0
        self._misses = 0
        self._preencodes = 0
        self._invalidations = 0
        self._evictions = 0
        self._stale_commits_rejected = 0

    def _cam_generation_locked(self, cam: str) -> tuple[int, int]:
        return (self._global_gen, self._cam_gen.get(str(cam), 0))

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        """Return an immutable contiguous RGB snapshot immune to caller buffer reuse (P1-19)."""
        if self.canonicalize:
            arr = canonicalize_frame(
                image,
                target_size=self.target_size,
                align_32=self.align_32,
                preserve_coords=self.preserve_coords,
            )
        else:
            arr = _ensure_rgb_uint8(image)
        snap = np.ascontiguousarray(arr).copy()
        snap.setflags(write=False)
        return snap

    @staticmethod
    def _compose_delivered_reference(
        prev_ref: np.ndarray | None,
        current_frame: np.ndarray,
        packet: TransportPacket | None,
    ) -> np.ndarray:
        """Advance reference ONLY for actually delivered regions (`P1-16`)."""
        if packet is None or packet.mode_decision in ("keyframe", "foveated") or prev_ref is None or prev_ref.shape != current_frame.shape:
            out = current_frame.copy()
            out.setflags(write=False)
            return out
        if packet.mode_decision == "delta_roi":
            composite = prev_ref.copy()
            h, w = current_frame.shape[:2]
            patched = False
            for v in packet.views:
                if v.crop_box is None:
                    continue
                x0, y0, x1, y1 = v.crop_box
                x0 = max(0, min(w, int(x0)))
                y0 = max(0, min(h, int(y0)))
                x1 = max(x0, min(w, int(x1)))
                y1 = max(y0, min(h, int(y1)))
                if x1 > x0 and y1 > y0:
                    composite[y0:y1, x0:x1] = current_frame[y0:y1, x0:x1]
                    patched = True
            composite.setflags(write=False)
            return composite if patched else prev_ref
        out = prev_ref.copy()
        out.setflags(write=False)
        return out

    def _make_key(
        self,
        cam: str,
        frame_hash: str,
        prev_hash: str | None,
        *,
        camera_kind: CameraKind,
        tcp_delta: tuple[float, float] | None,
        roi_hint: tuple[int, int, int, int] | None,
        encode_sig: str | None = None,
    ) -> CacheKey:
        if tcp_delta is not None:
            dp_raw, dt_raw = float(tcp_delta[0]), float(tcp_delta[1])
            norm_tcp: Any = (
                dp_raw + 0.0 if math.isfinite(dp_raw) else ("nonfinite", "nan" if math.isnan(dp_raw) else ("+inf" if dp_raw > 0 else "-inf")),
                dt_raw + 0.0 if math.isfinite(dt_raw) else ("nonfinite", "nan" if math.isnan(dt_raw) else ("+inf" if dt_raw > 0 else "-inf")),
            )
        else:
            norm_tcp = None
        tcp_moved = (
            self.transport.is_tcp_motion(camera_kind, tcp_delta)
            if self.transport is not None
            else (camera_kind != "static")
        )
        norm_roi = (
            (int(roi_hint[0]), int(roi_hint[1]), int(roi_hint[2]), int(roi_hint[3]))
            if roi_hint is not None
            else None
        )
        if encode_sig is not None:
            transport_sig: tuple[Any, ...] = ("custom_encoder", str(encode_sig))
        elif self.transport is not None and hasattr(self.transport, "config_signature"):
            transport_sig = tuple(self.transport.config_signature())
        elif self.transport is not None:
            transport_sig = (str(self.transport.mode), int(self.transport.quality))
        else:
            transport_sig = ("custom",)
        prep_sig = (bool(self.canonicalize), self.target_size, bool(self.align_32), bool(self.preserve_coords))
        return (
            str(cam),
            frame_hash,
            prev_hash,
            str(camera_kind),
            norm_tcp,
            tcp_moved,
            norm_roi,
            transport_sig,
            prep_sig,
        )

    def _commit_reference_locked(
        self,
        cam: str,
        prepared_img: np.ndarray,
        *,
        packet: TransportPacket | None,
        commit_seq: int | None = None,
        step_id: int | str | None = None,
    ) -> bool:
        cam_s = str(cam)
        last_seq = self._last_committed_seq.get(cam_s, -1)
        if commit_seq is not None and commit_seq < last_seq:
            self._stale_commits_rejected += 1
            return False
        parsed_step: int | None = None
        if step_id is not None and not isinstance(step_id, bool):
            try:
                parsed_step = int(step_id)
            except (TypeError, ValueError):
                parsed_step = None
        if parsed_step is not None and parsed_step < self._last_committed_step.get(cam_s, -1):
            self._stale_commits_rejected += 1
            return False
        new_ref = self._compose_delivered_reference(self._prev_frames.get(cam_s), prepared_img, packet)
        self._prev_frames[cam_s] = new_ref
        if commit_seq is not None:
            self._last_committed_seq[cam_s] = commit_seq
        if parsed_step is not None:
            self._last_committed_step[cam_s] = parsed_step
        return True

    def _store_locked(
        self,
        cam: str,
        key: CacheKey | None,
        packet: TransportPacket,
        prepared_img: np.ndarray,
        *,
        commit_history: bool,
        commit_seq: int | None = None,
        step_id: int | str | None = None,
    ) -> None:
        if key is not None:
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = _clone_packet(packet)
        if commit_history:
            self._commit_reference_locked(
                cam,
                prepared_img,
                packet=packet,
                commit_seq=commit_seq,
                step_id=step_id,
            )

        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
            self._evictions += 1

    def _encode_with_transport(
        self,
        cam: str,
        prepared: np.ndarray,
        *,
        prev_frame: np.ndarray | None,
        camera_kind: CameraKind,
        tcp_delta: tuple[float, float] | None,
        roi_hint: tuple[int, int, int, int] | None,
    ) -> TransportPacket:
        if self.transport is None:
            raise ValueError("encode_fn must be provided when PreEncodeCache.transport is None")
        return self.transport.encode_observation(
            cam=cam,
            image=prepared,
            camera_kind=camera_kind,
            tcp_delta=tcp_delta,
            roi_hint=roi_hint,
            prev_frame=prev_frame,
        )

    @staticmethod
    def _should_commit_packet(packet: TransportPacket) -> bool:
        return packet.mode_decision != "skip" and len(packet.views) > 0

    def commit_delivered(
        self,
        cam: str,
        image: np.ndarray,
        *,
        packet: TransportPacket | None = None,
        step_id: int | str | None = None,
    ) -> bool:
        """Record an independent delivered reference snapshot (patch-only on `delta_roi`)."""
        if packet is not None and not self._should_commit_packet(packet):
            return False
        prepared = self._prepare_image(image)
        with self._lock:
            seq = self._next_seq
            self._next_seq += 1
            return self._commit_reference_locked(
                cam,
                prepared,
                packet=packet,
                commit_seq=seq,
                step_id=step_id,
            )

    def _lookup_or_encode(
        self,
        cam: str,
        image: np.ndarray,
        encode_fn: Callable[[], TransportPacket] | None,
        *,
        camera_kind: CameraKind,
        tcp_delta: tuple[float, float] | None,
        roi_hint: tuple[int, int, int, int] | None,
        prev_frame: np.ndarray | None,
        commit_history: bool,
        count_hit_miss: bool,
        count_preencode: bool,
        encode_sig: str | None = None,
        step_id: int | str | None = None,
    ) -> TransportPacket:
        prepared = self._prepare_image(image)
        prev_snap = self._prepare_image(prev_frame) if prev_frame is not None else None
        fhash = compute_frame_hash(prepared)
        bypass_cache = encode_fn is not None and encode_sig is None

        # Allocate ONE immutable request sequence number BEFORE retry loop (P1-18).
        with self._lock:
            req_seq = self._next_seq
            self._next_seq += 1

        for _attempt in range(2):
            with self._lock:
                gen_before = self._cam_generation_locked(cam)
                if _attempt > 0:
                    # P1-07: After an invalidation, discard any explicit stale prev_frame reference.
                    effective_prev = None
                else:
                    effective_prev = prev_snap if prev_snap is not None else self._prev_frames.get(str(cam))
                prev_hash = compute_frame_hash(effective_prev) if effective_prev is not None else None
                key: CacheKey | None = (
                    None
                    if bypass_cache
                    else self._make_key(
                        cam,
                        fhash,
                        prev_hash,
                        camera_kind=camera_kind,
                        tcp_delta=tcp_delta,
                        roi_hint=roi_hint,
                        encode_sig=encode_sig,
                    )
                )
                existing = self._entries.get(key) if key is not None else None
                if existing is not None:
                    self._entries.move_to_end(key)
                    if count_hit_miss:
                        self._hits += 1
                    if commit_history and self._should_commit_packet(existing):
                        self._commit_reference_locked(
                            cam,
                            prepared,
                            packet=existing,
                            commit_seq=req_seq,
                            step_id=step_id,
                        )
                    return _clone_packet(existing)
                if count_hit_miss and _attempt == 0:
                    self._misses += 1

            packet = (
                encode_fn()
                if encode_fn is not None
                else self._encode_with_transport(
                    cam,
                    prepared,
                    prev_frame=effective_prev,
                    camera_kind=camera_kind,
                    tcp_delta=tcp_delta,
                    roi_hint=roi_hint,
                )
            )
            should_commit = bool(commit_history and self._should_commit_packet(packet))
            with self._lock:
                if self._cam_generation_locked(cam) == gen_before:
                    self._store_locked(
                        cam,
                        key,
                        packet,
                        prepared,
                        commit_history=should_commit,
                        commit_seq=req_seq,
                        step_id=step_id,
                    )
                    if count_preencode:
                        self._preencodes += 1
                    return _clone_packet(packet)

            # Generation changed in flight due to invalidate().
            # Retry once on post-invalidation state for BOTH built-in and custom encoders (P2-04).
            if _attempt == 0:
                continue

            if encode_fn is not None:
                raise RuntimeError("PreEncodeCache invalidated repeatedly during custom encode_fn")

            if self.transport is not None:
                fresh_pkt = self.transport._make_keyframe_packet(
                    cam,
                    prepared,
                    telemetry={
                        "mode": self.transport.mode,
                        "camera_kind": camera_kind,
                        "tcp_delta": tcp_delta,
                        "invalidated_in_flight": True,
                    },
                    reason="invalidated_in_flight",
                )
                if count_preencode:
                    with self._lock:
                        self._preencodes += 1
                return _clone_packet(fresh_pkt)

            if count_preencode:
                with self._lock:
                    self._preencodes += 1
            stale_pkt = _clone_packet(packet)
            stale_pkt.telemetry["invalidated_in_flight"] = True
            return stale_pkt

        raise AssertionError("unreachable")  # pragma: no cover

    def preencode(
        self,
        cam: str,
        image: np.ndarray,
        encode_fn: Callable[[], TransportPacket] | None = None,
        *,
        step_id: int | str | None = None,
        camera_kind: CameraKind = "static",
        tcp_delta: tuple[float, float] | None = None,
        roi_hint: tuple[int, int, int, int] | None = None,
        prev_frame: np.ndarray | None = None,
        encode_sig: str | None = None,
    ) -> TransportPacket:
        """Speculatively pre-encode an observation without advancing ``_prev_frames``."""
        return self._lookup_or_encode(
            cam,
            image,
            encode_fn,
            camera_kind=camera_kind,
            tcp_delta=tcp_delta,
            roi_hint=roi_hint,
            prev_frame=prev_frame,
            commit_history=False,
            count_hit_miss=False,
            count_preencode=True,
            encode_sig=encode_sig,
            step_id=step_id,
        )

    def get_or_encode(
        self,
        cam: str,
        image: np.ndarray,
        encode_fn: Callable[[], TransportPacket] | None = None,
        *,
        step_id: int | str | None = None,
        camera_kind: CameraKind = "static",
        tcp_delta: tuple[float, float] | None = None,
        roi_hint: tuple[int, int, int, int] | None = None,
        prev_frame: np.ndarray | None = None,
        commit_history: bool = True,
        encode_sig: str | None = None,
    ) -> TransportPacket:
        """Return cached ``TransportPacket`` if context+frame match, else encode and cache."""
        return self._lookup_or_encode(
            cam,
            image,
            encode_fn,
            camera_kind=camera_kind,
            tcp_delta=tcp_delta,
            roi_hint=roi_hint,
            prev_frame=prev_frame,
            commit_history=commit_history,
            count_hit_miss=True,
            count_preencode=False,
            encode_sig=encode_sig,
            step_id=step_id,
        )

    def get_prev_frame(self, cam: str) -> np.ndarray | None:
        with self._lock:
            arr = self._prev_frames.get(str(cam))
            return arr.copy() if arr is not None else None

    def invalidate(self, cam: str | None = None) -> int:
        """Invalidate cached entries for ``cam`` (or all cameras when ``cam is None``)."""
        with self._lock:
            if cam is None:
                removed = len(self._entries)
                self._entries.clear()
                self._prev_frames.clear()
                self._global_gen += 1
                for k_cam in list(self._cam_gen):
                    self._cam_gen[k_cam] += 1
                self._invalidations += removed
                return removed

            cam_s = str(cam)
            self._cam_gen[cam_s] = self._cam_gen.get(cam_s, 0) + 1
            keys = [k for k in self._entries if k[0] == cam_s]
            for k in keys:
                self._entries.pop(k, None)
            self._prev_frames.pop(cam_s, None)
            self._invalidations += len(keys)
            return len(keys)

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "hits": self._hits,
                "misses": self._misses,
                "preencodes": self._preencodes,
                "invalidations": self._invalidations,
                "evictions": self._evictions,
                "stale_commits_rejected": self._stale_commits_rejected,
                "last_committed_steps": dict(self._last_committed_step),
                "entries": len(self._entries),
                "hit_rate": round(self._hits / total, 4) if total > 0 else 0.0,
            }

    def reset_telemetry(self) -> None:
        with self._lock:
            self._hits = 0
            self._misses = 0
            self._preencodes = 0
            self._invalidations = 0
            self._evictions = 0
            self._stale_commits_rejected = 0


def _chat_completions_url(api_base: str) -> str:
    base = str(api_base or "").strip().rstrip("/")
    if not base:
        return ""
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _hash_jsonable(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8", "replace")
    return hashlib.blake2b(raw, digest_size=16).hexdigest()


class AsyncVisionWarmupManager:
    """Bounded async vLLM ViT & KV-prefix warmup dispatcher (non-blocking, fail-safe)."""

    def __init__(
        self,
        *,
        api_base: str = "",
        model: str = "",
        enabled: bool = True,
        max_workers: int = 2,
        timeout_s: float = 1.5,
        max_dedup_keys: int = 512,
        abort_check_fn: Callable[[], bool] | None = None,
        http_post_fn: Callable[[str, dict[str, Any], float], Any] | None = None,
    ) -> None:
        self.api_base = str(api_base or "").strip()
        self.model = str(model or "").strip()
        self.enabled = bool(enabled)
        self.timeout_s = max(0.05, float(timeout_s))
        self.max_dedup_keys = max(16, int(max_dedup_keys))
        self._abort_check_fn = abort_check_fn
        self._http_post_fn = http_post_fn
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        workers = max(1, min(4, int(max_workers)))
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="flashcua-warmup")
        self._lock = threading.Lock()
        self._closed = False
        self._dedup: OrderedDict[tuple[str, str, str], float] = OrderedDict()

        self._warmup_submitted = 0
        self._warmup_completed = 0
        self._warmup_dedup_hits = 0
        self._warmup_errors = 0
        self._warmup_wall_ms = 0.0
        self._warmup_timeout_skipped = 0

    def _should_abort(self) -> bool:
        if not self.enabled or self._closed:
            return True
        if self._abort_check_fn is not None:
            try:
                return bool(self._abort_check_fn())
            except Exception:
                return False
        return False

    def _post_json(self, url: str, body: dict[str, Any], timeout_s: float) -> Any:
        if self._http_post_fn is not None:
            return self._http_post_fn(url, body, timeout_s)
        req = urllib.request.Request(
            url,
            data=json.dumps(body, separators=(",", ":")).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=timeout_s) as resp:
            status = getattr(resp, "status", 200)
            if int(status) >= 400:
                raise RuntimeError(f"HTTP {status}")
            resp.read(256)
            return status

    def _submit_warmup(
        self,
        *,
        kind: str,
        dedup_hash: str,
        prefix_sig: str,
        url: str,
        body: dict[str, Any],
        timeout_s: float,
    ) -> Future[Any] | None:
        if self._should_abort() or not url:
            return None
        dedup_key = (kind, dedup_hash, prefix_sig)
        with self._lock:
            if self._closed:
                return None
            if dedup_key in self._dedup:
                self._dedup.move_to_end(dedup_key)
                self._warmup_dedup_hits += 1
                return None
            self._dedup[dedup_key] = time.monotonic()
            while len(self._dedup) > self.max_dedup_keys:
                self._dedup.popitem(last=False)
            self._warmup_submitted += 1

        eff_timeout = max(0.05, float(timeout_s))
        deadline = time.monotonic() + eff_timeout

        def _worker() -> bool:
            if self._should_abort():
                return False
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                with self._lock:
                    self._warmup_timeout_skipped += 1
                return False
            t0 = time.monotonic()
            try:
                self._post_json(url, body, min(eff_timeout, max(0.05, rem)))
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                with self._lock:
                    self._warmup_completed += 1
                    self._warmup_wall_ms += elapsed_ms
                return True
            except (TimeoutError, urllib.error.URLError) as exc:
                reason = getattr(exc, "reason", None)
                is_timeout = isinstance(exc, TimeoutError) or isinstance(reason, TimeoutError) or "timed out" in str(exc).lower()
                with self._lock:
                    if is_timeout:
                        self._warmup_timeout_skipped += 1
                    else:
                        self._warmup_errors += 1
                return False
            except Exception:
                with self._lock:
                    self._warmup_errors += 1
                return False

        try:
            return self._executor.submit(_worker)
        except Exception:
            with self._lock:
                self._warmup_errors += 1
            return None

    def schedule_image_warmup(
        self,
        api_base: str | None = None,
        model: str | None = None,
        image_b64_urls_by_cam: Mapping[str, str | Sequence[str]] | None = None,
        *,
        cam: str | None = None,
        image: np.ndarray | None = None,
        data_url: str | None = None,
        frame_hash: str | None = None,
        messages: Sequence[Mapping[str, Any]] | None = None,
        payload: Mapping[str, Any] | None = None,
        cache_key: str | None = None,
        timeout_s: float | None = None,
        quality: int = 80,
    ) -> Future[Any] | None:
        """Schedule non-blocking ViT/KV warmup for newly captured frame(s)."""
        eff_url = _chat_completions_url(api_base or self.api_base)
        eff_model = str(model or self.model or "").strip()
        if self._should_abort() or not eff_url:
            return None

        urls_map: dict[str, list[str]] = {}
        if image_b64_urls_by_cam:
            for cname, raw_u in image_b64_urls_by_cam.items():
                if isinstance(raw_u, str) and raw_u:
                    urls_map[str(cname)] = [raw_u]
                elif isinstance(raw_u, Sequence) and not isinstance(raw_u, (bytes, str)):
                    ulist = [str(u) for u in raw_u if isinstance(u, str) and u]
                    if ulist:
                        urls_map[str(cname)] = ulist
        elif data_url:
            urls_map[str(cam or "cam")] = [str(data_url)]
        elif image is not None:
            rgb = _ensure_rgb_uint8(image)
            frame_hash = frame_hash or compute_frame_hash(rgb)
            jpeg = _encode_jpeg(rgb, quality=quality)
            b64_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
            urls_map[str(cam or "cam")] = [b64_url]

        if payload is not None:
            body = copy.deepcopy(dict(payload))
            body["max_tokens"] = 1
            body["temperature"] = 0.0
            body["stream"] = False
            if eff_model and not body.get("model"):
                body["model"] = eff_model
            prefix_sig = str(cache_key or _hash_jsonable(body.get("messages", [])))
            img_sig = str(frame_hash or _hash_jsonable(urls_map or body.get("messages", [])))
        else:
            if not urls_map:
                return None
            eff_msgs: list[dict[str, Any]] = [copy.deepcopy(dict(m)) for m in (messages or ())]
            prefix_sig = str(cache_key or _hash_jsonable(eff_msgs))
            content_parts: list[dict[str, Any]] = []
            for cname in sorted(urls_map):
                for u in urls_map[cname]:
                    content_parts.append({"type": "image_url", "image_url": {"url": u}})
            eff_msgs.append({"role": "user", "content": content_parts})
            body = {
                "model": eff_model,
                "messages": eff_msgs,
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": False,
            }
            img_sig = str(frame_hash or _hash_jsonable(urls_map))

        return self._submit_warmup(
            kind="image",
            dedup_hash=img_sig,
            prefix_sig=prefix_sig,
            url=eff_url,
            body=body,
            timeout_s=self.timeout_s if timeout_s is None else timeout_s,
        )

    def schedule_prefix_warmup(
        self,
        api_base: str | None = None,
        model: str | None = None,
        messages: Sequence[Mapping[str, Any]] | None = None,
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        payload: Mapping[str, Any] | None = None,
        cache_key: str | None = None,
        timeout_s: float | None = None,
    ) -> Future[Any] | None:
        """Schedule non-blocking KV-prefix warmup immediately after context compaction."""
        eff_url = _chat_completions_url(api_base or self.api_base)
        eff_model = str(model or self.model or "").strip()
        if self._should_abort() or not eff_url:
            return None

        if payload is not None:
            body = copy.deepcopy(dict(payload))
            body["max_tokens"] = 1
            body["temperature"] = 0.0
            body["stream"] = False
            if eff_model and not body.get("model"):
                body["model"] = eff_model
        else:
            if not messages:
                return None
            body = {
                "model": eff_model,
                "messages": [copy.deepcopy(dict(m)) for m in messages],
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": False,
            }
            if tools is not None:
                body["tools"] = list(tools)

        prefix_sig = str(cache_key or _hash_jsonable({"messages": body.get("messages"), "tools": body.get("tools")}))
        return self._submit_warmup(
            kind="prefix",
            dedup_hash=prefix_sig,
            prefix_sig=prefix_sig,
            url=eff_url,
            body=body,
            timeout_s=self.timeout_s if timeout_s is None else timeout_s,
        )

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {
                "warmup_submitted": self._warmup_submitted,
                "warmup_completed": self._warmup_completed,
                "warmup_dedup_hits": self._warmup_dedup_hits,
                "warmup_errors": self._warmup_errors,
                "warmup_wall_ms": round(self._warmup_wall_ms, 2),
                "warmup_timeout_skipped": self._warmup_timeout_skipped,
            }

    def stats(self) -> dict[str, Any]:
        return self.telemetry()

    def shutdown(self, *, wait: bool = False) -> None:
        with self._lock:
            self._closed = True
        try:
            self._executor.shutdown(wait=wait, cancel_futures=not wait)
        except TypeError:
            self._executor.shutdown(wait=wait)

    def close(self, *, wait: bool = False) -> None:
        self.shutdown(wait=wait)
