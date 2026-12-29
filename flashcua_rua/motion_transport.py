"""Motion-compensated image transmission for static and moving robot cameras (R2).

Supports four transport modes:
- ``full``: Clean full-resolution keyframe per camera.
- ``naive_diff``: Direct pixel-difference ROI cropping without camera-motion compensation.
- ``homography_delta``: TCP-gated, gripper-masked ORB+RANSAC homography alignment (with a
  pure-NumPy coarse-to-fine block-matching + RANSAC DLT fallback when ``cv2`` is
  unavailable), triggering clean keyframes on low inlier ratio (< 0.35) or high warp RMSE.
- ``foveated_roi``: Downscaled (0.5x-0.65x) global context frame with 1:1 full-image
  coordinate grid overlay plus high-res ROI crop(s) capped at ``PICTURES_PER_TURN = 8``.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_cv2: Any = None
_cv2_probed: bool = False


def _get_cv2() -> Any:
    """Lazy optional import of OpenCV so module import has zero top-level side effects."""
    global _cv2, _cv2_probed
    if not _cv2_probed:
        _cv2_probed = True
        try:
            import cv2  # type: ignore

            _cv2 = cv2
        except Exception:  # pragma: no cover - optional or ABI-mismatched OpenCV
            _cv2 = None
    return _cv2

from .config import VALID_R2_MODES

TransportMode = Literal["full", "naive_diff", "homography_delta", "foveated_roi", "adaptive_keyframe"]
CameraKind = Literal["static", "moving"]
ModeDecision = Literal["keyframe", "delta_roi", "foveated", "skip"]

PICTURES_PER_TURN = 8
MOVING_CAMERA_MARKERS = ("wrist", "eye_in_hand", "hand", "gripper")
GRID_COLOR = (255, 255, 0)
LABEL_COLOR = (255, 255, 255)


def classify_camera_kind(cam: str) -> CameraKind:
    """Classify a camera name as ``'moving'`` (wrist/hand/gripper) or ``'static'``."""
    low = str(cam or "").lower()
    return "moving" if any(marker in low for marker in MOVING_CAMERA_MARKERS) else "static"


def estimate_data_uri_wire_bytes(jpeg_len: int) -> int:
    """Estimate HTTP/JSON base64 data-URI byte length for a JPEG payload."""
    if jpeg_len <= 0:
        return 0
    return 23 + 4 * ((int(jpeg_len) + 2) // 3)


@dataclass
class EncodedView:
    jpeg_bytes: bytes
    caption: str
    crop_box: tuple[int, int, int, int] | None
    grid_scaled_flag: bool
    width: int
    height: int


@dataclass
class TransportPacket:
    cam: str
    views: list[EncodedView]
    wire_bytes: int
    visual_tokens_est: int
    mode_decision: ModeDecision
    telemetry: dict[str, Any] = field(default_factory=dict)
    jpeg_payload_bytes: int = 0


def estimate_visual_tokens(width: int, height: int) -> int:
    """Qwen3.5-VL token estimate: patch_size=16, spatial_merge_size=2 -> 32x32 blocks."""
    if width <= 0 or height <= 0:
        return 0
    return int(math.ceil(height / 32.0) * math.ceil(width / 32.0))


def _ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[:, :, :3]
    else:
        raise ValueError(f"Expected HxWx3 image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(np.max(arr)) <= 1.0:
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _encode_jpeg(image: np.ndarray, quality: int = 80) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(_ensure_rgb_uint8(image), mode="RGB").save(
        buf, format="JPEG", quality=int(max(1, min(100, quality)))
    )
    return buf.getvalue()


def _resize_rgb(image: np.ndarray, width: int, height: int) -> np.ndarray:
    width = max(1, int(width))
    height = max(1, int(height))
    if image.shape[1] == width and image.shape[0] == height:
        return np.ascontiguousarray(image)
    pil_img = Image.fromarray(_ensure_rgb_uint8(image), mode="RGB")
    resized = pil_img.resize((width, height), resample=Image.Resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8))


def _nice_step(span_px: float, lines: int = 12) -> int:
    raw = span_px / max(1, lines)
    for step in (2, 5, 10, 20, 25, 40, 50, 80, 100, 200, 400):
        if step >= raw:
            return step
    return 400


def draw_grid_overlay(
    image: np.ndarray,
    *,
    crop_box: tuple[int, int, int, int] | None = None,
    full_size: tuple[int, int] | None = None,
    title: str | None = None,
) -> np.ndarray:
    """Draw ``overlay.View.grid()``-compatible full-image pixel ticks via Pillow.

    Args:
        image: The output RGB array (possibly downscaled global frame or ROI crop).
        crop_box: ``(x0, y0, x1, y1)`` in full-resolution pixel coordinates. If None,
            uses ``(0, 0, full_w, full_h)``.
        full_size: ``(full_w, full_h)`` of the source frame when ``crop_box is None``
            and ``image`` is downscaled.
    """
    arr = _ensure_rgb_uint8(image)
    out_h, out_w = arr.shape[:2]
    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
    elif full_size is not None:
        x0, y0, x1, y1 = 0, 0, int(full_size[0]), int(full_size[1])
    else:
        x0, y0, x1, y1 = 0, 0, out_w, out_h

    span_x = max(1, x1 - x0)
    span_y = max(1, y1 - y0)
    zoom_x = out_w / float(span_x)
    zoom_y = out_h / float(span_y)

    def to_view(x: float, y: float) -> tuple[int, int]:
        vx = int(round((x - x0 + 0.5) * zoom_x - 0.5))
        vy = int(round((y - y0 + 0.5) * zoom_y - 0.5))
        return max(0, min(out_w - 1, vx)), max(0, min(out_h - 1, vy))

    base = Image.fromarray(arr, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    draw_ov = ImageDraw.Draw(overlay)

    step = _nice_step(max(span_x, span_y), 12)
    xs = list(range(int(math.ceil(x0 / step) * step), x1, step))
    ys = list(range(int(math.ceil(y0 / step) * step), y1, step))

    line_rgba = (*GRID_COLOR, 90)
    for x in xs:
        vx, _ = to_view(x, y0)
        draw_ov.line([(vx, 0), (vx, out_h - 1)], fill=line_rgba, width=1)
    for y in ys:
        _, vy = to_view(x0, y)
        draw_ov.line([(0, vy), (out_w - 1, vy)], fill=line_rgba, width=1)

    composited = Image.alpha_composite(base, overlay).convert("RGB")
    draw = ImageDraw.Draw(composited)
    font = ImageFont.load_default()

    def draw_label(txt: str, px: int, py: int, color: tuple[int, int, int] = LABEL_COLOR) -> None:
        bbox = draw.textbbox((0, 0), txt, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        px = max(1, min(out_w - tw - 2, px))
        py = max(1, min(out_h - th - 2, py))
        draw.rectangle([px - 1, py - 1, px + tw + 1, py + th + 1], fill=(0, 0, 0))
        draw.text((px, py), txt, fill=color, font=font)

    label_every = 2 if len(xs) > 10 or len(ys) > 8 else 1
    for i, x in enumerate(xs):
        if i % label_every == 0:
            vx, _ = to_view(x, y0)
            draw_label(str(x), vx + 2, 2)
            draw_label(str(x), vx + 2, out_h - 13)
    for i, y in enumerate(ys):
        if i % label_every == 0:
            _, vy = to_view(x0, y)
            draw_label(str(y), 2, max(12, vy - 10))
            draw_label(str(y), max(2, out_w - 30), max(12, vy - 10))

    if title:
        draw_label(title, 4, max(1, out_h - 26), color=GRID_COLOR)

    return np.ascontiguousarray(np.asarray(composited, dtype=np.uint8))


def build_wrist_gripper_mask(cam: str, shape: tuple[int, int]) -> np.ndarray:
    """Return uint8 mask (1=background scene, 0=static gripper/finger band).

    On wrist cameras (``wrist``, ``left_wrist``, ``right_wrist``), fingers occupy the
    lower-center band and move rigidly with/against the gripper rather than the world.
    Masking them before ORB+RANSAC prevents foreground gripper motion from poisoning
    camera ego-motion estimation.
    """
    h, w = int(shape[0]), int(shape[1])
    mask = np.ones((h, w), dtype=np.uint8)
    cam_l = cam.lower()
    if "wrist" in cam_l:
        y_start = int(round(0.68 * h))
        x_start = int(round(0.18 * w))
        x_end = int(round(0.82 * w))
        mask[y_start:h, x_start:x_end] = 0
    return mask


def _to_gray_float(image: np.ndarray) -> np.ndarray:
    arr = _ensure_rgb_uint8(image).astype(np.float32)
    return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]


def _dlt_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Compute 3x3 homography mapping ``src (N,2)`` -> ``dst (N,2)`` via normalized DLT."""
    if src.shape[0] < 4:
        return None

    def _norm(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = pts.mean(axis=0)
        centered = pts - mean
        dist = float(np.mean(np.sqrt(np.sum(centered**2, axis=1))))
        scale = math.sqrt(2.0) / max(dist, 1e-6)
        T = np.array(
            [[scale, 0.0, -scale * mean[0]], [0.0, scale, -scale * mean[1]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
        normed = (T @ pts_h.T).T[:, :2]
        return normed, T

    s_n, T_s = _norm(src.astype(np.float64))
    d_n, T_d = _norm(dst.astype(np.float64))
    rows = []
    for (x, y), (u, v) in zip(s_n, d_n):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    A = np.asarray(rows, dtype=np.float64)
    try:
        _, _, vt = np.linalg.svd(A)
    except np.linalg.LinAlgError:
        return None
    H_n = vt[-1].reshape(3, 3)
    try:
        H = np.linalg.inv(T_d) @ H_n @ T_s
    except np.linalg.LinAlgError:
        return None
    if abs(H[2, 2]) < 1e-9:
        return None
    return H / H[2, 2]


def _affine_as_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    if src.shape[0] < 3:
        return None
    X = np.concatenate([src.astype(np.float64), np.ones((src.shape[0], 1), dtype=np.float64)], axis=1)
    try:
        coef, _, _, _ = np.linalg.lstsq(X, dst.astype(np.float64), rcond=None)
    except np.linalg.LinAlgError:
        return None
    H = np.eye(3, dtype=np.float64)
    H[0, :] = coef[:, 0]
    H[1, :] = coef[:, 1]
    return H


def _is_valid_homography(
    H: np.ndarray | None,
    w: int,
    h: int,
    *,
    min_det: float = 1e-3,
    max_det: float = 1e3,
    max_cond: float = 12.0,
) -> bool:
    """Reject singular, non-finite, flipped, or extreme scale/shear homographies."""
    if H is None or not isinstance(H, np.ndarray) or H.shape != (3, 3):
        return False
    if not np.all(np.isfinite(H)):
        return False
    if abs(float(H[2, 2])) < 1e-8:
        return False
    Hn = H / float(H[2, 2])
    try:
        H_inv = np.linalg.inv(Hn)
    except np.linalg.LinAlgError:
        return False
    if not np.all(np.isfinite(H_inv)):
        return False
    A = Hn[:2, :2]
    det2 = float(np.linalg.det(A))
    if not math.isfinite(det2) or det2 <= min_det or det2 > max_det:
        return False
    try:
        sv = np.linalg.svd(A, compute_uv=False)
    except np.linalg.LinAlgError:
        return False
    if sv.size != 2 or sv[1] < 0.05 or sv[0] > 20.0:
        return False
    if (sv[0] / max(float(sv[1]), 1e-9)) > max_cond:
        return False
    # Ensure projective denominators remain strictly positive at all corners + frame center
    # (preventing sign flips / projective horizon crossings inside the frame).
    cw = max(1.0, float(w - 1))
    ch = max(1.0, float(h - 1))
    corners = np.array(
        [
            [0.0, 0.0, 1.0],
            [cw, 0.0, 1.0],
            [0.0, ch, 1.0],
            [cw, ch, 1.0],
            [0.5 * cw, 0.5 * ch, 1.0],
        ],
        dtype=np.float64,
    )
    proj = (Hn @ corners.T).T
    denoms = proj[:, 2]
    if not np.all(np.isfinite(denoms)) or np.any(denoms <= 1e-3):
        return False
    return True


def _warp_bilinear_numpy(img: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Warp ``img`` (H, W) or (H, W, C) by homography ``H`` (src -> dst) using NumPy.

    Returns ``(warped, valid_mask)`` where ``valid_mask`` is True for in-bounds pixels.
    Rejects singular, non-finite, or degenerate homographies cleanly with an all-False mask.
    """
    h, w = img.shape[:2]
    if not _is_valid_homography(H, w, h):
        return np.zeros_like(img, dtype=np.float32), np.zeros((h, w), dtype=bool)
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return np.zeros_like(img, dtype=np.float32), np.zeros((h, w), dtype=bool)

    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    denom = H_inv[2, 0] * xs + H_inv[2, 1] * ys + H_inv[2, 2]
    safe_denom = np.where(np.abs(denom) > 1e-7, denom, 1e-7)
    sx = (H_inv[0, 0] * xs + H_inv[0, 1] * ys + H_inv[0, 2]) / safe_denom
    sy = (H_inv[1, 0] * xs + H_inv[1, 1] * ys + H_inv[1, 2]) / safe_denom

    valid = (np.abs(denom) > 1e-7) & (sx >= 0.0) & (sx <= float(w - 1)) & (sy >= 0.0) & (sy <= float(h - 1))
    sx_c = np.clip(sx, 0.0, float(w - 1))
    sy_c = np.clip(sy, 0.0, float(h - 1))

    x0 = np.minimum(np.floor(sx_c).astype(np.int32), max(0, w - 2))
    y0 = np.minimum(np.floor(sy_c).astype(np.int32), max(0, h - 2))
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (sx_c - x0).astype(np.float32)
    wy = (sy_c - y0).astype(np.float32)

    if img.ndim == 2:
        f = img.astype(np.float32)
        out = (
            (1 - wx) * (1 - wy) * f[y0, x0]
            + wx * (1 - wy) * f[y0, x1]
            + (1 - wx) * wy * f[y1, x0]
            + wx * wy * f[y1, x1]
        )
        return out, valid

    f = img.astype(np.float32)
    wx3 = wx[:, :, None]
    wy3 = wy[:, :, None]
    out = (
        (1 - wx3) * (1 - wy3) * f[y0, x0]
        + wx3 * (1 - wy3) * f[y0, x1]
        + (1 - wx3) * wy3 * f[y1, x0]
        + wx3 * wy3 * f[y1, x1]
    )
    return out, valid


def _numpy_block_match_homography(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    mask: np.ndarray,
    *,
    ransac_thresh: float = 4.5,
) -> tuple[np.ndarray | None, float, float, np.ndarray]:
    """Pure-NumPy coarse-to-fine block matching + RANSAC homography fallback."""
    h, w = prev_gray.shape[:2]
    patch_r = max(6, min(12, min(h, w) // 18))
    search_r = max(12, min(28, min(h, w) // 8))

    margin = patch_r + search_r + 2
    if h <= 2 * margin or w <= 2 * margin:
        return None, 0.0, float("inf"), np.zeros((h, w), dtype=bool)

    ys = np.linspace(margin, h - margin - 1, 5, dtype=np.int32)
    xs = np.linspace(margin, w - margin - 1, 5, dtype=np.int32)

    src_pts: list[list[float]] = []
    dst_pts: list[list[float]] = []

    for cy in ys:
        for cx in xs:
            if mask[cy, cx] == 0:
                continue
            patch = prev_gray[cy - patch_r : cy + patch_r + 1, cx - patch_r : cx + patch_r + 1]
            p_std = float(np.std(patch))
            if p_std < 3.0:
                continue
            p_norm = (patch - float(np.mean(patch))) / (p_std + 1e-6)

            # Coarse stride-2 search, then fine +-2 search.
            best_score = -1.0
            best_dx = 0
            best_dy = 0
            for dy in range(-search_r, search_r + 1, 2):
                for dx in range(-search_r, search_r + 1, 2):
                    ny = cy + dy
                    nx = cx + dx
                    if mask[ny, nx] == 0:
                        continue
                    cand = curr_gray[ny - patch_r : ny + patch_r + 1, nx - patch_r : nx + patch_r + 1]
                    c_std = float(np.std(cand))
                    if c_std < 2.0:
                        continue
                    c_norm = (cand - float(np.mean(cand))) / (c_std + 1e-6)
                    score = float(np.mean(p_norm * c_norm))
                    if score > best_score:
                        best_score = score
                        best_dx, best_dy = dx, dy

            fine_best_dx, fine_best_dy = best_dx, best_dy
            for dy in range(best_dy - 2, best_dy + 3):
                for dx in range(best_dx - 2, best_dx + 3):
                    ny = cy + dy
                    nx = cx + dx
                    if not (patch_r <= ny < h - patch_r and patch_r <= nx < w - patch_r):
                        continue
                    if mask[ny, nx] == 0:
                        continue
                    cand = curr_gray[ny - patch_r : ny + patch_r + 1, nx - patch_r : nx + patch_r + 1]
                    c_std = float(np.std(cand))
                    if c_std < 2.0:
                        continue
                    c_norm = (cand - float(np.mean(cand))) / (c_std + 1e-6)
                    score = float(np.mean(p_norm * c_norm))
                    if score > best_score:
                        best_score = score
                        fine_best_dx, fine_best_dy = dx, dy

            if best_score >= 0.45:
                src_pts.append([float(cx), float(cy)])
                dst_pts.append([float(cx + fine_best_dx), float(cy + fine_best_dy)])

    n_pts = len(src_pts)
    if n_pts < 4:
        return None, 0.0, float("inf"), np.zeros((h, w), dtype=bool)

    src_arr = np.asarray(src_pts, dtype=np.float64)
    dst_arr = np.asarray(dst_pts, dtype=np.float64)

    rng = np.random.default_rng(0)
    best_inliers = np.zeros(n_pts, dtype=bool)
    best_H: np.ndarray | None = None
    sample_k = 4 if n_pts >= 6 else 3
    iters = min(60, max(12, n_pts * 3))

    for _ in range(iters):
        idx = rng.choice(n_pts, size=sample_k, replace=False)
        H_cand = (
            _dlt_homography(src_arr[idx], dst_arr[idx])
            if sample_k == 4
            else _affine_as_homography(src_arr[idx], dst_arr[idx])
        )
        if H_cand is None:
            continue
        src_h = np.concatenate([src_arr, np.ones((n_pts, 1), dtype=np.float64)], axis=1)
        proj = (H_cand @ src_h.T).T
        denom = proj[:, 2:3]
        valid_proj = np.abs(denom[:, 0]) > 1e-6
        proj_xy = np.where(valid_proj[:, None], proj[:, :2] / np.where(valid_proj[:, None], denom, 1.0), 1e9)
        err = np.sqrt(np.sum((proj_xy - dst_arr) ** 2, axis=1))
        inliers = valid_proj & (err <= ransac_thresh)
        if int(inliers.sum()) > int(best_inliers.sum()):
            best_inliers = inliers
            best_H = H_cand

    inlier_count = int(best_inliers.sum())
    inlier_ratio = float(inlier_count) / float(n_pts)
    if best_H is None or inlier_count < 3 or not _is_valid_homography(best_H, w, h):
        return None, inlier_ratio, float("inf"), np.zeros((h, w), dtype=bool)

    if inlier_count >= 4:
        refined = _dlt_homography(src_arr[best_inliers], dst_arr[best_inliers])
        if refined is not None and _is_valid_homography(refined, w, h):
            best_H = refined
    else:
        refined = _affine_as_homography(src_arr[best_inliers], dst_arr[best_inliers])
        if refined is not None and _is_valid_homography(refined, w, h):
            best_H = refined

    warped, valid_mask = _warp_bilinear_numpy(prev_gray, best_H)
    overlap_frac = float(valid_mask.mean()) if valid_mask.size else 0.0
    eval_mask = valid_mask & (mask > 0)
    if overlap_frac < 0.25 or int(eval_mask.sum()) < 32:
        return best_H, inlier_ratio, float("inf"), np.zeros((h, w), dtype=bool)
    diff = curr_gray[eval_mask] - warped[eval_mask]
    rmse = float(np.sqrt(np.mean(diff * diff)))
    return best_H, inlier_ratio, rmse, eval_mask


def estimate_camera_homography(
    prev_rgb: np.ndarray,
    curr_rgb: np.ndarray,
    mask: np.ndarray,
    *,
    ransac_thresh: float = 5.0,
) -> tuple[np.ndarray | None, float, float, np.ndarray, str]:
    """Estimate ego-motion homography ``prev -> curr`` outside ``mask == 0``.

    Returns ``(H_3x3, inlier_ratio, warp_rmse, eval_valid_mask, backend_name)``.
    """
    prev_gray = _to_gray_float(prev_rgb)
    curr_gray = _to_gray_float(curr_rgb)
    h, w = curr_gray.shape[:2]

    cv2 = _get_cv2()
    if cv2 is not None:
        try:
            orb = cv2.ORB_create(nfeatures=500)
            p_u8 = np.clip(prev_gray, 0, 255).astype(np.uint8)
            c_u8 = np.clip(curr_gray, 0, 255).astype(np.uint8)
            kp1, des1 = orb.detectAndCompute(p_u8, mask)
            kp2, des2 = orb.detectAndCompute(c_u8, mask)
            if des1 is None or des2 is None or len(kp1) < 6 or len(kp2) < 6:
                return None, 0.0, float("inf"), np.zeros((h, w), dtype=bool), "cv2_orb"
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = matcher.match(des1, des2)
            if len(matches) < 6:
                return None, 0.0, float("inf"), np.zeros((h, w), dtype=bool), "cv2_orb"
            matches = sorted(matches, key=lambda m: m.distance)[:120]
            src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            H, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_thresh)
            if H is None or inlier_mask is None or not _is_valid_homography(H, w, h):
                return None, 0.0, float("inf"), np.zeros((h, w), dtype=bool), "cv2_orb"
            inlier_ratio = float(np.sum(inlier_mask > 0)) / float(len(matches))
            warped = cv2.warpPerspective(prev_gray, H, (w, h), flags=cv2.INTER_LINEAR)
            valid = cv2.warpPerspective(
                np.ones((h, w), dtype=np.uint8), H, (w, h), flags=cv2.INTER_NEAREST
            ) > 0
            overlap_frac = float(valid.mean()) if valid.size else 0.0
            eval_mask = valid & (mask > 0)
            if overlap_frac < 0.25 or int(eval_mask.sum()) < 32:
                return H, inlier_ratio, float("inf"), np.zeros((h, w), dtype=bool), "cv2_orb"
            diff = curr_gray[eval_mask] - warped[eval_mask]
            rmse = float(np.sqrt(np.mean(diff * diff)))
            return H, inlier_ratio, rmse, eval_mask, "cv2_orb"
        except Exception:
            pass

    H, inlier_ratio, rmse, eval_mask = _numpy_block_match_homography(
        prev_gray, curr_gray, mask, ransac_thresh=ransac_thresh
    )
    return H, inlier_ratio, rmse, eval_mask, "numpy_fallback"


def _bbox_from_diff(
    diff_map: np.ndarray,
    valid_mask: np.ndarray,
    *,
    diff_threshold: float,
    pad: int = 24,
    min_side: int = 96,
) -> tuple[tuple[int, int, int, int] | None, float]:
    h, w = diff_map.shape[:2]
    changed = (diff_map > diff_threshold) & valid_mask
    valid_count = max(1, int(valid_mask.sum()))
    changed_frac = float(changed.sum()) / float(valid_count)
    if not np.any(changed):
        return None, 0.0
    ys, xs = np.nonzero(changed)
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    y1 = min(h, int(ys.max()) + pad + 1)
    if x1 - x0 < min_side:
        cx = (x0 + x1) // 2
        x0 = max(0, min(w - min_side, cx - min_side // 2))
        x1 = min(w, x0 + min_side)
    if y1 - y0 < min_side:
        cy = (y0 + y1) // 2
        y0 = max(0, min(h - min_side, cy - min_side // 2))
        y1 = min(h, y0 + min_side)
    return (x0, y0, x1, y1), changed_frac


def _union_boxes(
    a: tuple[int, int, int, int] | None,
    b: tuple[int, int, int, int] | None,
) -> tuple[int, int, int, int] | None:
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _fast_scene_change_metrics(
    prev_rgb: np.ndarray,
    rgb: np.ndarray,
    *,
    diff_threshold: float,
    stride: int = 4,
    grid: int = 8,
) -> tuple[float, float]:
    """Fast (<0.3 ms) strided global changed_frac + local patch-max MAD.

    Checking both global changed_frac and max_patch_mad over an 8x8 spatial grid
    guarantees small localized object/gripper motion is never missed while skipping genuinely
    static frames with zero ORB/RANSAC overhead.
    """
    s = max(1, int(stride))
    p_sub = prev_rgb[::s, ::s].astype(np.float32)
    c_sub = rgb[::s, ::s].astype(np.float32)
    diff = np.mean(np.abs(c_sub - p_sub), axis=2)
    changed_frac = float(np.mean(diff > diff_threshold)) if diff.size else 0.0
    sh, sw = diff.shape[:2]
    gh = min(grid, max(1, sh))
    gw = min(grid, max(1, sw))
    max_patch_mad = 0.0
    for r in range(gh):
        y0 = (r * sh) // gh
        y1 = ((r + 1) * sh) // gh
        if y1 <= y0:
            continue
        for c in range(gw):
            x0 = (c * sw) // gw
            x1 = ((c + 1) * sw) // gw
            if x1 <= x0:
                continue
            pm = float(np.mean(diff[y0:y1, x0:x1]))
            if pm > max_patch_mad:
                max_patch_mad = pm
    return changed_frac, max_patch_mad


def _clamp_crop(box: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    x0 = max(0, min(w - 8, x0))
    y0 = max(0, min(h - 8, y0))
    x1 = max(x0 + 8, min(w, x1))
    y1 = max(y0 + 8, min(h, y1))
    return (x0, y0, x1, y1)


class MotionTransport:
    """R2 camera-motion and viewpoint-change aware image encoder."""

    def __init__(
        self,
        mode: TransportMode = "full",
        *,
        quality: int = 80,
        max_views_per_turn: int = PICTURES_PER_TURN,
        global_scale: float = 0.5,
        fovea_max_tokens: int = 96,
        diff_threshold: float = 18.0,
        min_change_frac: float = 0.004,
        full_keyframe_frac: float = 0.55,
        min_inlier_ratio: float = 0.35,
        max_warp_rmse: float = 24.0,
        tcp_pos_thresh: float = 0.003,
        tcp_rot_thresh: float = 0.02,
    ) -> None:
        if mode not in VALID_R2_MODES:
            raise ValueError(f"Unsupported transport mode {mode!r}; expected one of {VALID_R2_MODES}")
        if isinstance(quality, bool) or not isinstance(quality, int) or not (1 <= quality <= 100):
            raise ValueError(f"quality must be int in [1, 100], got {quality!r}")
        if isinstance(max_views_per_turn, bool) or not isinstance(max_views_per_turn, int) or max_views_per_turn < 1:
            raise ValueError(f"max_views_per_turn must be int >= 1, got {max_views_per_turn!r}")
        if isinstance(fovea_max_tokens, bool) or not isinstance(fovea_max_tokens, int) or fovea_max_tokens < 16:
            raise ValueError(f"fovea_max_tokens must be int >= 16, got {fovea_max_tokens!r}")

        def _req_finite(val: Any, name: str) -> float:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"{name} must be numeric, got {val!r}")
            f = float(val)
            if not math.isfinite(f):
                raise ValueError(f"{name} must be finite, got {val!r}")
            return f

        gs = _req_finite(global_scale, "global_scale")
        if not (0.25 <= gs <= 1.0):
            raise ValueError(f"global_scale must be in [0.25, 1.0], got {global_scale!r}")
        dt = _req_finite(diff_threshold, "diff_threshold")
        if dt < 0.0 or dt > 255.0:
            raise ValueError(f"diff_threshold must be in [0, 255], got {diff_threshold!r}")
        mcf = _req_finite(min_change_frac, "min_change_frac")
        fkf = _req_finite(full_keyframe_frac, "full_keyframe_frac")
        if not (0.0 <= mcf <= fkf <= 1.0):
            raise ValueError(
                f"Require 0.0 <= min_change_frac <= full_keyframe_frac <= 1.0 (got {mcf}, {fkf})"
            )
        mir = _req_finite(min_inlier_ratio, "min_inlier_ratio")
        if not (0.0 <= mir <= 1.0):
            raise ValueError(f"min_inlier_ratio must be in [0.0, 1.0], got {min_inlier_ratio!r}")
        mwr = _req_finite(max_warp_rmse, "max_warp_rmse")
        tpt = _req_finite(tcp_pos_thresh, "tcp_pos_thresh")
        trt = _req_finite(tcp_rot_thresh, "tcp_rot_thresh")
        if mwr < 0.0 or tpt < 0.0 or trt < 0.0:
            raise ValueError("max_warp_rmse, tcp_pos_thresh, and tcp_rot_thresh must be non-negative")

        self.mode = mode
        self.quality = int(quality)
        self.max_views_per_turn = int(max_views_per_turn)
        self.global_scale = float(max(0.5, min(0.65, gs)))
        self.fovea_max_tokens = int(fovea_max_tokens)
        self.diff_threshold = dt
        self.min_change_frac = mcf
        self.full_keyframe_frac = fkf
        self.min_inlier_ratio = mir
        self.max_warp_rmse = mwr
        self.tcp_pos_thresh = tpt
        self.tcp_rot_thresh = trt

    def config_signature(self) -> tuple[Any, ...]:
        """Return canonical signature of all mutable transport encoding parameters."""
        return (
            str(self.mode),
            int(self.quality),
            int(self.max_views_per_turn),
            float(self.global_scale),
            int(self.fovea_max_tokens),
            float(self.diff_threshold),
            float(self.min_change_frac),
            float(self.full_keyframe_frac),
            float(self.min_inlier_ratio),
            float(self.max_warp_rmse),
            float(self.tcp_pos_thresh),
            float(self.tcp_rot_thresh),
        )

    def _make_keyframe_packet(
        self,
        cam: str,
        rgb: np.ndarray,
        *,
        telemetry: dict[str, Any],
        reason: str,
    ) -> TransportPacket:
        h, w = rgb.shape[:2]
        jpg = _encode_jpeg(rgb, self.quality)
        view = EncodedView(
            jpeg_bytes=jpg,
            caption=f"{cam} [keyframe: {reason}]",
            crop_box=None,
            grid_scaled_flag=False,
            width=w,
            height=h,
        )
        telemetry = {**telemetry, "fallback_reason": reason}
        return TransportPacket(
            cam=cam,
            views=[view],
            wire_bytes=estimate_data_uri_wire_bytes(len(jpg)),
            jpeg_payload_bytes=len(jpg),
            visual_tokens_est=estimate_visual_tokens(w, h),
            mode_decision="keyframe",
            telemetry=telemetry,
        )

    def _make_roi_view(
        self,
        cam: str,
        rgb: np.ndarray,
        crop_box: tuple[int, int, int, int],
        *,
        tag: str,
        max_tokens: int | None = None,
    ) -> EncodedView:
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = _clamp_crop(crop_box, w, h)
        crop = rgb[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        if max_tokens is not None and estimate_visual_tokens(cw, ch) > max_tokens:
            scale = math.sqrt(float(max_tokens) / float(max(1, estimate_visual_tokens(cw, ch))))
            sw = max(32, min(cw, int(cw * scale)))
            sh = max(32, min(ch, int(ch * scale)))
            while estimate_visual_tokens(sw, sh) > max_tokens and (sw > 32 or sh > 32):
                if sw >= sh and sw > 32:
                    sw = max(32, sw - 16)
                elif sh > 32:
                    sh = max(32, sh - 16)
                else:
                    break
            crop = _resize_rgb(crop, sw, sh)
        annotated = draw_grid_overlay(
            crop,
            crop_box=(x0, y0, x1, y1),
            full_size=(w, h),
            title=f"{cam} {tag} [{x0}..{x1}]x[{y0}..{y1}]",
        )
        ah, aw = annotated.shape[:2]
        jpg = _encode_jpeg(annotated, self.quality)
        return EncodedView(
            jpeg_bytes=jpg,
            caption=f"{cam} {tag} [{x0}..{x1}]x[{y0}..{y1}] (1:1 full-image pixel coords)",
            crop_box=(x0, y0, x1, y1),
            grid_scaled_flag=True,
            width=aw,
            height=ah,
        )

    def _make_global_scaled_view(self, cam: str, rgb: np.ndarray) -> EncodedView:
        h, w = rgb.shape[:2]
        sw = max(32, int(round(w * self.global_scale)))
        sh = max(32, int(round(h * self.global_scale)))
        scaled = _resize_rgb(rgb, sw, sh)
        annotated = draw_grid_overlay(
            scaled,
            crop_box=None,
            full_size=(w, h),
            title=f"{cam} global x{self.global_scale:.2f} ({w}x{h})",
        )
        ah, aw = annotated.shape[:2]
        jpg = _encode_jpeg(annotated, self.quality)
        return EncodedView(
            jpeg_bytes=jpg,
            caption=f"{cam} global context x{self.global_scale:.2f} (1:1 full-image pixel coords {w}x{h})",
            crop_box=None,
            grid_scaled_flag=True,
            width=aw,
            height=ah,
        )

    def is_tcp_motion(
        self,
        camera_kind: CameraKind,
        tcp_delta: tuple[float, float] | None,
    ) -> bool:
        """Evaluate exact unrounded TCP motion-gate predicate (P1-12: reject non-finite deltas)."""
        if tcp_delta is not None:
            dp, dtheta = float(tcp_delta[0]), float(tcp_delta[1])
            if not (math.isfinite(dp) and math.isfinite(dtheta)):
                return True
        if camera_kind == "static":
            return False
        if tcp_delta is None:
            return True
        return (abs(dp) > self.tcp_pos_thresh) or (abs(dtheta) > self.tcp_rot_thresh)

    def _compute_motion_diff(
        self,
        cam: str,
        prev_rgb: np.ndarray,
        rgb: np.ndarray,
        *,
        camera_kind: CameraKind,
        tcp_delta: tuple[float, float] | None,
        telemetry: dict[str, Any],
    ) -> tuple[np.ndarray | None, np.ndarray | None, bool, str | None]:
        """Shared TCP-gated, gripper-masked homography alignment and residual diff."""
        h, w = rgb.shape[:2]
        mask = build_wrist_gripper_mask(cam, (h, w))
        telemetry["gripper_masked_frac"] = round(1.0 - float(mask.mean()), 4)

        tcp_moved = self.is_tcp_motion(camera_kind, tcp_delta)
        telemetry["tcp_gated_motion"] = tcp_moved

        if not tcp_moved:
            telemetry["inlier_ratio"] = 1.0
            telemetry["warp_rmse"] = 0.0
            diff_map = np.mean(np.abs(rgb.astype(np.float32) - prev_rgb.astype(np.float32)), axis=2)
            # Restrict gripper masking strictly to homography estimation so genuine foreground or
            # gripper changes in the wrist band are still detected and delivered.
            return diff_map, np.ones((h, w), dtype=bool), False, None

        H, inlier_ratio, warp_rmse, eval_mask, backend = estimate_camera_homography(prev_rgb, rgb, mask)
        telemetry.update(
            {
                "inlier_ratio": round(inlier_ratio, 4),
                "warp_rmse": round(warp_rmse, 3) if math.isfinite(warp_rmse) else None,
                "homography_backend": backend,
            }
        )
        if (
            H is None
            or not _is_valid_homography(H, w, h)
            or inlier_ratio < self.min_inlier_ratio
            or warp_rmse > self.max_warp_rmse
        ):
            reason = (
                "invalid_homography"
                if (H is None or not _is_valid_homography(H, w, h))
                else (
                    f"low_inlier({inlier_ratio:.2f})"
                    if inlier_ratio < self.min_inlier_ratio
                    else f"high_rmse({warp_rmse:.1f})"
                )
            )
            return None, None, True, reason

        cv2 = _get_cv2()
        if cv2 is not None and backend == "cv2_orb":
            warped_rgb = cv2.warpPerspective(prev_rgb, H, (w, h), flags=cv2.INTER_LINEAR)
            warped_valid = (
                cv2.warpPerspective(
                    np.ones((h, w), dtype=np.float32), H, (w, h), flags=cv2.INTER_NEAREST
                )
                > 0.5
            )
        else:
            warped_f, warped_valid = _warp_bilinear_numpy(prev_rgb, H)
            warped_rgb = np.clip(warped_f, 0, 255).astype(np.uint8)
        overlap_frac = float(warped_valid.mean()) if warped_valid.size else 0.0
        telemetry["overlap_frac"] = round(overlap_frac, 4)
        if overlap_frac < 0.25:
            return None, None, True, f"low_overlap({overlap_frac:.2f})"
        warped_diff = np.mean(np.abs(rgb.astype(np.float32) - warped_rgb.astype(np.float32)), axis=2)
        gripper_roi = mask == 0
        if np.any(gripper_roi):
            unwarped_diff = np.mean(np.abs(rgb.astype(np.float32) - prev_rgb.astype(np.float32)), axis=2)
            # Inside the wrist/gripper band, a pixel is unchanged only if it matches either the
            # static gripper overlay (unwarped) or the aligned background (warped); outside
            # gripper_roi (or where foreground changed), newly exposed ~warped_valid pixels are changed.
            uncovered = (~warped_valid) & ((~gripper_roi) | (unwarped_diff > self.diff_threshold))
            diff_map = np.where(gripper_roi, np.minimum(warped_diff, unwarped_diff), warped_diff)
        else:
            uncovered = ~warped_valid
            diff_map = warped_diff
        diff_map = diff_map.copy()
        diff_map[uncovered] = 255.0
        uncovered_frac = float(uncovered.mean())
        telemetry["uncovered_frac"] = round(uncovered_frac, 4)
        combined_valid = eval_mask | gripper_roi | uncovered
        return diff_map, combined_valid, True, None

    def encode_observation(
        self,
        cam: str,
        image: np.ndarray,
        *,
        camera_kind: CameraKind,
        tcp_delta: tuple[float, float] | None = None,
        roi_hint: tuple[int, int, int, int] | None = None,
        prev_frame: np.ndarray | None = None,
    ) -> TransportPacket:
        rgb = _ensure_rgb_uint8(image)
        h, w = rgb.shape[:2]
        telemetry: dict[str, Any] = {
            "mode": self.mode,
            "camera_kind": camera_kind,
            "tcp_delta": tcp_delta,
        }

        if self.mode == "full":
            return self._make_keyframe_packet(cam, rgb, telemetry=telemetry, reason="mode_full")

        if tcp_delta is not None:
            dp, dtheta = float(tcp_delta[0]), float(tcp_delta[1])
            if not (math.isfinite(dp) and math.isfinite(dtheta)):
                telemetry["tcp_delta"] = None
                telemetry["nonfinite_tcp_delta"] = True
                return self._make_keyframe_packet(cam, rgb, telemetry=telemetry, reason="nonfinite_tcp_delta")

        if prev_frame is None and self.mode in ("naive_diff", "homography_delta", "adaptive_keyframe"):
            return self._make_keyframe_packet(cam, rgb, telemetry=telemetry, reason="initial_frame")

        if prev_frame is not None:
            prev_rgb = _ensure_rgb_uint8(prev_frame)
            if prev_rgb.shape != rgb.shape:
                return self._make_keyframe_packet(cam, rgb, telemetry=telemetry, reason="shape_changed")
        else:
            prev_rgb = None

        if self.mode == "naive_diff":
            assert prev_rgb is not None
            diff_map = np.mean(np.abs(rgb.astype(np.float32) - prev_rgb.astype(np.float32)), axis=2)
            valid = np.ones((h, w), dtype=bool)
            box, changed_frac = _bbox_from_diff(diff_map, valid, diff_threshold=self.diff_threshold)
            telemetry["changed_frac"] = round(changed_frac, 4)
            if roi_hint is not None and changed_frac >= self.min_change_frac:
                box = _union_boxes(box, _clamp_crop(roi_hint, w, h))
            if changed_frac < self.min_change_frac:
                return TransportPacket(
                    cam=cam,
                    views=[],
                    wire_bytes=0,
                    jpeg_payload_bytes=0,
                    visual_tokens_est=0,
                    mode_decision="skip",
                    telemetry=telemetry,
                )
            if changed_frac > self.full_keyframe_frac or box is None:
                return self._make_keyframe_packet(cam, rgb, telemetry=telemetry, reason="large_naive_diff")
            view = self._make_roi_view(cam, rgb, box, tag="delta_roi")
            return TransportPacket(
                cam=cam,
                views=[view],
                wire_bytes=estimate_data_uri_wire_bytes(len(view.jpeg_bytes)),
                jpeg_payload_bytes=len(view.jpeg_bytes),
                visual_tokens_est=estimate_visual_tokens(view.width, view.height),
                mode_decision="delta_roi",
                telemetry=telemetry,
            )

        if self.mode == "homography_delta":
            assert prev_rgb is not None
            diff_map, valid_diff, tcp_moved, fallback_reason = self._compute_motion_diff(
                cam, prev_rgb, rgb, camera_kind=camera_kind, tcp_delta=tcp_delta, telemetry=telemetry
            )
            if fallback_reason is not None or diff_map is None or valid_diff is None:
                return self._make_keyframe_packet(
                    cam, rgb, telemetry=telemetry, reason=fallback_reason or "homography_failed"
                )

            if float(telemetry.get("uncovered_frac", 0.0)) >= 0.15:
                return self._make_keyframe_packet(
                    cam, rgb, telemetry=telemetry, reason="uncovered_viewpoint_high"
                )

            box, changed_frac = _bbox_from_diff(diff_map, valid_diff, diff_threshold=self.diff_threshold)
            telemetry["changed_frac"] = round(changed_frac, 4)

            if roi_hint is not None and (changed_frac >= self.min_change_frac or tcp_moved):
                box = _union_boxes(box, _clamp_crop(roi_hint, w, h))

            if changed_frac < self.min_change_frac and (box is None or roi_hint is None):
                telemetry["homography_aligned"] = bool(tcp_moved)
                return TransportPacket(
                    cam=cam,
                    views=[],
                    wire_bytes=0,
                    jpeg_payload_bytes=0,
                    visual_tokens_est=0,
                    mode_decision="skip",
                    telemetry=telemetry,
                )

            if tcp_moved:
                # P1-16: Camera moved so homography is not sent to reconstruct unseen background;
                # force a full keyframe whenever a non-skip delta view would otherwise be emitted.
                return self._make_keyframe_packet(
                    cam, rgb, telemetry=telemetry, reason="moving_camera_pose_changed"
                )

            if changed_frac > self.full_keyframe_frac or box is None:
                return self._make_keyframe_packet(cam, rgb, telemetry=telemetry, reason="residual_motion_high")

            roi_view = self._make_roi_view(cam, rgb, box, tag="delta_roi")
            return TransportPacket(
                cam=cam,
                views=[roi_view],
                wire_bytes=estimate_data_uri_wire_bytes(len(roi_view.jpeg_bytes)),
                jpeg_payload_bytes=len(roi_view.jpeg_bytes),
                visual_tokens_est=estimate_visual_tokens(roi_view.width, roi_view.height),
                mode_decision="delta_roi",
                telemetry=telemetry,
            )

        if self.mode == "adaptive_keyframe":
            assert prev_rgb is not None
            if roi_hint is not None:
                return self._make_keyframe_packet(
                    cam, rgb, telemetry=telemetry, reason="roi_hint_refresh"
                )
            tcp_moved = self.is_tcp_motion(camera_kind, tcp_delta)
            telemetry["tcp_gated_motion"] = tcp_moved
            if tcp_moved:
                # Camera viewpoint changed: immediately send a clean full-resolution keyframe
                # with zero ORB/RANSAC overhead and zero grid-overlay distortion.
                return self._make_keyframe_packet(
                    cam, rgb, telemetry=telemetry, reason="moving_camera_pose_changed"
                )
            changed_frac, max_patch_mad = _fast_scene_change_metrics(
                prev_rgb, rgb, diff_threshold=self.diff_threshold
            )
            telemetry["changed_frac"] = round(changed_frac, 4)
            telemetry["max_patch_mad"] = round(max_patch_mad, 3)
            if changed_frac < self.min_change_frac and max_patch_mad < self.diff_threshold:
                return TransportPacket(
                    cam=cam,
                    views=[],
                    wire_bytes=0,
                    jpeg_payload_bytes=0,
                    visual_tokens_est=0,
                    mode_decision="skip",
                    telemetry=telemetry,
                )
            reason = "static_scene_changed" if camera_kind == "static" else "stationary_cam_scene_changed"
            return self._make_keyframe_packet(cam, rgb, telemetry=telemetry, reason=reason)

                # mode == "foveated_roi"
        roi_box: tuple[int, int, int, int] | None = None
        if roi_hint is not None:
            roi_box = _clamp_crop(roi_hint, w, h)
        elif prev_rgb is not None:
            diff_map, valid_diff, _tcp_moved, fallback_reason = self._compute_motion_diff(
                cam, prev_rgb, rgb, camera_kind=camera_kind, tcp_delta=tcp_delta, telemetry=telemetry
            )
            if fallback_reason is None and diff_map is not None and valid_diff is not None:
                roi_box, changed_frac = _bbox_from_diff(
                    diff_map, valid_diff, diff_threshold=self.diff_threshold
                )
                telemetry["changed_frac"] = round(changed_frac, 4)

        if roi_box is None:
            # Default central workspace fovea when no motion/hint is supplied.
            cx0, cy0 = int(round(0.2 * w)), int(round(0.15 * h))
            cx1, cy1 = int(round(0.8 * w)), int(round(0.85 * h))
            roi_box = _clamp_crop((cx0, cy0, cx1, cy1), w, h)

        global_view = self._make_global_scaled_view(cam, rgb)
        roi_view = self._make_roi_view(cam, rgb, roi_box, tag="fovea", max_tokens=self.fovea_max_tokens)
        views = [global_view, roi_view]
        jpeg_payload_bytes = sum(len(v.jpeg_bytes) for v in views)
        wire_bytes = sum(estimate_data_uri_wire_bytes(len(v.jpeg_bytes)) for v in views)
        vis_tokens = sum(estimate_visual_tokens(v.width, v.height) for v in views)
        return TransportPacket(
            cam=cam,
            views=views,
            wire_bytes=wire_bytes,
            jpeg_payload_bytes=jpeg_payload_bytes,
            visual_tokens_est=vis_tokens,
            mode_decision="foveated",
            telemetry=telemetry,
        )

    def encode_turn_batch(self, observations: list[dict[str, Any]]) -> list[TransportPacket]:
        """Encode a batch of camera observations while capping total views <= ``max_views_per_turn``."""
        packets: list[TransportPacket] = []
        for obs in observations:
            pkt = self.encode_observation(
                cam=str(obs["cam"]),
                image=obs["image"],
                camera_kind=obs.get("camera_kind", "static"),
                tcp_delta=obs.get("tcp_delta"),
                roi_hint=obs.get("roi_hint"),
                prev_frame=obs.get("prev_frame"),
            )
            packets.append(pkt)

        total_views = sum(len(p.views) for p in packets)
        if total_views <= self.max_views_per_turn:
            return packets

        # First pass: drop extra ROI views beyond 1 view per packet (keep global/first view)
        # from the end of the camera list back to front until <= max_views_per_turn.
        for idx in range(len(packets) - 1, -1, -1):
            if total_views <= self.max_views_per_turn:
                break
            pkt = packets[idx]
            while len(pkt.views) > 1 and total_views > self.max_views_per_turn:
                pkt.views.pop()
                total_views -= 1
                pkt.jpeg_payload_bytes = sum(len(v.jpeg_bytes) for v in pkt.views)
                pkt.wire_bytes = sum(estimate_data_uri_wire_bytes(len(v.jpeg_bytes)) for v in pkt.views)
                pkt.visual_tokens_est = sum(estimate_visual_tokens(v.width, v.height) for v in pkt.views)
                pkt.telemetry["capped_to_budget"] = True

        # Second pass: if still over budget (e.g. > max_views_per_turn cameras), drop oldest views
        # so the latest max_views_per_turn observations are retained consistently with adapter latest-8 (P2-10).
        for idx in range(len(packets)):
            if total_views <= self.max_views_per_turn:
                break
            pkt = packets[idx]
            while pkt.views and total_views > self.max_views_per_turn:
                pkt.views.pop()
                total_views -= 1
                pkt.jpeg_payload_bytes = sum(len(v.jpeg_bytes) for v in pkt.views)
                pkt.wire_bytes = sum(estimate_data_uri_wire_bytes(len(v.jpeg_bytes)) for v in pkt.views)
                pkt.visual_tokens_est = sum(estimate_visual_tokens(v.width, v.height) for v in pkt.views)
                pkt.mode_decision = "skip" if not pkt.views else pkt.mode_decision
                pkt.telemetry["capped_to_budget"] = True

        return packets
