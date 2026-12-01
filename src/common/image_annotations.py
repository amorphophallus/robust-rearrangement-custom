from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.common.skills import SKILL_ORDER


GUIDANCE_POINT_COLOR_MAP = {
    "pick": (0, 255, 255),
    "screw": (0, 255, 255),
    "place": (255, 0, 0),
    "push": (255, 0, 0),
    "insert": (255, 0, 0),
}
DEFAULT_GUIDANCE_POINT_COLOR_RGB = (255, 0, 0)
GUIDANCE_POINT_ALPHA = 0.5
GUIDANCE_POINT_RADIUS_PX = 2
GRASP_COLOR_GROUP_A = {"pick", "screw"}
GRASP_COLOR_GROUP_B = {"place", "push", "insert"}

# Colors are written in the image channel order used by the existing OpenCV
# drawing path. Each rectangle edge gets a distinct color, and the two skill
# groups use separate high-contrast palettes.
GRASP_COLORED_PALETTE_A = {
    "main_a": (255, 0, 255),
    "main_b": (0, 255, 255),
    "side_a": (255, 255, 0),
    "side_b": (0, 255, 0),
}
GRASP_COLORED_PALETTE_B = {
    "main_a": (0, 165, 255),
    "main_b": (0, 0, 255),
    "side_a": (255, 0, 0),
    "side_b": (255, 0, 128),
}


def _to_numpy(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def resize_guidance_point_for_image(
    guidance_point_2d,
    *,
    image_key: str,
    source_image_size,
    image_shape,
):
    """Map a projected guidance point to the rendered image resolution.

    This is the shared transform used by simulator rollouts and offline
    real-robot videos. Wrist images are resized directly. Front images follow
    the simulator's resize-to-height then horizontal-center-crop path.
    ``source_image_size`` is ``(width, height)``.
    """
    if guidance_point_2d is None or source_image_size is None:
        return guidance_point_2d

    source_width, source_height = [int(v) for v in source_image_size]
    target_height, target_width = [int(v) for v in image_shape[:2]]
    if source_width == target_width and source_height == target_height:
        return guidance_point_2d

    uv = np.asarray(guidance_point_2d, dtype=np.float32)
    if image_key == "color_image1":
        sx = target_width / max(source_width, 1)
        sy = target_height / max(source_height, 1)
        uv = np.array([uv[0] * sx, uv[1] * sy], dtype=np.float32)
    elif image_key == "color_image2":
        aspect_ratio = source_width / max(source_height, 1)
        resized_width = int(target_height * aspect_ratio)
        crop_size = max(0, (resized_width - target_width) // 2)
        sx = resized_width / max(source_width, 1)
        sy = target_height / max(source_height, 1)
        uv = np.array(
            [uv[0] * sx - crop_size, uv[1] * sy], dtype=np.float32
        )
    else:
        return guidance_point_2d

    if (
        uv[0] < 0
        or uv[0] >= target_width
        or uv[1] < 0
        or uv[1] >= target_height
    ):
        return None
    return uv.astype(np.float32)


def draw_guidance_point_on_image(
    image: np.ndarray,
    guidance_point_2d,
    skill: Optional[str] = None,
    use_skill_color: bool = False,
) -> np.ndarray:
    if guidance_point_2d is None:
        return image

    uv = _to_numpy(guidance_point_2d).astype(np.int32)
    annotated = image.copy()
    if use_skill_color and skill and skill in GUIDANCE_POINT_COLOR_MAP:
        point_color = GUIDANCE_POINT_COLOR_MAP[skill]
    else:
        point_color = DEFAULT_GUIDANCE_POINT_COLOR_RGB

    def _draw_point(frame: np.ndarray, center: tuple[int, int]) -> np.ndarray:
        overlay = frame.copy()
        cv2.circle(
            overlay,
            center,
            GUIDANCE_POINT_RADIUS_PX,
            point_color,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        return cv2.addWeighted(
            overlay,
            GUIDANCE_POINT_ALPHA,
            frame,
            1.0 - GUIDANCE_POINT_ALPHA,
            0.0,
        )

    if annotated.ndim == 4:
        if annotated.shape[0] != 1:
            return annotated
        frame = annotated[0]
        height, width = frame.shape[:2]
        center = (int(uv[0]), int(uv[1]))
        if center[0] < 0 or center[0] >= width or center[1] < 0 or center[1] >= height:
            return annotated
        annotated[0] = _draw_point(frame, center)
        return annotated

    height, width = annotated.shape[:2]
    center = (int(uv[0]), int(uv[1]))
    if center[0] < 0 or center[0] >= width or center[1] < 0 or center[1] >= height:
        return annotated
    return _draw_point(annotated, center)


def draw_grasp_annotation_on_image(
    image: np.ndarray,
    grasp_annotation_2d,
    skill: Optional[str] = None,
    use_skill_color: bool = False,
) -> np.ndarray:
    if not grasp_annotation_2d or grasp_annotation_2d.get("style") != "grasp_rect":
        return image

    corners = _to_numpy(grasp_annotation_2d.get("corners"))
    center = _to_numpy(grasp_annotation_2d.get("center"))
    if corners is None or center is None or corners.shape != (4, 2):
        return image

    main_a_color = (255, 0, 0)
    main_b_color = (0, 0, 255)
    side_a_color = (0, 255, 255)
    side_b_color = (0, 255, 0)
    if use_skill_color and skill in GRASP_COLOR_GROUP_A:
        main_a_color = GRASP_COLORED_PALETTE_A["main_a"]
        main_b_color = GRASP_COLORED_PALETTE_A["main_b"]
        side_a_color = GRASP_COLORED_PALETTE_A["side_a"]
        side_b_color = GRASP_COLORED_PALETTE_A["side_b"]
    elif use_skill_color and skill in GRASP_COLOR_GROUP_B:
        main_a_color = GRASP_COLORED_PALETTE_B["main_a"]
        main_b_color = GRASP_COLORED_PALETTE_B["main_b"]
        side_a_color = GRASP_COLORED_PALETTE_B["side_a"]
        side_b_color = GRASP_COLORED_PALETTE_B["side_b"]
    points = np.round(corners).astype(np.int32)
    center = np.round(center).astype(np.int32)

    def _draw_rect(frame: np.ndarray) -> np.ndarray:
        overlay = frame.copy()
        cv2.line(overlay, tuple(points[0]), tuple(points[1]), main_a_color, 2, cv2.LINE_AA)
        cv2.line(overlay, tuple(points[2]), tuple(points[3]), main_b_color, 2, cv2.LINE_AA)
        cv2.line(overlay, tuple(points[1]), tuple(points[2]), side_b_color, 1, cv2.LINE_AA)
        cv2.line(overlay, tuple(points[3]), tuple(points[0]), side_a_color, 1, cv2.LINE_AA)
        cv2.circle(overlay, tuple(center), 2, (255, 255, 255), thickness=-1, lineType=cv2.LINE_AA)
        return overlay

    if image.ndim == 4:
        if image.shape[0] != 1:
            return image
        annotated = image.copy()
        annotated[0] = _draw_rect(annotated[0])
        return annotated

    return _draw_rect(image.copy())


_GUIDANCE_POINT_KERNEL_PAD = GUIDANCE_POINT_RADIUS_PX + 1
_GUIDANCE_POINT_SPARSE_KERNEL_NP = None
_GUIDANCE_POINT_SPARSE_KERNEL_CACHE = {}
_SKILL_COLOR_PALETTE_CACHE = {}


def _get_guidance_point_sparse_kernel_np():
    global _GUIDANCE_POINT_SPARSE_KERNEL_NP
    if _GUIDANCE_POINT_SPARSE_KERNEL_NP is None:
        size = 2 * _GUIDANCE_POINT_KERNEL_PAD + 1
        canvas = np.zeros((size, size), dtype=np.uint8)
        cv2.circle(
            canvas,
            (_GUIDANCE_POINT_KERNEL_PAD, _GUIDANCE_POINT_KERNEL_PAD),
            GUIDANCE_POINT_RADIUS_PX,
            255,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        ys, xs = np.nonzero(canvas)
        dy = (ys - _GUIDANCE_POINT_KERNEL_PAD).astype(np.int64)
        dx = (xs - _GUIDANCE_POINT_KERNEL_PAD).astype(np.int64)
        blend_alpha = (
            canvas[ys, xs].astype(np.float32) / 255.0
        ) * float(GUIDANCE_POINT_ALPHA)
        _GUIDANCE_POINT_SPARSE_KERNEL_NP = (dy, dx, blend_alpha)
    return _GUIDANCE_POINT_SPARSE_KERNEL_NP


def _get_guidance_point_sparse_kernel(
    device: torch.device, dtype: torch.dtype
):
    cache_key = (device, dtype)
    cached = _GUIDANCE_POINT_SPARSE_KERNEL_CACHE.get(cache_key)
    if cached is None:
        dy_np, dx_np, alpha_np = _get_guidance_point_sparse_kernel_np()
        cached = (
            torch.from_numpy(dy_np).to(device=device, dtype=torch.long),
            torch.from_numpy(dx_np).to(device=device, dtype=torch.long),
            torch.from_numpy(alpha_np).to(device=device, dtype=dtype),
        )
        _GUIDANCE_POINT_SPARSE_KERNEL_CACHE[cache_key] = cached
    return cached


def _get_skill_color_palette(
    device: torch.device, dtype: torch.dtype, color_scale: float
) -> torch.Tensor:
    cache_key = (device, dtype, color_scale)
    cached = _SKILL_COLOR_PALETTE_CACHE.get(cache_key)
    if cached is None:
        rows = [
            GUIDANCE_POINT_COLOR_MAP.get(skill, DEFAULT_GUIDANCE_POINT_COLOR_RGB)
            for skill in SKILL_ORDER
        ]
        rows.append(DEFAULT_GUIDANCE_POINT_COLOR_RGB)
        cached = (
            torch.tensor(rows, device=device, dtype=dtype) * float(color_scale)
        )
        _SKILL_COLOR_PALETTE_CACHE[cache_key] = cached
    return cached


def draw_guidance_points_on_tensor_batch(
    images: torch.Tensor,
    guidance_points_2d: torch.Tensor,
    skill_ids: Optional[torch.Tensor] = None,
    use_skill_color: bool = False,
) -> torch.Tensor:
    """Draw anti-aliased 2D guidance points onto a batch of `(N, C, H, W)` tensors.

    Matches :func:`draw_guidance_point_on_image` (radius 2 px, alpha 0.5,
    ``cv2.LINE_AA``) while operating directly on floating-point ``[0, 1]`` or
    ``uint8`` batches on CPU/GPU without touching depth channels ``[:, 3:]``.
    """
    if images.ndim != 4:
        raise ValueError(
            f"Expected 4D image tensor (N, C, H, W), got shape {tuple(images.shape)}."
        )
    N, C, H, W = images.shape
    if C < 3:
        raise ValueError(
            f"Expected at least 3 RGB channels, got shape {tuple(images.shape)}."
        )
    if guidance_points_2d.shape != (N, 2):
        raise ValueError(
            f"Expected guidance_points_2d of shape {(N, 2)}, got {tuple(guidance_points_2d.shape)}."
        )
    if N == 0:
        return images

    device = images.device
    is_float = images.is_floating_point()
    work_dtype = images.dtype if is_float else torch.float32
    color_scale = 1.0 / 255.0 if is_float else 1.0

    uv = guidance_points_2d.to(device=device, dtype=torch.float32)
    finite_mask = torch.isfinite(uv).all(dim=-1)
    # Sanitize non-finite entries before casting to int64; floor matches int(u)
    # for all u >= 0 while mapping (-1, 0) cleanly out of bounds.
    uv_safe = torch.where(
        finite_mask.unsqueeze(-1), uv, torch.full_like(uv, -1.0)
    )
    centers = torch.floor(uv_safe).to(dtype=torch.long)
    cx = centers[:, 0]
    cy = centers[:, 1]
    valid_center = (
        finite_mask & (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
    )

    if use_skill_color and skill_ids is not None:
        if skill_ids.shape != (N,):
            raise ValueError(
                f"Expected skill_ids of shape {(N,)}, got {tuple(skill_ids.shape)}."
            )
        palette = _get_skill_color_palette(device, work_dtype, color_scale)
        ids = skill_ids.to(device=device, dtype=torch.long)
        in_range = (ids >= 0) & (ids < len(SKILL_ORDER))
        safe_ids = torch.where(
            in_range, ids, torch.full_like(ids, len(SKILL_ORDER))
        )
        colors = palette[safe_ids]
    else:
        default_color = (
            torch.tensor(
                DEFAULT_GUIDANCE_POINT_COLOR_RGB,
                device=device,
                dtype=work_dtype,
            )
            * color_scale
        )
        colors = default_color.unsqueeze(0).expand(N, 3)

    dy, dx, alpha = _get_guidance_point_sparse_kernel(device, work_dtype)
    pad = _GUIDANCE_POINT_KERNEL_PAD
    M = dy.shape[0]

    rgb = images[:, :3]
    rgb_work = rgb if is_float else rgb.to(dtype=work_dtype)
    padded = F.pad(rgb_work, (pad, pad, pad, pad), mode="constant", value=0.0)
    padded_nhwc = padded.permute(0, 2, 3, 1)

    cx_safe = torch.where(valid_center, cx, torch.zeros_like(cx))
    cy_safe = torch.where(valid_center, cy, torch.zeros_like(cy))
    py_pad = cy_safe.unsqueeze(1) + dy.unsqueeze(0) + pad
    px_pad = cx_safe.unsqueeze(1) + dx.unsqueeze(0) + pad
    n_idx = torch.arange(N, device=device).unsqueeze(1).expand(N, M)

    eff_alpha = torch.where(
        valid_center.unsqueeze(1),
        alpha.unsqueeze(0),
        torch.zeros(1, device=device, dtype=work_dtype),
    ).unsqueeze(-1)

    orig_pixels = padded_nhwc[n_idx, py_pad, px_pad]
    blended_pixels = orig_pixels * (1.0 - eff_alpha) + colors.unsqueeze(1) * eff_alpha
    padded_nhwc[n_idx, py_pad, px_pad] = blended_pixels

    annotated_rgb = padded[:, :, pad : pad + H, pad : pad + W]
    if not is_float:
        annotated_rgb = annotated_rgb.round().clamp(0, 255).to(dtype=images.dtype)

    if C == 3:
        return annotated_rgb.contiguous()
    return torch.cat([annotated_rgb, images[:, 3:]], dim=1)
