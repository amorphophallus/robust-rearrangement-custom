"""Render the grasp-axes marker used by the rebuttal LMDBs.

The geometry and rasterization match the isolated 2026-11-10 dataset renderer.
Call this on the final, center-cropped 224x224 front image.
"""

import math
from itertools import combinations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.common.image_annotations import (
    DEFAULT_GUIDANCE_POINT_COLOR_RGB,
    _get_guidance_point_sparse_kernel,
    _get_skill_color_palette,
    draw_guidance_point_on_image,
)
from src.common.skills import SKILL_ORDER


AXIS_M = 0.050
SHORT_PX = 6.0
OVERLAP_DEG = 15.0
COLORS = ((245, 76, 67), (49, 217, 110), (66, 162, 255))
DEPTH_SYMBOL_BG_RGB = (25, 28, 35)
DEPTH_SYMBOL_OUTER_RADIUS_PX = 53.0 / 16.0
DEPTH_SYMBOL_INNER_RADIUS_PX = 22.0 / 16.0
_LINE_AA_RADIUS_PX = 1.25
_POLY_AA_OUTSIDE_PX = 1.15
_PATCH_RADIUS_PX = 5
_OVERLAP_COS_THRESH = math.cos(math.radians(OVERLAP_DEG))

_GPU_STATIC_CACHE = {}
_GPU_PALETTE_CACHE = {}
_GPU_STEPS_CACHE = {}


def project(points, camera):
    xyz = points @ camera["transform"][:3, :3].T + camera["transform"][:3, 3]
    if np.any(xyz[:, 2] <= 0) or not np.isfinite(xyz).all():
        return None, None
    xy1 = (xyz * [1, -1, 1]) @ camera["intrinsics"].T
    return xy1[:, :2] / xy1[:, 2, None], xyz[:, 2]


def in_image(point, shape):
    return bool(np.all(point >= 0) and np.all(point <= np.array(shape[:2][::-1]) - 1))


def describe(point, rotation, camera, shape):
    # Columns of the saved rotation are the positive end-effector axes.
    uv, depth = project(np.vstack((point, point + AXIS_M * rotation.T)), camera)
    if uv is None or not in_image(uv[0], shape):
        return None
    vectors = uv[1:] - uv[0]
    lengths = np.linalg.norm(vectors, axis=1)
    near = lengths < SHORT_PX
    signs = np.sign(depth[1:] - depth[0])
    overlap = []
    for a, b in combinations(np.flatnonzero(~near), 2):
        cosine = float(np.dot(vectors[a], vectors[b]) / (lengths[a] * lengths[b]))
        angle = math.degrees(math.acos(np.clip(cosine, -1.0, 1.0)))
        if angle < OVERLAP_DEG:
            overlap.append((int(a), int(b), angle))
    clipped = [i for i in range(3) if not near[i] and not in_image(uv[i + 1], shape)]
    return dict(origin=uv[0], vectors=vectors, lengths=lengths, signs=signs, near=near,
                overlap=overlap, clipped=clipped, target_z=float(depth[0]))


def raster_point(point):
    return tuple(np.rint(16 * point).astype(int))


def draw_line(image, start, end, color, width=1):
    cv2.line(image, raster_point(start), raster_point(end), color, width, cv2.LINE_AA, shift=4)


def draw_arrow(image, start, end, color, head=True):
    draw_line(image, start, end, color)
    direction = end - start
    length = np.linalg.norm(direction)
    if not head or length < 1.0:
        return
    unit = direction / length
    normal = np.array([-unit[1], unit[0]])
    shoulder = end - min(3.8, 0.55 * length) * unit
    triangle = [end, shoulder + 1.65 * normal, shoulder - 1.65 * normal]
    cv2.fillConvexPoly(image, np.asarray([raster_point(p) for p in triangle], np.int32),
                       color, cv2.LINE_AA, shift=4)


def draw_depth_symbol(image, point, color, toward):
    cv2.circle(image, raster_point(point), 53, (25, 28, 35), -1, cv2.LINE_AA, shift=4)
    cv2.circle(image, raster_point(point), 53, color, 1, cv2.LINE_AA, shift=4)
    if toward:
        cv2.circle(image, raster_point(point), 22, color, -1, cv2.LINE_AA, shift=4)
    else:
        for delta in (np.array([1.5, 1.5]), np.array([1.5, -1.5])):
            draw_line(image, point - delta, point + delta, color)


def symbol_anchor(origin, desc, shape, occupied):
    offsets = 8 * np.column_stack((np.cos(np.arange(8) * np.pi / 4),
                                   np.sin(np.arange(8) * np.pi / 4)))
    choices = [origin + off for off in offsets
               if in_image(origin + off - 4, shape) and in_image(origin + off + 4, shape)]

    def clearance(point):
        rel = point - origin
        distances = [np.linalg.norm(point - other) for other in occupied]
        for i in np.flatnonzero(~desc["near"]):
            v = desc["vectors"][i]
            t = np.clip(np.dot(rel, v) / np.dot(v, v), 0, 1)
            distances.append(np.linalg.norm(rel - t * v))
        return min(distances, default=0)

    return max(choices, key=clearance) if choices else origin


def render_grasp_axes(image, observation, calibration, pixel, skill, colored,
                      noise_level="clean"):
    plain_gp = draw_guidance_point_on_image(image, pixel, skill=skill)
    colored_gp = draw_guidance_point_on_image(image, pixel, skill=skill,
                                              use_skill_color=True)
    gp = colored_gp if colored else plain_gp
    if pixel is None or calibration is None or "robot_base_to_camera" not in calibration:
        return gp

    if noise_level == "clean":
        point = observation.get("guidance_point_clean")
        if point is None:
            point = observation.get("guidance_point")
    else:
        point = observation.get(f"guidance_point_{noise_level}")
    pose = observation.get("guidance_pose_clean")
    if pose is None:
        pose = observation.get("guidance_pose")
    if point is None or pose is None:
        return gp

    camera = dict(intrinsics=np.asarray(calibration["intrinsics"], dtype=float),
                  transform=np.asarray(calibration["robot_base_to_camera"], dtype=float))
    desc = describe(np.asarray(point, dtype=float), np.asarray(pose, dtype=float)[:3, :3],
                    camera, image.shape)
    if desc is None:
        return gp

    annotated = image.copy()
    origin = desc["origin"]
    offsets = np.zeros((3, 2))
    if desc["overlap"]:
        axes = sorted({i for a, b, _ in desc["overlap"] for i in (a, b)})
        shared = np.sum([desc["vectors"][i] / desc["lengths"][i] for i in axes], axis=0)
        shared /= np.linalg.norm(shared)
        normal = np.array([-shared[1], shared[0]])
        for i, lane in zip(axes, np.linspace(-2, 2, len(axes))):
            offsets[i] = lane * normal
    for i, (vector, color) in enumerate(zip(desc["vectors"], COLORS)):
        if desc["near"][i]:
            continue
        offset = offsets[i]
        start = origin
        if np.any(offset):
            start = origin + (3.0 / desc["lengths"][i]) * vector + offset
            draw_line(annotated, origin, start, color)
        end = origin + vector + offset
        draw_arrow(annotated, start, end, color,
                   head=i not in desc["clipped"] and in_image(end, image.shape))
    occupied = []
    for i in np.flatnonzero(desc["near"]):
        anchor = symbol_anchor(origin, desc, image.shape, occupied)
        draw_depth_symbol(annotated, anchor, COLORS[i], toward=desc["signs"][i] < 0)
        occupied.append(anchor)

    # Use the same mask in both variants, including antialiased GP pixels.
    gp_mask = np.any((plain_gp != image) | (colored_gp != image), axis=-1)
    annotated[gp_mask] = gp[gp_mask]
    return annotated


def _get_gpu_statics(device: torch.device):
    cached = _GPU_STATIC_CACHE.get(device)
    if cached is None:
        angles = torch.arange(8, device=device, dtype=torch.float64) * (math.pi / 4.0)
        cand_offsets = 8.0 * torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)
        grid = torch.arange(
            -_PATCH_RADIUS_PX, _PATCH_RADIUS_PX + 1, device=device, dtype=torch.long
        )
        yy, xx = torch.meshgrid(grid, grid, indexing="ij")
        cached = (
            torch.tensor((1.0, -1.0, 1.0), device=device, dtype=torch.float64),
            cand_offsets,
            yy.reshape(-1),
            xx.reshape(-1),
            torch.tensor((-2, -1, 0, 1, 2), device=device, dtype=torch.long),
            torch.tensor((1.5, 1.5), device=device, dtype=torch.float32),
            torch.tensor((1.5, -1.5), device=device, dtype=torch.float32),
        )
        _GPU_STATIC_CACHE[device] = cached
    return cached


def _get_gpu_palettes(device: torch.device, dtype: torch.dtype, color_scale: float):
    cache_key = (device, dtype, color_scale)
    cached = _GPU_PALETTE_CACHE.get(cache_key)
    if cached is None:
        axis_colors = (
            torch.tensor(COLORS, device=device, dtype=dtype) * float(color_scale)
        )
        depth_bg = (
            torch.tensor(DEPTH_SYMBOL_BG_RGB, device=device, dtype=dtype)
            * float(color_scale)
        )
        default_gp = (
            torch.tensor(
                DEFAULT_GUIDANCE_POINT_COLOR_RGB, device=device, dtype=dtype
            )
            * float(color_scale)
        )
        cached = (axis_colors, depth_bg, default_gp)
        _GPU_PALETTE_CACHE[cache_key] = cached
    return cached


def _get_gpu_steps(device: torch.device, num_steps: int) -> torch.Tensor:
    cache_key = (device, num_steps)
    cached = _GPU_STEPS_CACHE.get(cache_key)
    if cached is None:
        cached = torch.arange(num_steps, device=device, dtype=torch.long)
        _GPU_STEPS_CACHE[cache_key] = cached
    return cached


def _snap_subpixel(points: torch.Tensor) -> torch.Tensor:
    return torch.round(points * 16.0) * (1.0 / 16.0)


def _in_image_tensor(points: torch.Tensor, height: int, width: int) -> torch.Tensor:
    return (
        (points[..., 0] >= 0.0)
        & (points[..., 0] <= float(width - 1))
        & (points[..., 1] >= 0.0)
        & (points[..., 1] <= float(height - 1))
    )


def _point_to_segment_distance(
    px: torch.Tensor, py: torch.Tensor, p0: torch.Tensor, p1: torch.Tensor
) -> torch.Tensor:
    """Euclidean distance from `(N, M)` points to `(N, 2)` segments `p0 -> p1`."""
    seg_x = (p1[:, 0] - p0[:, 0]).unsqueeze(1)
    seg_y = (p1[:, 1] - p0[:, 1]).unsqueeze(1)
    seg_len2 = (seg_x * seg_x + seg_y * seg_y).clamp_min(1e-12)
    rel_x = px - p0[:, 0:1]
    rel_y = py - p0[:, 1:2]
    t = ((rel_x * seg_x + rel_y * seg_y) / seg_len2).clamp(0.0, 1.0)
    dx = rel_x - t * seg_x
    dy = rel_y - t * seg_y
    return torch.sqrt(dx * dx + dy * dy)


def _clip_segments_to_rect(
    p0: torch.Tensor,
    p1: torch.Tensor,
    active: torch.Tensor,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
):
    """Vectorized Liang-Barsky clip of `(N, 2)` segments to an axis-aligned box."""
    d = p1 - p0
    dx = d[:, 0]
    dy = d[:, 1]
    t0 = torch.zeros_like(dx)
    t1 = torch.ones_like(dx)
    vis = active.clone()

    for p, q in (
        (-dx, p0[:, 0] - xmin),
        (dx, xmax - p0[:, 0]),
        (-dy, p0[:, 1] - ymin),
        (dy, ymax - p0[:, 1]),
    ):
        parallel = p == 0.0
        vis = vis & ~(parallel & (q < 0.0))
        safe_p = torch.where(parallel, torch.ones_like(p), p)
        r = q / safe_p
        t0 = torch.where(p < 0.0, torch.maximum(t0, r), t0)
        t1 = torch.where(p > 0.0, torch.minimum(t1, r), t1)

    vis = vis & (t0 <= t1)
    c0 = p0 + t0.unsqueeze(-1) * d
    c1 = p0 + t1.unsqueeze(-1) * d
    return c0, c1, vis


def _safe_line_dummy_corner(
    p0: torch.Tensor,
    p1: torch.Tensor,
    height: int,
    width: int,
    corners: torch.Tensor,
):
    """Pick a corner among (0,0), (W-1,0), (0,H-1) farthest from each segment."""
    N = p0.shape[0]
    cx = corners[:, 0].unsqueeze(0).expand(N, 3)
    cy = corners[:, 1].unsqueeze(0).expand(N, 3)
    dists = _point_to_segment_distance(cx, cy, p0, p1)
    best = dists.argmax(dim=1)
    best_xy = corners[best].to(torch.long)
    return best_xy[:, 0].unsqueeze(1), best_xy[:, 1].unsqueeze(1)


def _blend_line_batch(
    canvas_nhwc: torch.Tensor,
    n_idx: torch.Tensor,
    height: int,
    width: int,
    pad: int,
    start: torch.Tensor,
    end: torch.Tensor,
    active: torch.Tensor,
    color: torch.Tensor,
    perp_offsets: torch.Tensor,
    max_steps: int,
    corners: torch.Tensor = None,
) -> None:
    """Rasterize one anti-aliased 1-px segment per batch item in-place on `canvas_nhwc`."""
    p0 = _snap_subpixel(start)
    p1 = _snap_subpixel(end)
    c0, c1, vis = _clip_segments_to_rect(
        p0, p1, active, -1.5, float(width) - 0.5, -1.5, float(height) - 0.5
    )

    cd = c1 - c0
    is_x_major = cd[:, 0].abs() >= cd[:, 1].abs()
    u0 = torch.where(is_x_major, c0[:, 0], c0[:, 1])
    v0 = torch.where(is_x_major, c0[:, 1], c0[:, 0])
    u1 = torch.where(is_x_major, c1[:, 0], c1[:, 1])
    v1 = torch.where(is_x_major, c1[:, 1], c1[:, 0])

    swap = u0 > u1
    u_lo = torch.where(swap, u1, u0)
    v_lo = torch.where(swap, v1, v0)
    u_hi = torch.where(swap, u0, u1)
    v_hi = torch.where(swap, v0, v1)

    iu_lo = torch.floor(u_lo).to(torch.long) - 1
    iu_hi = torch.ceil(u_hi).to(torch.long) + 1
    span_per_item = torch.where(vis, (iu_hi - iu_lo + 1).clamp(min=1, max=max_steps), 1)
    if canvas_nhwc.device.type == "cpu":
        steps = _get_gpu_steps(canvas_nhwc.device, int(span_per_item.max().item()))
    else:
        steps = _get_gpu_steps(canvas_nhwc.device, max_steps)

    iu = iu_lo.unsqueeze(1) + steps.unsqueeze(0)
    in_span = vis.unsqueeze(1) & (iu <= iu_hi.unsqueeze(1))

    du = (u_hi - u_lo).clamp_min(1e-6)
    t_lin = ((iu.to(torch.float32) - u_lo.unsqueeze(1)) / du.unsqueeze(1)).clamp(0.0, 1.0)
    v_center = torch.round(v_lo.unsqueeze(1) + t_lin * (v_hi - v_lo).unsqueeze(1)).to(
        torch.long
    )

    iv = v_center.unsqueeze(2) + perp_offsets.view(1, 1, -1)
    iu_3 = iu.unsqueeze(2).expand_as(iv)
    px = torch.where(is_x_major.view(-1, 1, 1), iu_3, iv).flatten(1)
    py = torch.where(is_x_major.view(-1, 1, 1), iv, iu_3).flatten(1)

    dist = _point_to_segment_distance(px.to(torch.float32), py.to(torch.float32), p0, p1)
    alpha = (1.0 - dist * (1.0 / _LINE_AA_RADIUS_PX)).clamp(0.0, 1.0)

    valid = (
        in_span.unsqueeze(2).expand_as(iv).flatten(1)
        & (px >= 0)
        & (px < width)
        & (py >= 0)
        & (py < height)
        & (alpha > 0.0)
    )
    if pad > 0:
        px_idx = torch.where(valid, px + pad, torch.zeros_like(px))
        py_idx = torch.where(valid, py + pad, torch.zeros_like(py))
    else:
        dummy_x, dummy_y = _safe_line_dummy_corner(p0, p1, height, width, corners)
        px_idx = torch.where(valid, px, dummy_x)
        py_idx = torch.where(valid, py, dummy_y)

    eff_alpha = (
        torch.where(valid, alpha, torch.zeros_like(alpha))
        .to(dtype=canvas_nhwc.dtype)
        .unsqueeze(-1)
    )
    orig = canvas_nhwc[n_idx, py_idx, px_idx]
    canvas_nhwc[n_idx, py_idx, px_idx] = orig * (1.0 - eff_alpha) + color.view(1, 1, 3) * eff_alpha


def _blend_triangle_batch(
    canvas_nhwc: torch.Tensor,
    n_idx: torch.Tensor,
    height: int,
    width: int,
    pad: int,
    v0: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    active: torch.Tensor,
    color: torch.Tensor,
    patch_dy: torch.Tensor,
    patch_dx: torch.Tensor,
) -> None:
    """Rasterize one anti-aliased filled arrowhead triangle per batch item."""
    v0 = _snap_subpixel(v0)
    v1 = _snap_subpixel(v1)
    v2 = _snap_subpixel(v2)

    centroid = (v0 + v1 + v2) * (1.0 / 3.0)
    cx = torch.round(centroid[:, 0]).to(torch.long)
    cy = torch.round(centroid[:, 1]).to(torch.long)
    px = cx.unsqueeze(1) + patch_dx.unsqueeze(0)
    py = cy.unsqueeze(1) + patch_dy.unsqueeze(0)
    px_f = px.to(torch.float32)
    py_f = py.to(torch.float32)

    def _edge_cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (b[:, 0:1] - a[:, 0:1]) * (py_f - a[:, 1:2]) - (
            b[:, 1:2] - a[:, 1:2]
        ) * (px_f - a[:, 0:1])

    c0 = _edge_cross(v0, v1)
    c1 = _edge_cross(v1, v2)
    c2 = _edge_cross(v2, v0)
    inside = ((c0 >= 0.0) & (c1 >= 0.0) & (c2 >= 0.0)) | (
        (c0 <= 0.0) & (c1 <= 0.0) & (c2 <= 0.0)
    )

    d0 = _point_to_segment_distance(px_f, py_f, v0, v1)
    d1 = _point_to_segment_distance(px_f, py_f, v1, v2)
    d2 = _point_to_segment_distance(px_f, py_f, v2, v0)
    d_min = torch.minimum(torch.minimum(d0, d1), d2)
    out_dist = torch.where(inside, torch.zeros_like(d_min), d_min)
    alpha = (1.0 - out_dist * (1.0 / _POLY_AA_OUTSIDE_PX)).clamp(0.0, 1.0)

    valid = (
        active.unsqueeze(1)
        & (px >= 0)
        & (px < width)
        & (py >= 0)
        & (py < height)
        & (alpha > 0.0)
    )
    if pad > 0:
        px_idx = torch.where(valid, px + pad, torch.zeros_like(px))
        py_idx = torch.where(valid, py + pad, torch.zeros_like(py))
    else:
        dummy_x = torch.where(cx >= 8, torch.zeros_like(cx), torch.full_like(cx, width - 1)).unsqueeze(1)
        px_idx = torch.where(valid, px, dummy_x)
        py_idx = torch.where(valid, py, torch.zeros_like(py))

    eff_alpha = (
        torch.where(valid, alpha, torch.zeros_like(alpha))
        .to(dtype=canvas_nhwc.dtype)
        .unsqueeze(-1)
    )
    orig = canvas_nhwc[n_idx, py_idx, px_idx]
    canvas_nhwc[n_idx, py_idx, px_idx] = orig * (1.0 - eff_alpha) + color.view(1, 1, 3) * eff_alpha


def _blend_depth_symbol_batch(
    canvas_nhwc: torch.Tensor,
    n_idx: torch.Tensor,
    height: int,
    width: int,
    pad: int,
    anchor: torch.Tensor,
    active: torch.Tensor,
    toward: torch.Tensor,
    color: torch.Tensor,
    depth_bg: torch.Tensor,
    patch_dy: torch.Tensor,
    patch_dx: torch.Tensor,
    delta_a: torch.Tensor,
    delta_b: torch.Tensor,
) -> None:
    """Rasterize one depth symbol (dark disk + colored ring + dot/X) in one patch pass."""
    anchor_q = _snap_subpixel(anchor)
    cx = torch.round(anchor_q[:, 0]).to(torch.long)
    cy = torch.round(anchor_q[:, 1]).to(torch.long)
    px = cx.unsqueeze(1) + patch_dx.unsqueeze(0)
    py = cy.unsqueeze(1) + patch_dy.unsqueeze(0)
    px_f = px.to(torch.float32)
    py_f = py.to(torch.float32)

    valid = active.unsqueeze(1) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
    if pad > 0:
        px_idx = torch.where(valid, px + pad, torch.zeros_like(px))
        py_idx = torch.where(valid, py + pad, torch.zeros_like(py))
    else:
        dummy_x = torch.where(cx >= 8, torch.zeros_like(cx), torch.full_like(cx, width - 1)).unsqueeze(1)
        px_idx = torch.where(valid, px, dummy_x)
        py_idx = torch.where(valid, py, torch.zeros_like(py))

    rel_x = px_f - anchor_q[:, 0:1]
    rel_y = py_f - anchor_q[:, 1:2]
    r_dist = torch.sqrt(rel_x * rel_x + rel_y * rel_y)

    # Layer 1: filled dark disk (r = 53/16 px, matched to OpenCV LINE_AA fill).
    out_bg = (r_dist - DEPTH_SYMBOL_OUTER_RADIUS_PX).clamp_min(0.0)
    alpha_bg = (1.0 - out_bg * (1.0 / 1.25)).clamp(0.0, 1.0)
    # Layer 2: colored outline ring (r = 53/16 px, 1 px stroke).
    alpha_ring = (
        1.0 - (r_dist - DEPTH_SYMBOL_OUTER_RADIUS_PX).abs() * (1.0 / 1.15)
    ).clamp(0.0, 1.0)
    # Layer 3a: filled center dot when pointing toward camera (r = 22/16 px).
    out_dot = (r_dist - DEPTH_SYMBOL_INNER_RADIUS_PX).clamp_min(0.0)
    alpha_dot = (1.0 - out_dot * (1.0 / 1.2)).clamp(0.0, 1.0)
    # Layer 3b: X diagonals when pointing away from camera.
    d_x1 = _point_to_segment_distance(
        px_f, py_f, _snap_subpixel(anchor - delta_a), _snap_subpixel(anchor + delta_a)
    )
    d_x2 = _point_to_segment_distance(
        px_f, py_f, _snap_subpixel(anchor - delta_b), _snap_subpixel(anchor + delta_b)
    )
    alpha_x1 = (1.0 - d_x1 * (1.0 / _LINE_AA_RADIUS_PX)).clamp(0.0, 1.0)
    alpha_x2 = (1.0 - d_x2 * (1.0 / _LINE_AA_RADIUS_PX)).clamp(0.0, 1.0)

    work_dtype = canvas_nhwc.dtype
    valid_f = valid.to(work_dtype)
    toward_f = toward.unsqueeze(1).to(work_dtype)
    a_bg = (alpha_bg.to(work_dtype) * valid_f).unsqueeze(-1)
    a_ring = (alpha_ring.to(work_dtype) * valid_f).unsqueeze(-1)
    a_dot = (alpha_dot.to(work_dtype) * valid_f * toward_f).unsqueeze(-1)
    a_x1 = (alpha_x1.to(work_dtype) * valid_f * (1.0 - toward_f)).unsqueeze(-1)
    a_x2 = (alpha_x2.to(work_dtype) * valid_f * (1.0 - toward_f)).unsqueeze(-1)

    patch_rgb = canvas_nhwc[n_idx, py_idx, px_idx]
    bg_c = depth_bg.view(1, 1, 3)
    ax_c = color.view(1, 1, 3)
    patch_rgb = patch_rgb * (1.0 - a_bg) + bg_c * a_bg
    patch_rgb = patch_rgb * (1.0 - a_ring) + ax_c * a_ring
    patch_rgb = patch_rgb * (1.0 - a_dot) + ax_c * a_dot
    patch_rgb = patch_rgb * (1.0 - a_x1) + ax_c * a_x1
    patch_rgb = patch_rgb * (1.0 - a_x2) + ax_c * a_x2
    canvas_nhwc[n_idx, py_idx, px_idx] = patch_rgb


def draw_grasp_axes_on_tensor_batch(images, points_2d, geometry, crop_shift, skill_ids=None):
    """Render grasp axes + guidance point directly on a `(N, C, H, W)` CPU/GPU batch.

    Matches :func:`render_grasp_axes` geometry, overlap lane splitting, arrowheads,
    near-axis depth symbols, and top-layer guidance-point compositing without any
    GPU-to-CPU image copy or per-frame OpenCV loop.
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
    if N == 0:
        return images.clone()

    device = images.device
    is_float = images.is_floating_point()
    work_dtype = images.dtype if is_float else torch.float32
    color_scale = 1.0 / 255.0 if is_float else 1.0

    with torch.no_grad():
        (
            y_flip,
            cand_offsets,
            patch_dy,
            patch_dx,
            perp_offsets,
            delta_a,
            delta_b,
        ) = _get_gpu_statics(device)
        axis_colors, depth_bg, default_gp = _get_gpu_palettes(
            device, work_dtype, color_scale
        )

        # Keep lightweight 3D projection & anchor tie-breaking in float64 to match
        # NumPy's `describe` and `symbol_anchor` exactly.
        pts_2d = points_2d.to(device=device, dtype=torch.float32).reshape(N, 2)
        shift = crop_shift.to(device=device, dtype=torch.float64).reshape(N, 2)
        point = geometry["guidance_point"].to(device=device, dtype=torch.float64).reshape(N, 3)
        pose = geometry["guidance_pose"].to(device=device, dtype=torch.float64).reshape(N, 4, 4)
        intrinsics = (
            geometry["front_camera_intrinsics"]
            .to(device=device, dtype=torch.float64)
            .reshape(N, 3, 3)
            .clone()
        )
        extrinsics = (
            geometry["front_camera_robot_base_to_camera"]
            .to(device=device, dtype=torch.float64)
            .reshape(N, 4, 4)
        )

        # Left-multiply K by the front spatial transform's image-space translation.
        intrinsics[:, :2, :] = (
            intrinsics[:, :2, :] + shift[:, :, None] * intrinsics[:, 2:3, :]
        )

        pixel_valid = torch.isfinite(pts_2d).all(dim=-1) & _in_image_tensor(pts_2d, H, W)
        geom_finite = (
            pixel_valid
            & torch.isfinite(point).all(dim=-1)
            & torch.isfinite(pose).flatten(1).all(dim=-1)
            & torch.isfinite(intrinsics).flatten(1).all(dim=-1)
            & torch.isfinite(extrinsics).flatten(1).all(dim=-1)
        )

        point_s = torch.where(geom_finite.view(N, 1), point, torch.zeros_like(point))
        pose_s = torch.where(geom_finite.view(N, 1, 1), pose, torch.zeros_like(pose))
        K_s = torch.where(geom_finite.view(N, 1, 1), intrinsics, torch.zeros_like(intrinsics))
        E_s = torch.where(geom_finite.view(N, 1, 1), extrinsics, torch.zeros_like(extrinsics))

        # Project [origin, origin + AXIS_M * rot_col_0..2].
        rot_t = pose_s[:, :3, :3].transpose(1, 2)
        pts_3d = torch.cat(
            (point_s.unsqueeze(1), point_s.unsqueeze(1) + AXIS_M * rot_t), dim=1
        )
        xyz = torch.bmm(pts_3d, E_s[:, :3, :3].transpose(1, 2)) + E_s[:, :3, 3].unsqueeze(1)
        proj_valid = (
            geom_finite
            & torch.isfinite(xyz).flatten(1).all(dim=-1)
            & (xyz[:, :, 2] > 0.0).all(dim=-1)
        )
        xy1 = torch.bmm(xyz * y_flip.view(1, 1, 3), K_s.transpose(1, 2))
        z_proj = xy1[:, :, 2:3]
        z_safe = torch.where(z_proj.abs() > 1e-12, z_proj, torch.ones_like(z_proj))
        uv = xy1[:, :, :2] / z_safe
        depth = xyz[:, :, 2]

        origin64 = uv[:, 0, :]
        axes_valid = (
            proj_valid
            & torch.isfinite(uv).flatten(1).all(dim=-1)
            & _in_image_tensor(origin64, H, W)
        )
        origin64 = torch.where(axes_valid.unsqueeze(-1), origin64, torch.zeros_like(origin64))
        uv_tips64 = torch.where(
            axes_valid.view(N, 1, 1), uv[:, 1:, :], torch.zeros_like(uv[:, 1:, :])
        )

        vectors64 = uv_tips64 - origin64.unsqueeze(1)
        lengths64 = torch.linalg.norm(vectors64, dim=-1)
        near = lengths64 < SHORT_PX
        toward = (depth[:, 1:] - depth[:, 0:1]) < 0.0
        clipped = (~near) & (~_in_image_tensor(uv_tips64, H, W))

        safe_lengths64 = lengths64.clamp_min(1e-12)
        unit_vecs64 = vectors64 / safe_lengths64.unsqueeze(-1)

        ov_01 = (
            (~near[:, 0])
            & (~near[:, 1])
            & ((unit_vecs64[:, 0] * unit_vecs64[:, 1]).sum(dim=-1).clamp(-1.0, 1.0) > _OVERLAP_COS_THRESH)
        )
        ov_02 = (
            (~near[:, 0])
            & (~near[:, 2])
            & ((unit_vecs64[:, 0] * unit_vecs64[:, 2]).sum(dim=-1).clamp(-1.0, 1.0) > _OVERLAP_COS_THRESH)
        )
        ov_12 = (
            (~near[:, 1])
            & (~near[:, 2])
            & ((unit_vecs64[:, 1] * unit_vecs64[:, 2]).sum(dim=-1).clamp(-1.0, 1.0) > _OVERLAP_COS_THRESH)
        )
        in_ov = torch.stack((ov_01 | ov_02, ov_01 | ov_12, ov_02 | ov_12), dim=1)

        ov_count = in_ov.sum(dim=1, keepdim=True)
        ov_rank = in_ov.to(torch.float64).cumsum(dim=1) - 1.0
        ov_denom = (ov_count - 1).clamp_min(1).to(torch.float64)
        lane = torch.where(in_ov, -2.0 + 4.0 * (ov_rank / ov_denom), torch.zeros_like(ov_rank))

        shared = (unit_vecs64 * in_ov.unsqueeze(-1).to(torch.float64)).sum(dim=1)
        shared_norm = torch.linalg.norm(shared, dim=-1, keepdim=True)
        shared_unit = shared / shared_norm.clamp_min(1e-12)
        ov_normal = torch.stack((-shared_unit[:, 1], shared_unit[:, 0]), dim=-1)
        offsets64 = lane.unsqueeze(-1) * ov_normal.unsqueeze(1)
        has_offset = (lane != 0.0) & (shared_norm > 0.0)

        draw_axis = axes_valid.unsqueeze(1) & (~near)
        connector_active = draw_axis & has_offset
        starts64 = torch.where(
            has_offset.unsqueeze(-1),
            origin64.unsqueeze(1) + 3.0 * unit_vecs64 + offsets64,
            origin64.unsqueeze(1),
        )
        ends64 = origin64.unsqueeze(1) + vectors64 + offsets64

        arrow_dir64 = ends64 - starts64
        arrow_len64 = torch.linalg.norm(arrow_dir64, dim=-1)
        draw_head = (
            draw_axis & (~clipped) & _in_image_tensor(ends64, H, W) & (arrow_len64 >= 1.0)
        )
        arrow_unit64 = arrow_dir64 / arrow_len64.clamp_min(1e-12).unsqueeze(-1)
        arrow_normal64 = torch.stack((-arrow_unit64[..., 1], arrow_unit64[..., 0]), dim=-1)
        head_len64 = torch.minimum(
            torch.full_like(arrow_len64, 3.8), 0.55 * arrow_len64
        )
        shoulders64 = ends64 - head_len64.unsqueeze(-1) * arrow_unit64
        tri_v1 = (shoulders64 + 1.65 * arrow_normal64).to(torch.float32)
        tri_v2 = (shoulders64 - 1.65 * arrow_normal64).to(torch.float32)

        origin = origin64.to(torch.float32)
        starts = starts64.to(torch.float32)
        ends = ends64.to(torch.float32)

        # Fast path for floating-point images >= 16x16: clone once and draw in-place
        # on RGB with zero F.pad and zero torch.cat overhead.
        direct_clone = is_float and H >= 16 and W >= 16
        if direct_clone:
            result = images.detach().clone()
            canvas_nhwc = result[:, :3].permute(0, 2, 3, 1)
            pad = 0
            corner_key = (device, H, W)
            corners = _GPU_STEPS_CACHE.get(("corners", corner_key))
            if corners is None:
                corners = torch.tensor(
                    ((0.0, 0.0), (float(W - 1), 0.0), (0.0, float(H - 1))),
                    device=device,
                    dtype=torch.float32,
                )
                _GPU_STEPS_CACHE[("corners", corner_key)] = corners
        else:
            rgb_work = images[:, :3].detach()
            if not is_float:
                rgb_work = rgb_work.to(dtype=work_dtype)
            padded = F.pad(rgb_work, (1, 1, 1, 1), mode="constant", value=0.0)
            canvas_nhwc = padded.permute(0, 2, 3, 1)
            pad = 1
            corners = None

        batch_arange = torch.arange(N, device=device, dtype=torch.long)
        n_idx = batch_arange.unsqueeze(1)

        # Pre-gather only the 21 GP pixels from original unannotated RGB before drawing axes.
        gp_dy, gp_dx, gp_alpha = _get_guidance_point_sparse_kernel(device, work_dtype)
        pts_safe = torch.where(
            pixel_valid.unsqueeze(-1), pts_2d, torch.zeros_like(pts_2d)
        )
        gp_cx = torch.floor(pts_safe[:, 0]).to(torch.long)
        gp_cy = torch.floor(pts_safe[:, 1]).to(torch.long)
        gp_px = gp_cx.unsqueeze(1) + gp_dx.unsqueeze(0)
        gp_py = gp_cy.unsqueeze(1) + gp_dy.unsqueeze(0)
        gp_valid = (
            pixel_valid.unsqueeze(1)
            & (gp_px >= 0)
            & (gp_px < W)
            & (gp_py >= 0)
            & (gp_py < H)
        )
        if pad > 0:
            gp_px_idx = torch.where(gp_valid, gp_px + pad, torch.zeros_like(gp_px))
            gp_py_idx = torch.where(gp_valid, gp_py + pad, torch.zeros_like(gp_py))
        else:
            gp_dummy_x = torch.where(
                gp_cx >= 8, torch.zeros_like(gp_cx), torch.full_like(gp_cx, W - 1)
            ).unsqueeze(1)
            gp_px_idx = torch.where(gp_valid, gp_px, gp_dummy_x)
            gp_py_idx = torch.where(gp_valid, gp_py, torch.zeros_like(gp_py))
        orig_gp_px = canvas_nhwc[n_idx, gp_py_idx, gp_px_idx].clone()

        shaft_max_steps = max(H, W) + 4

        # 1. Draw non-near axes (connector, shaft, arrowhead) in fixed axis order 0, 1, 2.
        for axis_idx in range(3):
            color = axis_colors[axis_idx]
            _blend_line_batch(
                canvas_nhwc,
                n_idx,
                H,
                W,
                pad,
                origin,
                starts[:, axis_idx],
                connector_active[:, axis_idx],
                color,
                perp_offsets,
                max_steps=10,
                corners=corners,
            )
            _blend_line_batch(
                canvas_nhwc,
                n_idx,
                H,
                W,
                pad,
                starts[:, axis_idx],
                ends[:, axis_idx],
                draw_axis[:, axis_idx],
                color,
                perp_offsets,
                max_steps=shaft_max_steps,
                corners=corners,
            )
            _blend_triangle_batch(
                canvas_nhwc,
                n_idx,
                H,
                W,
                pad,
                ends[:, axis_idx],
                tri_v1[:, axis_idx],
                tri_v2[:, axis_idx],
                draw_head[:, axis_idx],
                color,
                patch_dy,
                patch_dx,
            )

        # 2. Compute depth symbol anchors (float64) and draw near-axis symbols in order 0, 1, 2.
        cand = origin64.unsqueeze(1) + cand_offsets.unsqueeze(0)  # (N, 8, 2)
        cand_valid = _in_image_tensor(cand - 4.0, H, W) & _in_image_tensor(cand + 4.0, H, W)
        # Match `rel = point - origin` in `symbol_anchor` (same ULP rounding on `origin + off`).
        cand_rel = cand - origin64.unsqueeze(1)  # (N, 8, 2)

        v_dot_v = (vectors64 * vectors64).sum(dim=-1).clamp_min(1e-12)  # (N, 3)
        proj_t = (
            (cand_rel.unsqueeze(1) * vectors64.unsqueeze(2)).sum(dim=-1)
            / v_dot_v.unsqueeze(2)
        ).clamp(0.0, 1.0)
        seg_diff = cand_rel.unsqueeze(1) - proj_t.unsqueeze(-1) * vectors64.unsqueeze(2)
        seg_dist = torch.linalg.norm(seg_diff, dim=-1)  # (N, 3, 8)
        inf_val = torch.full_like(seg_dist, float("inf"))
        seg_dist = torch.where(near.unsqueeze(2), inf_val, seg_dist)
        min_dist = seg_dist.min(dim=1).values  # (N, 8)
        has_dist = (~near).any(dim=1, keepdim=True)  # (N, 1)

        any_valid_cand = cand_valid.any(dim=1)
        draw_symbol = axes_valid.unsqueeze(1) & near

        for axis_idx in range(3):
            eff_clear = torch.where(has_dist, min_dist, torch.zeros_like(min_dist))
            score = torch.where(
                cand_valid, eff_clear, torch.full_like(eff_clear, -1e9)
            )
            best_k = score.argmax(dim=1)
            anchor64 = torch.where(
                any_valid_cand.unsqueeze(-1), cand[batch_arange, best_k], origin64
            )
            _blend_depth_symbol_batch(
                canvas_nhwc,
                n_idx,
                H,
                W,
                pad,
                anchor64.to(torch.float32),
                draw_symbol[:, axis_idx],
                toward[:, axis_idx],
                axis_colors[axis_idx],
                depth_bg,
                patch_dy,
                patch_dx,
                delta_a,
                delta_b,
            )
            occ_dist = torch.linalg.norm(cand - anchor64.unsqueeze(1), dim=-1)
            near_i = near[:, axis_idx : axis_idx + 1]
            min_dist = torch.where(near_i, torch.minimum(min_dist, occ_dist), min_dist)
            has_dist = has_dist | near_i

        # 3. Overlay guidance point from pre-gathered original pixels on top of axes.
        if skill_ids is not None:
            palette = _get_skill_color_palette(device, work_dtype, color_scale)
            ids = skill_ids.to(device=device, dtype=torch.long).reshape(N)
            in_range = (ids >= 0) & (ids < len(SKILL_ORDER))
            safe_ids = torch.where(
                in_range, ids, torch.full_like(ids, len(SKILL_ORDER))
            )
            gp_colors = palette[safe_ids]
        else:
            gp_colors = default_gp.unsqueeze(0).expand(N, 3)

        eff_gp_alpha = torch.where(
            gp_valid,
            gp_alpha.unsqueeze(0),
            torch.zeros(1, device=device, dtype=work_dtype),
        ).unsqueeze(-1)
        canvas_nhwc[n_idx, gp_py_idx, gp_px_idx] = (
            orig_gp_px * (1.0 - eff_gp_alpha) + gp_colors.unsqueeze(1) * eff_gp_alpha
        )

        if direct_clone:
            return result

        annotated_rgb = padded[:, :, 1 : 1 + H, 1 : 1 + W]
        if not is_float:
            annotated_rgb = (
                annotated_rgb.round().clamp(0.0, 255.0).to(dtype=images.dtype)
            )

        if C == 3:
            return annotated_rgb.contiguous()
        return torch.cat((annotated_rgb, images[:, 3:]), dim=1)
