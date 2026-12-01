"""Render the grasp-axes marker used by the rebuttal LMDBs.

The geometry and rasterization match the isolated 2026-11-10 dataset renderer.
Call this on the final, center-cropped 224x224 front image.
"""

import math
from itertools import combinations

import cv2
import numpy as np
import torch

from src.common.image_annotations import draw_guidance_point_on_image
from src.common.skills import SKILL_ORDER


AXIS_M = 0.050
SHORT_PX = 6.0
OVERLAP_DEG = 15.0
COLORS = ((245, 76, 67), (49, 217, 110), (66, 162, 255))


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


def draw_grasp_axes_on_tensor_batch(images, points_2d, geometry, crop_shift, skill_ids=None):
    """Apply the existing uint8 renderer and copy back only its changed RGB pixels."""
    rgb = images[:, :3].detach().float().clamp(0, 1).mul(255).round().byte()
    rgb = np.ascontiguousarray(rgb.permute(0, 2, 3, 1).cpu().numpy())
    points_2d = points_2d.detach().float().cpu().numpy()
    crop_shift = crop_shift.detach().float().cpu().numpy()
    geometry = {key: value.detach().float().cpu().numpy() for key, value in geometry.items()}
    intrinsics = geometry["front_camera_intrinsics"].copy()
    # The front spatial transform consists of translations (crop/pad).
    # Left-multiply K by that image-space translation.
    intrinsics[:, :2, :] += crop_shift[:, :, None] * intrinsics[:, 2:3, :]
    skill_ids = None if skill_ids is None else skill_ids.detach().cpu().tolist()
    rendered = rgb.copy()
    for i, frame in enumerate(rgb):
        pixel = points_2d[i]
        if not np.isfinite(pixel).all() or not in_image(pixel, frame.shape):
            continue
        point = geometry["guidance_point"][i]
        pose = geometry["guidance_pose"][i]
        extrinsics = geometry["front_camera_robot_base_to_camera"][i]
        calibration = None
        if all(np.isfinite(x).all() for x in (point, pose, intrinsics[i], extrinsics)):
            calibration = {"intrinsics": intrinsics[i], "robot_base_to_camera": extrinsics}
        skill_id = skill_ids[i] if skill_ids is not None else -1
        skill = SKILL_ORDER[skill_id] if 0 <= skill_id < len(SKILL_ORDER) else None
        rendered[i] = render_grasp_axes(
            frame, {"guidance_point": point, "guidance_pose": pose},
            calibration, pixel, skill, colored=skill_ids is not None,
        )
    mask = torch.from_numpy(np.any(rendered != rgb, axis=-1)).unsqueeze(1).to(images.device)
    painted = torch.from_numpy(rendered).permute(0, 3, 1, 2).to(images.device, images.dtype) / 255
    result = images.clone()
    result[:, :3] = torch.where(mask, painted, result[:, :3])
    return result
