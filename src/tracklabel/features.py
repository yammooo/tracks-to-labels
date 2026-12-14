"""E005 input transforms needed to reproduce the frozen Euro-PVI feature path."""

from __future__ import annotations

import numpy as np
from PIL import Image


RGB_MEAN = np.array([.485, .456, .406], dtype=np.float32)
RGB_STD = np.array([.229, .224, .225], dtype=np.float32)
DINO_BATCH = 8
FEATURE_SETS = {
    "K": ("v_ped",),
    "K+T": ("v_ped", "delta_p_ped"),
    "K+T+R": ("v_ped", "delta_p_ped", "r", "v_rel"),
    "RAW": ("p_ped", "v_ped", "p_ego", "v_ego"),
}
SCALE_THRESHOLD = 1e-8


def square_crop(image, box, *, expansion=1.5, output_size=256):
    """Image-relative xyxy to centered square crop, padding without shifting."""
    if not np.isfinite(expansion) or expansion <= 0:
        raise ValueError("Crop expansion must be finite and positive")
    if not isinstance(output_size, int) or output_size <= 0:
        raise ValueError("Crop output size must be a positive integer")
    if image is None or box is None:
        return None, {"valid": False, "reason": "missing-image-or-box"}
    b = np.asarray(box, dtype=np.float64) * np.tile(image.size, 2)
    if b.shape != (4,) or not np.isfinite(b).all() or (b[2:] <= b[:2]).any():
        return None, {"valid": False, "reason": "invalid-box"}
    left, top = np.maximum(b[:2], 0)
    right, bottom = np.minimum(b[2:], image.size)
    if right <= left or bottom <= top:
        return None, {"valid": False, "reason": "box-outside-image"}
    side = expansion * max(b[2:] - b[:2])
    center = (b[:2] + b[2:]) / 2
    bounds = np.r_[center - side / 2, center + side / 2]
    scale = side / output_size
    raw = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    channels = []
    for channel in range(3):
        plane = Image.fromarray(raw[:, :, channel], mode="F")
        plane = plane.transform(
            (output_size, output_size), Image.Transform.AFFINE,
            (scale, 0, bounds[0], 0, scale, bounds[1]),
            resample=Image.Resampling.BICUBIC, fillcolor=float(RGB_MEAN[channel]),
        )
        channels.append(np.asarray(plane))
    pixels = np.stack(channels, axis=-1)
    area = np.prod(np.maximum(0, np.minimum(bounds[2:], image.size) - np.maximum(bounds[:2], 0)))
    return pixels.astype(np.float32), {
        "valid": True,
        "bounds_pixels": bounds.tolist(),
        "padding_fraction": float(1 - area / (side * side)),
        "box_intersection_fraction": float((right - left) * (bottom - top) / np.prod(b[2:] - b[:2])),
    }


def normalized_crop(pixels):
    import torch

    return torch.from_numpy(((pixels - RGB_MEAN) / RGB_STD).transpose(2, 0, 1).copy())


def relative_xyz(points, center, world_from_native, anchor):
    """Offsets in the track's initial ego-heading basis, with world vertical z."""
    yaw = np.arctan2(anchor[1, 0], anchor[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    initial_from_world = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return ((points - center) @ world_from_native[:3, :3].T @ initial_from_world.T).astype(np.float32)


def voxel_sample(points, grid_size=.05, *, grid_origin=None):
    """Deterministic Pointcept-style voxel representatives with preserved grid alignment."""
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 4 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected finite nonempty XYZ+strength")
    grid = np.floor(points[:, :3].astype(np.float64) / grid_size).astype(np.int64)
    if grid_origin is None:
        grid_origin = grid.min(0)
    else:
        grid_origin = np.asarray(grid_origin)
        if grid_origin.shape != (3,) or grid_origin.dtype.kind != "i" or (grid_origin > grid.min(0)).any():
            raise ValueError("Voxel grid origin must be an integer cell at or below the points")
    grid -= grid_origin
    key = np.full(len(grid), np.uint64(14695981039346656037), dtype=np.uint64)
    for axis in range(3):
        key *= np.uint64(1099511628211)
        key ^= grid[:, axis].astype(np.uint64)
    order = np.argsort(key, kind="stable")
    _, first, inverse_sorted = np.unique(key[order], return_index=True, return_inverse=True)
    selected = order[first]
    inverse = np.empty(len(points), dtype=np.int64)
    inverse[order] = inverse_sorted
    if not np.array_equal(grid, grid[selected][inverse]):
        raise ValueError("Voxel hash collision")
    return selected, inverse, grid[selected]


def rgb_crop_box(box, image_size, crop_bounds):
    """Map native normalized xyxy into the padded square crop's unit coordinates."""
    box = np.asarray(box, dtype=np.float64)
    size = np.asarray(image_size, dtype=np.float64)
    bounds = np.asarray(crop_bounds, dtype=np.float64)
    if box.shape != (4,) or size.shape != (2,) or bounds.shape != (4,) or not np.isfinite([*box, *size, *bounds]).all():
        raise ValueError("Invalid RGB crop geometry")
    pixels = box * np.tile(size, 2)
    side = bounds[2] - bounds[0]
    if side <= 0 or pixels[2] <= pixels[0] or pixels[3] <= pixels[1]:
        raise ValueError("Invalid target box/crop transform")
    return ((pixels - np.tile(bounds[:2], 2)) / side).astype(np.float32)


def rgb_patch_cues(box_crop):
    box = np.asarray(box_crop, dtype=np.float32)
    if box.shape != (4,) or not np.isfinite(box).all() or (box[2:] <= box[:2]).any():
        raise ValueError("Invalid crop-relative target box")
    x = (np.arange(16, dtype=np.float32) + .5) / 16
    y = (np.arange(16, dtype=np.float32) + .5) / 16
    xx, yy = np.meshgrid(x, y)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    dx, dy = xx - cx, yy - cy
    left = np.arange(16, dtype=np.float32) / 16
    top = np.arange(16, dtype=np.float32) / 16
    right, bottom = left + 1 / 16, top + 1 / 16
    overlap_x = np.maximum(0, np.minimum(right[None, :], box[2]) - np.maximum(left[None, :], box[0]))
    overlap_y = np.maximum(0, np.minimum(bottom[:, None], box[3]) - np.maximum(top[:, None], box[1]))
    overlap = np.clip(overlap_x * overlap_y * 256, 0, 1)
    return np.stack((dx, dy, dx * dx + dy * dy, overlap), axis=-1).reshape(256, 4)


def rgb_tokens(patches, box_crop):
    patches = np.asarray(patches)
    if patches.shape != (256, 768):
        raise ValueError("Expected one 16x16 DINO patch grid")
    return np.concatenate((patches, rgb_patch_cues(box_crop)), axis=1, dtype=np.float16)


def velocities(positions, valid, times):
    result = np.full_like(positions, np.nan)
    mask = np.zeros(len(valid), dtype=bool)
    observed_times = [time for time in times if time is not None]
    if any(b <= a for a, b in zip(observed_times, observed_times[1:])):
        raise ValueError("Selected source times must be strictly increasing")
    for i in np.flatnonzero(valid):
        terms = []
        if i > 0 and valid[i - 1]:
            dt = (times[i] - times[i - 1]) / 1e6
            terms.append(((positions[i] - positions[i - 1]) / dt, dt))
        if i + 1 < len(valid) and valid[i + 1]:
            dt = (times[i + 1] - times[i]) / 1e6
            terms.append(((positions[i + 1] - positions[i]) / dt, dt))
        if len(terms) == 2:
            (left, dt_left), (right, dt_right) = terms
            result[i] = (dt_right * left + dt_left * right) / (dt_left + dt_right)
        elif terms:
            result[i] = terms[0][0]
        mask[i] = bool(terms)
    return result, mask


def physical_features(arrays, configuration="K+T+R"):
    p, v, ego, ego_v = (arrays[k] for k in ("ped_position", "ped_velocity", "ego_position", "ego_velocity"))
    pm, vm, em, evm = (arrays[k] for k in ("ped_position_valid", "ped_velocity_valid", "ego_pose_valid", "ego_velocity_valid"))
    reference = p[np.flatnonzero(pm)[0]] if pm.any() else np.full(2, np.nan)
    vectors = {"v_ped": (v, vm), "delta_p_ped": (p - reference, pm), "r": (p - ego, pm & em),
               "v_rel": (v - ego_v, vm & evm), "p_ped": (p, pm), "p_ego": (ego, em), "v_ego": (ego_v, evm)}
    values, masks = zip(*(vectors[name] for name in FEATURE_SETS[configuration]))
    return np.concatenate(values, axis=1), np.column_stack(masks)


def normalize(values, flags, statistics):
    mean, scale = (np.asarray(statistics[k], dtype=np.float64) for k in ("mean", "scale"))
    if mean.shape != (values.shape[1],) or scale.shape != mean.shape or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid frozen normalization")
    valid = flags if flags.shape == values.shape else np.repeat(flags, 2, axis=1)
    numerical = np.where(valid, (values - mean) / scale, 0.)
    result = np.concatenate((numerical, flags), axis=1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite model inputs")
    return result


def box_geometry(corners, times, sources):
    corners = np.asarray(corners, dtype=np.float64)
    sources = np.asarray(sources)
    if corners.shape != (len(times), 4) or sources.shape != (len(times),) or not np.isin(sources, [0, 1, 2, 3]).all():
        raise ValueError("Invalid bbox alignment")
    valid = (sources != 0) & np.isfinite(corners).all(axis=1)
    valid &= (corners[:, 2] > corners[:, 0]) & (corners[:, 3] > corners[:, 1])
    values = np.full((len(times), 6), np.nan, dtype=np.float64)
    values[valid, :4] = np.column_stack(((corners[:, 0] + corners[:, 2]) / 2, corners[:, 3],
                                        corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]))[valid]
    speed_valid = np.zeros(len(times), dtype=bool)
    for source in (1, 2, 3):
        speed, mask = velocities(values[:, :2], valid & (sources == source), times)
        values[mask, 4:] = speed[mask]
        speed_valid |= mask
    if not np.isfinite(values[valid, :4]).all() or not np.isfinite(values[speed_valid, 4:]).all():
        raise ValueError("Nonfinite bbox computation")
    return {"bbox_features": values, "bbox_valid": valid, "bbox_velocity_valid": speed_valid,
            "bbox_source": sources.astype(np.uint8)}


def bbox_inputs(arrays, statistics):
    flags = np.column_stack((arrays["bbox_valid"], arrays["bbox_velocity_valid"]))
    values = arrays["bbox_features"]
    masks = np.column_stack((arrays["bbox_valid"], arrays["bbox_valid"], arrays["bbox_velocity_valid"]))
    numeric = normalize(values, masks, statistics)[:, :6]
    return np.concatenate((numeric, flags), axis=1).astype(np.float32)
