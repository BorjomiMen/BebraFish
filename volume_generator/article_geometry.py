"""Grow and refine the reference-conditioned article masks."""

from dataclasses import replace
from functools import partial

import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    label,
    map_coordinates,
    maximum_filter,
    minimum_filter,
)
from scipy.spatial import cKDTree

from .soma_growth import Somata, fill_shared_boundaries, rasterize

STEM = np.s_[458:642, 341:525]
SHOULDER_WIDTH_PX = 5.0


BRANCHES = (
    (
        1,
        [
            (474, 45),
            (455, 100),
            (431, 165),
            (411, 215),
            (377, 280),
            (350, 335),
            (325, 395),
            (333, 440),
        ],
    ),
    (
        1,
        [
            (333, 440),
            (329, 483),
            (347, 530),
            (367, 575),
            (396, 625),
            (421, 675),
            (443, 728),
            (452, 754),
        ],
    ),
    (0, [(330, 438), (396, 436), (465, 433), (533, 430), (610, 431), (683, 436), (752, 442)]),
)


def _trace(image, foreground, axis, landmarks):
    pts = np.array(landmarks)
    coords = np.arange(pts[0, axis], pts[-1, axis] + 1)
    nominal = np.interp(coords, pts[:, axis], pts[:, 1 - axis])
    shifts = np.arange(-25, 26)
    options = np.rint(nominal[:, None]).astype(int) + shifts
    grid = np.broadcast_to(coords[:, None], options.shape)
    positions = (grid, options) if axis == 0 else (options, grid)
    data = image[positions]
    cost = (data - np.median(data, axis=1, keepdims=True)) / 28.0 + 1.6 * foreground[positions]
    cost += 0.38 * (shifts / 25.0) ** 2
    transition = 0.16 * np.abs(shifts[:, None] - shifts[None, :]) ** 2
    back = np.zeros_like(options)
    score = cost[0]
    for i in range(1, len(coords)):
        links = score[:, None] + transition
        back[i] = links.argmin(axis=0)
        score = links[back[i], np.arange(len(shifts))] + cost[i]
    path = np.empty(len(coords), dtype=int)
    path[-1] = int(score.argmin())
    for i in range(len(coords) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    traced = options[np.arange(len(coords)), path]
    return (coords, traced) if axis == 0 else (traced, coords)


def _corridor_distances(images, reference):
    native = []
    sideways = np.arange(34)
    for frame, masks in zip(images, reference):
        image = gaussian_filter(frame.astype(np.float32), 3.0)
        foreground = gaussian_filter((masks > 0).astype(np.float32), 3.0)
        excluded = np.zeros(image.shape, dtype=bool)
        for axis, landmarks in BRANCHES:
            trace = _trace(image, foreground, axis, landmarks)
            for sign in (-1, 1):
                cross = np.clip(
                    trace[1 - axis][:, None] + sign * sideways, 0, image.shape[1 - axis] - 1
                )
                along = np.broadcast_to(trace[axis][:, None], cross.shape)
                yy, xx = (along, cross) if axis == 0 else (cross, along)
                brightness = image[yy, xx]
                margin = np.percentile(brightness[:, 17:], 75, axis=1)
                threshold = brightness[:, 0] + 0.58 * np.maximum(margin - brightness[:, 0], 18.0)
                detected = (brightness >= threshold[:, None]) & (sideways >= 6)
                half_width = np.where(detected.any(axis=1), detected.argmax(axis=1), 24)
                half_width = gaussian_filter1d(np.clip(half_width, 7, 25).astype(float), 6.0)
                use = sideways[None] <= half_width[:, None]
                excluded[yy[use], xx[use]] = True
        native.append(
            (distance_transform_edt(~excluded) - distance_transform_edt(excluded)).astype(
                np.float32
            )
        )
    return np.stack(native)


def _sample_wall(points, signed, pixel, origin, step):
    ijk = points / np.r_[step, pixel] - np.r_[origin / step, 0.5, 0.5]
    flat = map_coordinates(signed, np.moveaxis(ijk, -1, 0).reshape(3, -1), order=1, mode='nearest')
    return flat.reshape(points.shape[:-1])


def _move_seeds(centers, wall, pixel):
    result = centers.copy()
    blocked = np.flatnonzero(wall(centers) < 1.8)
    tree = cKDTree(centers)
    yy, xx = np.mgrid[-34:35, -34:35]
    shift = np.column_stack((np.zeros(yy.size), yy.ravel() * pixel[0], xx.ravel() * pixel[1]))
    shift = shift[np.argsort(np.sum(shift**2, axis=1), kind='stable')]
    moved = list()
    for i in blocked:
        origin = centers[i]
        close = set(tree.query_ball_point(origin, 18.0)) | set(moved)
        close.discard(i)
        choices = origin + shift
        choices = choices[wall(choices) >= 1.8]
        for point in choices:
            if np.all(np.linalg.norm(result[list(close)] - point, axis=1) >= 0.90):
                result[i] = point
                moved.append(int(i))
                break
        else:
            raise ValueError(f'No free placement near the wall for seed index {i}')
    return result, moved


def _cap_rays(centers, rays, wall, near_wall):
    result = np.ones(rays.shape[:2])
    close = np.flatnonzero(near_wall(centers) < np.linalg.norm(rays, axis=2).max(axis=1) + 0.5)
    scale = np.arange(1, 101) / 100.0
    for start in range(0, len(close), 96):
        sel = close[start : start + 96]
        loc = centers[sel, None, None, :] + rays[sel, :, None, :] * scale[None, None, :, None]
        crossed = wall(loc) <= 0.55
        result[sel] = np.where(
            crossed.any(axis=-1), np.maximum(0.01, crossed.argmax(axis=-1) / 100.0), 1.0
        )
    return result


def _sample_centers(frame, depth, counts, pixel, rng, wall, min_spacing):
    density = gaussian_filter((frame > 0).astype(np.float32), 17.0)
    accepted = np.empty((0, 2))
    for row, col in np.argwhere(counts > 0):
        origin = np.array([row, col]) * 100
        stop = np.minimum(origin + 100, frame.shape)
        points = np.indices(tuple(stop - origin)).reshape(2, -1).T + origin
        physical = (points + 0.5) * pixel
        good = wall(np.column_stack((np.full(len(points), depth), physical))) >= 2.5
        good &= density[tuple(points.T)] > 0.06
        points = points[good]
        weights = density[tuple(points.T)].astype(float)
        n = counts[row, col]
        order = rng.choice(len(points), len(points), replace=False, p=weights / weights.sum())
        adjacent = accepted[np.all((accepted >= origin - 9) & (accepted <= stop + 9), axis=1)]
        for spacing in np.unique([min_spacing, min(2.1, min_spacing)])[::-1]:
            chosen = []
            neighbors = adjacent
            for point in points[order] + 0.5:
                if np.all(np.sum(((neighbors - point) * pixel) ** 2, axis=1) >= spacing**2):
                    chosen.append(point)
                    neighbors = np.vstack((neighbors, point))
                    if len(chosen) == n:
                        break
            if len(chosen) == n:
                break
        if len(chosen) != n:
            raise ValueError(f'Insufficient permitted seeds for window {(row, col)}')
        accepted = np.vstack((accepted, chosen))
    return accepted


def _reference_measurements(frame):
    y, x = np.nonzero(frame)
    ids = frame[y, x]
    count = np.bincount(ids)
    active = np.flatnonzero(count)
    cy, cx = (np.bincount(ids, weights=v)[active] / count[active] for v in (y, x))
    return np.column_stack((cy, cx)) + 0.5, count[active]


def _count_grid(yx, shape):
    return np.histogram2d(*yx.T, bins=[np.r_[np.arange(0, size, 100), size] for size in shape])[0]


def _place_centers(reference, depths, pixel, old, rng, *, sampler, diameter_cap):
    points, volumes, aspects, offsets = [], [], [], []
    for frame, depth in zip(reference, depths):
        anchor, area = _reference_measurements(frame)
        candidate = sampler(frame, depth, _count_grid(anchor, frame.shape).astype(int), pixel, rng)
        windows = (anchor // 100).astype(int)
        order = np.lexsort((windows[:, 1], windows[:, 0]))
        candidate = candidate[np.argsort(order)]
        z = depth + rng.uniform(-0.42, 0.42, len(anchor))
        points.append(np.column_stack((z, candidate * pixel)))
        window = (anchor // 100).astype(int)
        tiles, assignment = np.unique(window, axis=0, return_inverse=True)
        for i in range(len(tiles)):
            take = np.flatnonzero(assignment == i)
            area[take] = rng.permutation(area[take])
        diameter = np.clip(2.0 * np.sqrt(area * np.prod(pixel) / np.pi), 2.0, diameter_cap)
        volumes.append(4 * np.pi / 3 * 0.88 * (diameter * 0.57) ** 3)
        aspects.append(rng.choice(old.somata.aspect_yx, len(anchor)))
        offsets.append(len(anchor))
    focal = np.concatenate(points)
    previous = old.centers_zyx_um[-1]
    distance_z = np.min(np.abs(previous[:, None, 0] - depths), axis=1)
    near, _ = cKDTree(focal).query(previous)
    keep = (distance_z >= 2.85) & (near >= 2.35)
    between = previous[keep]
    n = len(focal)
    centers = np.concatenate((focal, between))
    variance = np.column_stack((rng.normal(0.0, 0.15, (n, 2)), rng.uniform(0.0, np.pi, n)))
    somata = Somata(
        centers,
        np.r_[np.concatenate(volumes), old.somata.target_volume_um3[keep]],
        np.r_[np.concatenate(aspects), old.somata.aspect_yx[keep]],
        np.r_[np.full(n, 0.88), old.somata.axial_ratio[keep]],
        np.concatenate((variance, old.somata.angles_xyz_rad[keep])),
        np.r_[np.full(n, 0.65), old.somata.stiffness[keep]],
        np.arange(1, len(centers) + 1),
    )
    limits = np.ones(len(centers))
    limits[n:] = np.minimum(
        0.9, 0.94 * distance_z[keep] / somata.free_axes_zyx_um()[n:].max(axis=1)
    )
    return somata, limits, np.cumsum([0, *offsets]), keep


def interpolate(stack, depths, depth):
    lower = int(np.clip(np.searchsorted(depths, depth) - 1, 0, len(depths) - 2))
    t = np.clip((depth - depths[lower]) / (depths[lower + 1] - depths[lower]), 0.0, 1.0)
    return (1 - t) * stack[lower] + t * stack[lower + 1]


def pack(labels, allowed, pitch, *, max_reach=0.73, between_somas=True):
    result = labels.copy()
    probe = max(1.0, max_reach)
    radius = np.ceil(probe / np.asarray(pitch)).astype(int)
    if between_somas:
        offsets = np.ogrid[tuple(slice(-r, r + 1) for r in radius)]
        footprint = (
            sum((offset * spacing) ** 2 for offset, spacing in zip(offsets, pitch)) <= probe**2
        )
    sentinel = np.iinfo(labels.dtype).max
    side = 96
    margin = max(radius) + 3
    for y in range(0, labels.shape[1], side):
        for x in range(0, labels.shape[2], side):
            y1, x1 = min(y + side, labels.shape[1]), min(x + side, labels.shape[2])
            yp, xp = max(0, y - margin), max(0, x - margin)
            tile = np.s_[:, yp : y1 + margin, xp : x1 + margin]
            source = labels[tile]
            can_fill = allowed[tile] & (source == 0)
            if not can_fill.any():
                continue
            if between_somas:
                high = maximum_filter(source, footprint=footprint, mode='constant', cval=0)
                low = minimum_filter(
                    np.where(source > 0, source, sentinel),
                    footprint=footprint,
                    mode='constant',
                    cval=int(sentinel),
                )
                can_fill &= low < high
                if not can_fill.any():
                    continue
            distance, indices = distance_transform_edt(
                source == 0, sampling=pitch, return_indices=True
            )
            nearest = source[tuple(indices)]
            can_fill &= distance <= max_reach
            grown = source.copy()
            for _ in range(int(np.ceil(max_reach / min(pitch)))):
                padded = np.pad(grown, 1)
                touches = (
                    (padded[:-2, 1:-1, 1:-1] == nearest)
                    | (padded[2:, 1:-1, 1:-1] == nearest)
                    | (padded[1:-1, :-2, 1:-1] == nearest)
                    | (padded[1:-1, 2:, 1:-1] == nearest)
                    | (padded[1:-1, 1:-1, :-2] == nearest)
                    | (padded[1:-1, 1:-1, 2:] == nearest)
                )
                grown[can_fill & touches] = nearest[can_fill & touches]
            result[:, y:y1, x:x1] = grown[:, y - yp : y1 - yp, x - xp : x1 - xp]
    np.testing.assert_array_equal(result[labels > 0], labels[labels > 0])
    assert not np.any((result != labels) & ~allowed)
    return result


def sample(field, coords, order=1):
    return map_coordinates(field, coords, order=order, mode='nearest', prefilter=False)


def coordinates(labels, target, clearance):
    grid = np.indices(labels.shape, dtype=np.float32)
    coords = grid.copy()
    # Protect the accepted stem crop and the anatomical corridor on all planes.
    editable = np.ones(labels.shape, dtype=bool)
    editable[STEM] = False
    gate = np.clip(distance_transform_edt(editable) / 12.0, 0.0, 1.0)
    gate *= np.clip(clearance / 9.0, 0.0, 1.0)
    coverage = gaussian_filter((target > 0).astype(np.float32), 15.0)
    gate *= np.clip((coverage - 0.08) / 0.20, 0.0, 1.0)
    occupancy = (labels > 0).astype(np.float32)
    for scale, steps in ((9.0, 18), (5.0, 16), (3.5, 9)):
        goal = gaussian_filter((target > 0).astype(np.float32), scale)
        for _ in range(steps):
            current = gaussian_filter(sample(occupancy, coords), scale)
            difference = goal - current
            dy, dx = np.gradient(current)
            norm = np.sqrt(dy**2 + dx**2 + (difference / scale) ** 2 + 0.00008)
            increment = [gate * gaussian_filter(difference * v / norm**2, 3.0) for v in (dy, dx)]
            length = np.maximum(1.0, np.hypot(*increment) / 0.72)
            increment = np.array(increment) / length
            for _ in range(10):
                step = grid + increment
                proposed = step + np.stack([sample(c - g, step) for c, g in zip(coords, grid)])
                yy, yx = np.gradient(proposed[0])
                xy, xx = np.gradient(proposed[1])
                bad = yy * xx - yx * xy < 0.22
                if not np.any(bad):
                    coords = proposed
                    break
                # Attenuate only where cells would be compressed excessively.
                increment *= np.clip(distance_transform_edt(~bad) / 6.0, 0.0, 1.0)
    # Apply only the common displacement of a neighborhood. Microscopic
    # deformations from matching binary occupancy would distort the soma shapes.
    displacement = np.stack([gaussian_filter(c - g, 8.0) for c, g in zip(coords, grid)])
    magnitude = np.maximum(np.hypot(*displacement), 0.001)
    displacement *= 5.0 * np.tanh(magnitude / 5.0) / magnitude
    margin = np.minimum.reduce(
        [grid[0], grid[1], labels.shape[0] - 1 - grid[0], labels.shape[1] - 1 - grid[1]]
    )
    displacement *= gate * np.clip((margin - 15.0) / 15.0, 0.0, 1.0)
    coords = grid + displacement
    return grid, coords


def upper_tissue_distance(labels):
    # Reject isolated segmented objects in the lateral tissue. Follow the
    # outer left/right limits only, retaining the dark midline corridor.
    density = gaussian_filter((labels > 0).astype(np.float32), 12.0)
    groups, _ = label(density > 0.16)
    counts = np.bincount(groups.ravel())
    counts[0] = 0
    central = groups == counts.argmax()
    height, width = central.shape
    rows = np.arange(height)
    valid = np.flatnonzero(central.any(axis=1))
    left = np.interp(rows, valid, central[valid].argmax(axis=1))
    right = np.interp(rows, valid, width - 1 - central[valid, ::-1].argmax(axis=1))
    # Below the upper lateral structures the original field is fully retained.
    release = np.clip((rows - 310.0) / 54.0, 0.0, 1.0)
    release = release**2 * (3.0 - 2.0 * release)
    left = (1.0 - release) * gaussian_filter1d(left, 5.0) - release * 40.0
    right = (1.0 - release) * gaussian_filter1d(right, 5.0) + release * (width + 40.0)
    x = np.arange(width)
    inside = (x >= left[:, None]) & (x <= right[:, None])
    return (distance_transform_edt(inside) - distance_transform_edt(~inside)).astype(np.float32)


def grow_corridor_scene(frames, masks, depths, pixel, step, base, rng):
    signed = _corridor_distances(frames, masks)
    pixel = np.asarray(pixel)
    wall = partial(_sample_wall, signed=signed, pixel=pixel, origin=depths[0], step=step)
    projected = distance_transform_edt((signed > 0).all(axis=0), sampling=pixel)

    def near_wall(centers):
        return map_coordinates(
            projected, centers[:, 1:].T / pixel[:, None] - 0.5, order=1, mode='nearest'
        )

    original, radius, offsets, _ = _place_centers(
        masks,
        depths,
        pixel,
        base,
        rng,
        sampler=partial(_sample_centers, wall=wall, min_spacing=2.35),
        diameter_cap=5.4,
    )
    for frame, lo, hi in zip(masks, offsets[:-1], offsets[1:]):
        density = gaussian_filter((frame > 0).astype(np.float32), 18.0)
        yx = original.centers_zyx_um[lo:hi, 1:] / pixel - 0.5
        local = map_coordinates(density, yx.T, order=1, mode='nearest')
        radius[lo:hi] *= 1.0 + 0.23 * np.clip((local - 0.42) / 0.42, 0.0, 1.0)
    centers, moved = _move_seeds(original.centers_zyx_um, wall, pixel)
    print(
        f'Growing {len(centers)} somata around the corridor ({len(moved)} seeds moved).', flush=True
    )
    growth = fill_shared_boundaries(
        replace(original, centers_zyx_um=centers),
        base.tissue_zyx_um,
        centers,
        radius,
        subdivisions=1,
        smoothing=0.12,
        wall_caps=partial(_cap_rays, wall=wall, near_wall=near_wall),
    )
    return growth, signed


def rasterize_slab(scene, z, pixel, wall):
    masks = rasterize(scene, z, pixel)
    if np.any(masks.occupancy() > 1):
        raise ValueError('The article renderer requires disjoint soma masks.')
    labels = np.zeros(masks.shape_zyx, dtype=np.uint32)
    labels.flat[masks.instance_voxel_index] = np.repeat(
        masks.cell_id, np.diff(masks.instance_offsets)
    )
    labels[wall <= 0.0] = 0
    return labels


def pack_and_narrow(labels, z, pixel, wall, focal_index, target):
    density = gaussian_filter((target > 0).astype(np.float32), 24.0)
    current = gaussian_filter((labels[focal_index] > 0).astype(np.float32), 24.0)
    allowed = (wall > 1.0) & (density > 0.64) & (density - current > 0.05)
    pitch = (float(z[1] - z[0]), *pixel)
    packed = pack(labels, allowed, pitch)
    narrowed = wall + SHOULDER_WIDTH_PX
    shoulder = gaussian_filter((target > 0).astype(np.float32), 5.0) > 0.18
    allowed = (wall <= 0.0) & (narrowed > 0.0) & shoulder
    refined = pack(packed, allowed, pitch, max_reach=1.65, between_somas=False)
    assert not refined[narrowed <= 0.0].any()
    return refined


def redistribute(slab, mid, target, clearance):
    grid, coords = coordinates(slab[mid], target, clearance)
    # Back off globally if a discrete Jacobian approaches zero.
    for _ in range(10):
        yy, yx = np.gradient(coords[0])
        xy, xx = np.gradient(coords[1])
        determinant = yy * xx - yx * xy
        if determinant.min() > 0.15:
            break
        coords = grid + 0.9 * (coords - grid)
    assert determinant.min() > 0.15
    warped = np.stack([sample(section, coords, 0) for section in slab])
    # Subpixel sections at the slab ends can disappear under nearest-
    # neighbor sampling. Anchor their original footprints before resampling.
    all_ids = np.unique(slab)
    for _ in range(4):
        missing = np.setdiff1d(all_ids, np.unique(warped))
        if not missing.size:
            break
        anchors = np.isin(slab, missing).any(axis=0)
        taper = np.clip(distance_transform_edt(~anchors) / 22.0, 0.0, 1.0)
        coords = grid + (coords - grid) * taper
        warped = np.stack([sample(section, coords, 0) for section in slab])
    np.testing.assert_array_equal(np.unique(warped), all_ids)
    yy, yx = np.gradient(coords[0])
    xy, xx = np.gradient(coords[1])
    determinant = yy * xx - yx * xy
    assert determinant.min() > 0.0
    np.testing.assert_array_equal(warped[:, STEM[0], STEM[1]], slab[:, STEM[0], STEM[1]])
    return warped, grid, coords, float(determinant.min())
