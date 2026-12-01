"""Read the Figure 5l,m reference and generate the initial soma catalog."""

from dataclasses import replace
import re

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from .soma_growth import (
    GrowthConfig,
    Somata,
    fill_shared_boundaries,
    grow,
    grow_to_shared_boundaries,
)


def read_reference(path):
    import h5py

    images, labels, positions, pitches, borders = [], [], [], [], []
    with h5py.File(path, 'r') as source:
        planes = sorted(k for k in source if re.fullmatch(r'repeat00_tile000_z\d+_950nm', k))
        step = float(source.attrs['z_scan_abs_dz'])
        for name in planes:
            plane = source[name]['preprocessed_data/fish00']
            image = plane['imaging_data_channel0_time_averaged']
            segmentation = plane['cellpose_segmentation']
            ids = segmentation['masks'][:]
            names = segmentation['unit_names'][:]
            images.append(image[:])
            # The export encodes the original background as 9999.
            labels.append(np.where(np.isin(ids, names), ids, 0))
            pitches.append((float(image.attrs['dy']), float(image.attrs['dx'])))
            positions.append(float(image.attrs['position_z']))
            borders.append(int(image.attrs['motion_correction_border_distance']))
    if not images or not np.isfinite(step) or step <= 0:
        raise ValueError('Expected imaging planes and a positive nominal Z step')
    if len(set(pitches)) != 1 or pitches[0][0] != pitches[0][1]:
        raise ValueError('Expected a common square camera pixel size')
    images, labels = np.stack(images), np.stack(labels)
    if images.shape != labels.shape or images.ndim != 3:
        raise ValueError('A mask must share the native image grid of its plane')
    return images, labels, pitches[0], step, np.asarray(positions), borders


def _shape_samples(labels):
    y, x = np.nonzero(labels)
    ids = labels[y, x]
    count = np.bincount(ids)
    keep = np.flatnonzero(count > 0)
    quantiles = np.percentile(count[keep], [5, 95])
    keep = keep[(count[keep] >= quantiles[0]) & (count[keep] <= quantiles[1])]
    area = count[keep]
    cy, cx = [np.bincount(ids, weights=coord)[keep] / area for coord in (y, x)]
    yy = np.bincount(ids, weights=y * y)[keep] / area - cy * cy
    xx = np.bincount(ids, weights=x * x)[keep] / area - cx * cx
    xy = np.bincount(ids, weights=x * y)[keep] / area - cy * cx
    eigenvalues = np.linalg.eigvalsh(np.stack((yy, xy, xy, xx), axis=-1).reshape(-1, 2, 2))
    aspect = np.sqrt(eigenvalues[:, 1] / np.maximum(0.25, eigenvalues[:, 0]))
    return np.sqrt(4 * area / np.pi), np.clip(aspect, 1.0, 2.2)


def _seed_somata(labels, pixel, acquisition, rng, density_scale):
    dy, dx = pixel
    step = acquisition.z_step_um
    tissue = np.r_[len(labels) * step, np.array(labels.shape[1:]) * pixel]
    points, diameters, aspects = [], [], []
    for plane, depth in zip(labels, acquisition.depths()):
        occupancy = plane != 0
        probability = gaussian_filter(occupancy.astype(np.float32), 17.0)
        probability[probability < 0.055] = 0.0
        probability[:10] = probability[-10:] = 0.0
        probability[:, :10] = probability[:, -10:] = 0.0
        cell_count = np.unique(plane[occupancy]).size
        samples = rng.choice(
            plane.size,
            int(3.3 * cell_count * density_scale),
            p=probability.ravel().astype(float) / probability.sum(dtype=float),
        )
        y, x = np.unravel_index(samples, plane.shape)
        z = depth + rng.uniform(-step / 2, step / 2, len(samples))
        points.append(
            np.column_stack((z, (y + rng.random(len(y))) * dy, (x + rng.random(len(x))) * dx))
        )
        diam, aspect = _shape_samples(plane)
        drawn = rng.integers(len(diam), size=len(samples))
        # A random ellipsoid section has on average two thirds of the equatorial area.
        diameters.append(diam[drawn] * dx * np.sqrt(1.5))
        aspects.append(aspect[drawn])
    points = np.concatenate(points)
    diameter, aspect = np.concatenate(diameters), np.concatenate(aspects)
    axial_ratio = 0.88
    axes = (
        np.column_stack(
            (diameter * axial_ratio, diameter / np.sqrt(aspect), diameter * np.sqrt(aspect))
        )
        / 2
    )
    order = rng.permutation(len(points))
    wall = np.minimum(points, tissue - points).min(axis=1)
    allowed = wall > 1.07 * axes.max(axis=1)
    neighbors = cKDTree(points).query_ball_point(points, 2.05)
    kept = []
    for i in order:
        if allowed[i]:
            kept.append(i)
            allowed[neighbors[i]] = False
    if not kept:
        raise ValueError('No somata fit inside the scene')
    n = len(kept)
    angles = np.column_stack((rng.normal(0, 0.15, (n, 2)), rng.uniform(0, np.pi, n)))
    return Somata(
        points[kept],
        4 * np.pi / 3 * np.prod(axes[kept], axis=1),
        aspect[kept],
        np.full(n, axial_ratio),
        angles,
        np.full(n, 0.65),
        np.arange(1, n + 1),
    ), tissue


def _local_fill_map(labels):
    return gaussian_filter((labels > 0).astype(np.float32), (0.0, 14.0, 14.0))


def _local_fill_at(density, centers, pixel, step):
    coordinates = centers / np.r_[step, pixel] - 0.5
    return map_coordinates(density, coordinates.T, order=1, mode='nearest')


def _growth_radius_limit(local_fill):
    return np.interp(local_fill, [0.0, 0.30, 0.56, 0.85, 1.0], [0.76, 0.88, 1.15, 2.2, 2.2])


def _fill_dense_regions(scene, labels, pixel, step):
    density = _local_fill_map(labels)
    local_fill = _local_fill_at(density, scene.centers_zyx_um[-1], pixel, step)
    return grow_to_shared_boundaries(scene, _growth_radius_limit(local_fill))


def _replace_large_somata(scene, labels, pixel, step, split_largest_fraction=0.25):
    centers = scene.centers_zyx_um[-1]
    volumes = scene.volumes_um3[-1]
    density = _local_fill_map(labels)
    local_fill = _local_fill_at(density, centers, pixel, step)
    eligible = local_fill >= 0.65
    if not eligible.any():
        return scene, 0
    cutoff = np.quantile(volumes[eligible], 1.0 - split_largest_fraction)
    large = np.flatnonzero(eligible & (volumes >= cutoff))
    radial = scene.vertices_zyx_um[-1, large] - centers[large, None, :]
    xy = radial[:, :, 1:]
    covariance = xy.transpose(0, 2, 1) @ xy
    major_axis = np.linalg.eigh(covariance)[1][:, :, -1]
    along = np.einsum('nvc,nc->nv', xy, major_axis)
    axial_penalty = 0.6 * np.abs(radial[:, :, 0])
    first = (
        centers[large]
        + 0.52 * radial[np.arange(len(large)), (along - axial_penalty).argmax(axis=1)]
    )
    second = (
        centers[large]
        + 0.52 * radial[np.arange(len(large)), (along + axial_penalty).argmin(axis=1)]
    )

    # Both seeds lie in the original mesh, preferably near the same axial level.
    neighbors = cKDTree(centers)
    keep = np.linalg.norm(first - second, axis=1) >= 1.8
    for point in (first, second):
        distance, index = neighbors.query(point, k=2)
        other_distance = np.where(index[:, 0] == large, distance[:, 1], distance[:, 0])
        keep &= other_distance > 0.95
    large, first, second = large[keep], first[keep], second[keep]
    old = scene.somata
    initial = old.centers_zyx_um.copy()
    initial[large] = first
    updated = centers.copy()
    updated[large] = first
    updated = np.concatenate((updated, second))
    volume, aspect = old.target_volume_um3.copy(), old.aspect_yx.copy()
    volume[large] *= 0.56
    aspect[large] = 1.0 + 0.7 * (aspect[large] - 1.0)
    children = np.arange(int(old.cell_id.max()) + 1, int(old.cell_id.max()) + 1 + len(large))
    somata = Somata(
        np.concatenate((initial, second)),
        np.r_[volume, volume[large]],
        np.r_[aspect, aspect[large]],
        np.r_[old.axial_ratio, old.axial_ratio[large]],
        np.concatenate((old.angles_xyz_rad, old.angles_xyz_rad[large])),
        np.r_[old.stiffness, old.stiffness[large]],
        np.r_[old.cell_id, children],
    )
    local_fill = _local_fill_at(density, updated, pixel, step)
    result = fill_shared_boundaries(
        somata, scene.tissue_zyx_um, updated, _growth_radius_limit(local_fill), smoothing=0.12
    )
    return result, len(large)


def grow_seed_volume(labels, pixel, acquisition, rng):
    """Build the initial volume that supplies somata between focal planes."""
    step = acquisition.z_step_um
    somata, tissue = _seed_somata(labels, pixel, acquisition, rng, 1.0)
    somata = replace(somata, target_volume_um3=somata.target_volume_um3 * 1.24)
    config = GrowthConfig(
        steps=4,
        relaxation_steps=5,
        subdivisions=1,
        mobility=0.5,
        max_shift_um=1.1,
        clearance_um=0.06,
    )
    print(f'Growing {len(somata.cell_id):,} somata', flush=True)
    scene = grow(somata, tissue, deform=True, config=config)
    print('Growing to shared boundaries in dense tissue', flush=True)
    scene = _fill_dense_regions(scene, labels, pixel, step)
    scene, split_count = _replace_large_somata(scene, labels, pixel, step, 0.62)
    print(f'Repacked {split_count:,} large somata with an additional seed', flush=True)
    return scene
