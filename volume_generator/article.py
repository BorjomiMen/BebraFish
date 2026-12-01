"""Reproduce the upper-tissue 3D appendix from a local Figure 5l,m HDF5."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .acquisition import Acquisition, write_ome
from .article_geometry import (
    STEM,
    SHOULDER_WIDTH_PX,
    grow_corridor_scene,
    interpolate,
    pack_and_narrow,
    rasterize_slab,
    redistribute,
    sample,
    upper_tissue_distance,
)
from .article_light import intercellular_light, refine_local_light, render_slab
from .zenodo_reference import grow_seed_volume, read_reference
from .soma_growth import load_growth

PRESET = Path(__file__).with_name('article_preset.json')


def archived_slab(archive, index, pixel, shape):
    path = archive / ('scene/slab.npz' if index == 1 else 'z25/slab.npz')
    with np.load(path, allow_pickle=False) as data:
        if not np.allclose(data['pixel_yx_um'], pixel):
            raise ValueError(f'Slab pixel size does not match the reference: {path}')
        labels, z = data['labels'], data['z_positions_um']
    if z.ndim != 1 or len(z) < 2 or not np.isfinite(z).all() or np.any(np.diff(z) <= 0):
        raise ValueError(f'Expected increasing physical depths in {path}')
    if labels.shape != (len(z), *shape):
        raise ValueError(f'Slab shape does not match the reference: {path}')
    return labels, z


def render_plane(
    slab, z, depth, real, target, distances, walls, depths, border, pixel, preset, workers
):
    focal = np.flatnonzero(np.isclose(z, depth, rtol=0, atol=1e-8))
    if len(focal) != 1:
        raise ValueError(f'Expected exactly one focal section at {depth:g} µm.')
    mid = int(focal[0])
    wall = np.stack([interpolate(walls, depths, value) for value in z])
    slab = pack_and_narrow(slab, z, pixel, wall, mid, target)
    image, full, share = render_slab(slab, z, mid, real, target, border, preset, workers)
    light = refine_local_light(image, full, slab, z, mid, real, target, wall[mid], preset)

    clearance = np.minimum.reduce(wall[[0, mid, -1]]) + SHOULDER_WIDTH_PX
    warped, grid, coords, min_jacobian = redistribute(slab, mid, target, clearance)
    corrected = intercellular_light(
        sample(light.astype(np.float32), coords), real, warped[mid], target, wall[mid]
    )
    frame = np.rint(np.clip(corrected, 0, 65535)).astype(np.uint16)
    np.testing.assert_array_equal(frame[STEM], light[STEM])

    closest = int(np.argmin(np.abs(depths - depth)))
    valid, result = restrict_upper_tissue(warped, z, distances, depths, closest, frame, real)
    before = np.unique(warped[mid])
    warped[~valid] = 0
    after = np.unique(warped[mid])
    stats = dict(
        prior_focal_somas=int(np.count_nonzero(before)),
        focal_somas=int(np.count_nonzero(after)),
        removed_focal_ids=np.setdiff1d(before[before > 0], after).tolist(),
        offplane_fraction_before_local_adjustment=share,
        min_jacobian=min_jacobian,
        max_shift_px=float(np.hypot(*(coords - grid)).max()),
    )
    return result, warped, valid, coords - grid, stats


def restrict_upper_tissue(slab, z, distances, depths, index, frame, real):
    """Use the reference in the lateral field and flag the scoring region per Z."""
    valid = np.stack([interpolate(distances, depths, value) >= 16.0 for value in z])
    if valid.shape != slab.shape:
        raise ValueError('The tissue support and label slab use different grids.')
    alpha = np.clip(distances[index] / 16.0, 0.0, 1.0)
    alpha = alpha**2 * (3.0 - 2.0 * alpha)
    result = np.rint(alpha * frame + (1.0 - alpha) * real).astype(np.uint16)
    return valid, result


def run(reference, output, *, archive=None, base_scene=None, workers=1):
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    frames, masks, pixel, step, _, borders = read_reference(reference)
    if frames.shape != (4, 799, 799) or not np.isclose(step, 10.0) or not np.allclose(pixel, 0.315):
        raise ValueError(
            'Expected the four 799×799 planes of fish001 setup0 with XY pitch 0.315 µm.'
        )
    acquisition = Acquisition(len(frames), step / 2.0, step)
    depths = acquisition.depths()
    preset = json.loads(PRESET.read_text())
    distances = np.stack([upper_tissue_distance(target) for target in masks])
    if archive is not None:
        with np.load(archive / 'scene/corridor.npz', allow_pickle=False) as data:
            walls = data['native_signed_distance_px']
            wall_depths = data['native_z_positions_um']
        if walls.shape != frames.shape or not np.allclose(wall_depths, depths):
            raise ValueError('Archived corridor grid does not match the reference.')
    else:
        rng = np.random.default_rng(42)
        if base_scene is None:
            base = grow_seed_volume(masks, pixel, acquisition, rng)
        else:
            base = load_growth(base_scene)
            extent = np.r_[len(frames) * step, np.asarray(frames.shape[1:]) * pixel]
            if not np.allclose(base.tissue_zyx_um, extent):
                raise ValueError('The initial scene and reference have different physical extents.')
        scene, walls = grow_corridor_scene(
            frames, masks, depths, pixel, step, base, np.random.default_rng(42)
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        pending = Path(temp) / 'article'
        pending.mkdir()
        synthetic, report = [], {}
        for index in (1, 2):
            depth = depths[index]
            name = f'z{depth:g}'
            print(f'Rendering {depth:g} µm', flush=True)
            if archive is not None:
                slab, z = archived_slab(archive, index, pixel, frames.shape[1:])
            else:
                z = depth + 0.25 * np.arange(-17, 18)
                wall = np.stack([interpolate(walls, depths, value) for value in z])
                slab = rasterize_slab(scene, z, pixel, wall)
                del wall
            photo, labels, valid, displacement, stats = render_plane(
                slab,
                z,
                depth,
                frames[index],
                masks[index],
                distances,
                walls,
                depths,
                borders[index],
                pixel,
                preset,
                workers,
            )
            del slab
            np.savez_compressed(
                pending / f'slab_{name}.npz',
                labels=labels,
                z_positions_um=z,
                pixel_yx_um=pixel,
                displacement_yx_px=displacement,
                upper_corner_valid=valid,
            )
            write_ome(pending / f'{name}.ome.tif', photo[None], Acquisition(1, depth, step), pixel)
            del labels, valid
            synthetic.append(photo)
            report[name] = stats
            print(f'{name}: {stats["focal_somas"]} focal soma IDs.', flush=True)
        from .article_figures import export

        export(pending, frames[[1, 2]], synthetic, pixel, depths[[1, 2]])
        (pending / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        pending.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument(
        '--archive', type=Path, help='Use the archived article slabs and corridor.'
    )
    geometry.add_argument('--base-scene', type=Path, help='Reuse the initial volumetric scene NPZ.')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive.')
    try:
        run(
            args.reference,
            args.output,
            archive=args.archive,
            base_scene=args.base_scene,
            workers=args.workers,
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
