"""Render optical tiles from a grown soma scene."""
from dataclasses import fields, replace

import numpy as np

from .growth_photometry import render_growth
from .soma_growth import Growth, Somata


def _tile_scene(scene, lo, hi, selected):
    shift = np.r_[0., lo]
    source = scene.somata
    somata = Somata(*(getattr(source, field.name)[selected] for field in fields(source)))
    somata = replace(somata, centers_zyx_um=somata.centers_zyx_um - shift)
    return Growth(somata, np.r_[scene.tissue_zyx_um[0], hi-lo], scene.faces, scene.scale[-1:],
                  scene.centers_zyx_um[-1:, selected] - shift,
                  scene.vertices_zyx_um[-1:, selected] - shift, scene.volumes_um3[-1:, selected])


def render_tiled(scene, depths, pixel, optics, *, tile_size=192, cell_gain=None):
    """Rasterize optical tiles with halos and stitch their disjoint camera regions."""
    lo = scene.vertices_zyx_um[-1, :, :, 1:].min(axis=1)
    hi = scene.vertices_zyx_um[-1, :, :, 1:].max(axis=1)
    pitch = np.asarray(pixel)
    if not np.allclose(pitch / optics.internal_pitch_um, np.rint(pitch / optics.internal_pitch_um)):
        raise ValueError('Camera pixels must be integer multiples of the optical sampling pitch')
    height, width = np.rint(scene.tissue_zyx_um[1:] / pitch).astype(int)
    if cell_gain is not None:
        cell_gain = np.asarray(cell_gain)
        if cell_gain.shape != scene.somata.cell_id.shape:
            raise ValueError('Expected one emission gain per soma')
    halo_um = (4 * max(optics.psf_sigma_zyx_um[1:]) + 4 * optics.shell_sigma_um
               + optics.shell_inset_um + 3 * optics.internal_pitch_um)
    halo = np.ceil(halo_um / pitch).astype(int)
    signal = np.full((len(depths), height, width), optics.background_adu, dtype=np.float32)
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            core = np.array([y, x])
            end = np.minimum(core + tile_size, (height, width))
            start = np.maximum(core - halo, 0)
            stop = np.minimum(end + halo, (height, width))
            lower, upper = start * pitch, stop * pitch
            selected = np.all((hi >= lower) & (lo <= upper), axis=1)
            if selected.any():
                tile = _tile_scene(scene, lower, upper, selected)
                tile_gain = None if cell_gain is None else cell_gain[selected]
                image, _ = render_growth(tile, depths, pixel, optics=optics, cell_gain=tile_gain)
                source = tuple(slice(a, b) for a, b in zip(core - start, end - start))
                target = tuple(slice(a, b) for a, b in zip(core, end))
                signal[(slice(None), *target)] = image[(slice(None), *source)]
    return signal
