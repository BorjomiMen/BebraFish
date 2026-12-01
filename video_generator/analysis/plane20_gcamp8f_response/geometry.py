"""Create the static scene used by the video photometry model."""
import hashlib
import json
from pathlib import Path
from functools import partial

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from simcalc_zebrafish_pipeline.empirical_morphology import build_empirical_scene
from simcalc_zebrafish_pipeline.soma_shell_model import sample_angular_coefficients, sample_morphology, shell_patch
from training.plane20.generate_median import AXES, pack
from training.plane20.photometry import cell_amplitudes, effective_blur, smooth_gain_field
from training.plane20.placement import relaxed_centers


def generate_video_scene(job, profile_path):
    split, index, seed, output = job
    with np.load(profile_path) as source:
        profile = {key: source[key] for key in source.files}
    config = json.loads(str(profile['median_config']))
    settings = json.loads(str(profile['settings_json']))['selected'] | dict(
        ring_fraction=1., ring_center_fill=0., blur_px=.6)
    rng = np.random.default_rng(seed)
    packing, morphology, thinning, spatial, brightness, angular_seed, focus, _ = rng.integers(2**32, size=8)
    tissue = profile['tissue'].astype(bool)
    allowed = profile['neuron_support'].astype(bool)
    distance = distance_transform_edt(allowed)
    support = distance_transform_edt(tissue) > 1.5*settings['sigma_px']
    centers = relaxed_centers(support, profile['density'], config.get('packing_count', 6830), packing)
    geom = sample_morphology(json.loads(str(profile['morphology_json'])), len(centers), morphology)
    shape_gain = np.sqrt(config['aspect_scale'])
    geom['major_axis_px'] *= config['size_scale']*shape_gain
    geom['minor_axis_px'] *= config['size_scale']/shape_gain
    geom['minor_axis_px'] = np.minimum(geom['major_axis_px'], geom['minor_axis_px'])
    keep = pack(centers, geom, distance, config['count'], np.random.default_rng(thinning))
    centers, geom = centers[keep], {key: geom[key][keep] for key in AXES}
    field = smooth_gain_field(tissue.shape, 27.93, spatial)
    amplitudes = cell_amplitudes(field, centers, .55, .35, brightness)
    angular = .5*sample_angular_coefficients(len(centers), angular_seed)
    mixture = 1/(1+np.exp(-1.5*smooth_gain_field(tissue.shape, 40, focus)))
    ones = np.ones(tissue.shape, np.float32)
    scene = build_empirical_scene(dict(tissue=allowed, tissue_field=ones, cell_gain=ones),
        settings, centers, None, seed, geometry=geom, angular_coefficients=angular,
        amplitudes=amplitudes*.36/(config['width']*config['peak']),
        patch_renderer=partial(shell_patch, width=config['width'], peak_radius=config['peak']))
    cells = (effective_blur(scene['signal'], .2, .8, mixture)*profile['normalizer']
             *np.clip(distance/2, 0, 1)*config['amplitude']).astype(np.float32)
    background = np.maximum(profile['median_envelope']-gaussian_filter(cells, 12), config['density_floor'])
    image = np.rint(np.clip(background+cells, 0, 65535)).astype(np.uint16)
    relative = Path(split)/f'scene_{index:05d}.npz'
    path = Path(output)/relative
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, image=image, centers=centers, **geom,
        instance_offsets=scene['instance_offsets'], instance_pixel_index=scene['instance_pixel_index'],
        seed=np.uint64(seed))
    return dict(split=split, index=index, seed=seed, cells=len(centers), path=relative.as_posix(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                renders=['baseline'])
