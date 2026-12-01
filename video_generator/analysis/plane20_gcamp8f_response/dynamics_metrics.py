"""Spatial correlation and photometric summaries used to fit video dynamics."""
import numpy as np
from scipy.spatial.distance import pdist

from calibrate_flash_dynamics import median_center


DISTANCE_EDGES = (0, 10, 20, 35, 50, 75, 100, 150, 200)
PARAMETERS = ('positive_soma_gain', 'peak_compression', 'common_soma_gain', 'regional_soma_gain',
              'diffuse_gain', 'static_gain', 'static_offset_adu')


def spatial_pairs(centers, rng):
    distance = pdist(centers)
    left, right = np.triu_indices(len(centers), k=1)
    samples = []
    for lo, hi in zip(DISTANCE_EDGES[:-1], DISTANCE_EDGES[1:]):
        available = np.flatnonzero((distance >= lo) & (distance < hi))
        samples.append(rng.choice(available, min(len(available), 300), replace=False))
    return [(left[indices], right[indices]) for indices in samples]


def training_statistics(tiles, rois, pixels, pairs, blocks, low, high, photometry_selection=None):
    tile_delta = median_center(tiles)
    roi_delta = median_center(rois)
    relative = roi_delta / np.median(rois, axis=0)
    amplitude = np.quantile(rois, .95, axis=0) - np.median(rois, axis=0)
    flash = np.quantile(tile_delta, .9, axis=1)
    synchronous = np.quantile(relative, .99, axis=1)
    # With equal weights for windows, one unusually bright burst cannot set all the gains.
    typical_flash = np.median([np.quantile(flash[block], .9) for block in blocks])
    typical_synchrony = np.median([np.quantile(synchronous[block], .9) for block in blocks])
    residual = relative - np.median(relative, axis=1, keepdims=True)
    centered = residual - residual.mean(axis=0)
    centered /= np.maximum(np.linalg.norm(centered, axis=0), 1e-6)
    correlation = [np.median(np.sum(centered[:, a] * centered[:, b], axis=0)) if len(a) else np.nan
                   for a, b in pairs]
    if photometry_selection is not None:
        pixels = pixels[photometry_selection]
    shown = pixels.clip(low, high)
    return np.r_[np.quantile(amplitude, [.25, .5, .75, .9]), np.quantile(flash, [.75, .9, .97]),
                 typical_flash, np.quantile(synchronous, [.8, .95]), typical_synchrony, correlation,
                 shown.mean(), shown.std(), np.quantile(shown, [.5, .9, .98]),
                 100*np.mean(pixels <= low), 100*np.mean(pixels >= high)]
