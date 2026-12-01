"""Weighted placement of soma centers within a plane."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree


def _sample_separated_centers(support, count, spacing, rng, density_weights=None):
    eligible = np.argwhere(support)
    if not len(eligible) or count < 1:
        raise ValueError("No tissue area is available for neuron placement")
    cumulative = None
    if density_weights is not None:
        weights = np.asarray(density_weights)[support]
        if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("Neuron density weights must be finite, nonnegative and nonempty")
        cumulative = np.cumsum(weights, dtype=np.float64)
    centres, bins = [], {}
    for _ in range(max(1000, count * 150)):
        candidate = (int(rng.integers(len(eligible))) if cumulative is None else
                     int(np.searchsorted(cumulative, rng.random() * cumulative[-1], side='right')))
        centre = eligible[candidate].astype(float)
        centre += rng.uniform(-.45, .45, 2)
        key = tuple(np.floor(centre / spacing).astype(int))
        neighbours = [point for a in range(key[0] - 1, key[0] + 2)
                      for b in range(key[1] - 1, key[1] + 2)
                      for point in bins.get((a, b), ())]
        if neighbours and np.min(np.sum((np.asarray(neighbours) - centre) ** 2, axis=1)) < spacing ** 2:
            continue
        centres.append(centre)
        bins.setdefault(key, []).append(centre)
        if len(centres) == count:
            return np.asarray(centres, dtype=np.float32)
    raise RuntimeError(f"Could place only {len(centres)}/{count} candidate soma centers; reduce density or minimum spacing")


def relaxed_centers(support, density, count, seed, iterations=35):
    """Weighted Lloyd relaxation with random jitter: local evenness, no lattice.

    A fixed cloud samples the coarse spatial prior. Each center moves toward
    its Voronoi region's centroid. Projection keeps centers inside support.
    """
    rng = np.random.default_rng(seed)
    pixels = np.argwhere(support)
    weights = density[support].astype(float)
    weights /= weights.sum()
    centers = _sample_separated_centers(support, count, 2.5, rng, density)
    cloud = pixels[rng.choice(len(pixels), size=180000, p=weights)].astype(float)
    cloud += rng.uniform(-.45, .45, cloud.shape)
    _, projection = distance_transform_edt(~support, return_indices=True)
    for _ in range(iterations):
        owner = cKDTree(centers).query(cloud)[1]
        mass = np.bincount(owner, minlength=count)
        updated = np.stack([np.bincount(owner, weights=cloud[:, d], minlength=count)
                            / np.maximum(mass, 1) for d in (0, 1)], axis=1)
        active = mass > 0
        centers[active] = .25*centers[active] + .75*updated[active]
        iy, ix = np.rint(centers).astype(int).T
        outside = ~support[iy, ix]
        centers[outside] = projection[:, iy[outside], ix[outside]].T
    centers += rng.normal(0, .25, centers.shape)
    np.clip(centers, 0, np.asarray(support.shape)-1, out=centers)
    iy, ix = np.rint(centers).astype(int).T
    outside = ~support[iy, ix]
    centers[outside] = projection[:, iy[outside], ix[outside]].T
    return centers.astype(np.float32)
