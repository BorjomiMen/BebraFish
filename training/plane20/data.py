"""Load scenes and sample deterministic crops in native YX coordinates."""
from pathlib import Path
import numpy as np


def normalize(image):
    lo, hi = np.percentile(image, [5, 95])
    return np.clip((image.astype(np.float32)-lo)/max(hi-lo, 1e-6), 0, 1).astype(np.float32)


class CropSource:
    """Deterministic scene-disjoint crops; negative tissue/background included."""
    def __init__(self, directory, split, seed, size=128, halo=16, keep_scenes=False):
        self.paths = sorted((Path(directory)/split).glob('*.npz'))
        if not self.paths:
            raise ValueError(f'No scenes in {directory}/{split}')
        self.seed, self.size, self.halo = seed, size, halo
        self.cache = {}
        self.keep_scenes = keep_scenes

    def crop(self, index):
        """Return the common normalized crop, scene and native origin without targets."""
        image, scene, origin, _ = self.raw_crop(index)
        return normalize(image), scene, origin

    def raw_crop(self, index):
        """Return the unnormalized crop, scene, native origin and scene path."""
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(index)]))
        path = self.paths[int(rng.integers(len(self.paths)))]
        if path not in self.cache:
            if not self.keep_scenes and len(self.cache) >= 8:
                self.cache.pop(next(iter(self.cache)))
            with np.load(path) as z:
                self.cache[path] = {k: z[k] for k in
                    ('image', 'centers', 'major_axis_px', 'minor_axis_px', 'orientation_deg')}
                if 'sampling_centers' in z:
                    self.cache[path]['sampling_centers'] = z['sampling_centers']
                if 'image_structured' in z:
                    structured = z['image_structured']
                    if structured.shape != self.cache[path]['image'].shape:
                        raise ValueError(f'Render shape mismatch in {path}')
                    self.cache[path]['image_structured'] = structured
        scene = self.cache[path]
        h, w = scene['image'].shape
        # 80% tissue-oriented samples, 20% uniformly sampled including background.
        for _ in range(32):
            y, x = int(rng.integers(h-self.size+1)), int(rng.integers(w-self.size+1))
            centers = scene.get('sampling_centers', scene['centers']) - [y, x]
            n = np.sum(np.all((centers >= self.halo) & (centers < self.size-self.halo), axis=1))
            if index % 5 == 0 or n >= 8:
                break
        # Alternating sample indices balance the two styles without sharing
        # anatomy across splits between datasets.
        render = 'image_structured' if index % 2 and 'image_structured' in scene else 'image'
        image = scene[render][y:y+self.size, x:x+self.size]
        return image, scene, (y, x), path
