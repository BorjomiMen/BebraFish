"""Acquisition coordinates and physically calibrated OME-TIFF export."""
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import tifffile


@dataclass(frozen=True)
class Acquisition:
    n_planes: int = 31
    z_start_um: float = 0.
    z_step_um: float = 10.

    def depths(self):
        if (isinstance(self.n_planes, bool)
                or not isinstance(self.n_planes, (int, np.integer)) or self.n_planes < 1):
            raise ValueError('n_planes must be a positive integer')
        if not np.isfinite(self.z_start_um) or not np.isfinite(self.z_step_um) or self.z_step_um <= 0:
            raise ValueError('z_start_um must be finite and z_step_um finite and positive')
        # Match decimal depths exactly across acquisition grids.
        start, step = Decimal(str(self.z_start_um)), Decimal(str(self.z_step_um))
        z = np.fromiter((float(start + k * step) for k in range(self.n_planes)),
                        dtype=np.float64, count=self.n_planes)
        if not np.isfinite(z).all() or np.any(np.diff(z) <= 0):
            raise ValueError('Z positions must be finite and strictly increasing')
        return z


def write_ome(path, image, acquisition, pixel_yx_um):
    dy, dx = pixel_yx_um
    units = {'PhysicalSizeXUnit': 'µm', 'PhysicalSizeYUnit': 'µm', 'PhysicalSizeZUnit': 'µm'}
    depths = acquisition.depths()
    tifffile.imwrite(
        path, image, ome=True, photometric='minisblack',
        metadata=dict(axes='ZYX', PhysicalSizeX=dx, PhysicalSizeY=dy,
                      PhysicalSizeZ=acquisition.z_step_um,
                      Plane={'PositionZ': depths.tolist(), 'PositionZUnit': ['µm'] * len(depths)}, **units),
    )
