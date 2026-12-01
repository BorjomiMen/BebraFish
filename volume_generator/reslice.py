"""Sample a saved soma scene on a new depth grid with consistent IDs."""
import argparse
from pathlib import Path

import numpy as np

from .acquisition import Acquisition
from .close_contact_gaps import close_dense_gaps, load_gap_fill
from .soma_growth import load_growth, rasterize, save_masks
from .soma_id_matching import remap_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--n-planes', required=True, type=int)
    parser.add_argument('--z-start-um', required=True, type=float)
    parser.add_argument('--z-step-um', required=True, type=float)
    parser.add_argument('--pixel-um', required=True, type=float)
    parser.add_argument('--dense-gap-fill', type=Path)
    parser.add_argument('--soma-id-map', type=Path)
    args = parser.parse_args()
    try:
        scene = load_growth(args.scene)
        acquisition = Acquisition(args.n_planes, args.z_start_um, args.z_step_um)
        masks = rasterize(scene, acquisition.depths(), (args.pixel_um, args.pixel_um))
        if args.dense_gap_fill is not None:
            masks = close_dense_gaps(scene, masks, load_gap_fill(args.dense_gap_fill))
        if args.soma_id_map is not None:
            with np.load(args.soma_id_map, allow_pickle=False) as mapping:
                masks = remap_ids(masks, mapping['source_cell_id'], mapping['owner_cell_id'])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('xb') as stream:
            save_masks(stream, masks)
    except (ValueError, OSError, IndexError) as exc:
        parser.error(str(exc))
    print(f'{masks.shape_zyx} ZYX, {len(masks.cell_id)} IDs')


if __name__ == '__main__':
    main()
