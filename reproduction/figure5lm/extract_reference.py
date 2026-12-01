"""Export the Figure 5l,m plane used in the paper from a local Zenodo HDF5."""
import argparse
from pathlib import Path

import h5py
import numpy as np
import tifffile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Downloaded fish001 setup0 HDF5')
    parser.add_argument('output', type=Path, help='New directory for reference and Cellpose TIFFs')
    args = parser.parse_args()
    with h5py.File(args.source, 'r') as source:
        plane = source['repeat00_tile000_z002_950nm/preprocessed_data/fish00']
        image = plane['imaging_data_channel0_time_averaged'][:]
        segmentation = plane['cellpose_segmentation']
        masks = segmentation['masks'][:]
        labels = np.where(np.isin(masks, segmentation['unit_names'][:]), masks, 0)
    args.output.mkdir(parents=True, exist_ok=False)
    tifffile.imwrite(args.output / 'reference.tiff', image, photometric='minisblack')
    tifffile.imwrite(args.output / 'cellpose.tiff', labels, photometric='minisblack')


if __name__ == '__main__':
    main()
