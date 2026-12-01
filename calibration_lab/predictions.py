"""Read sparse segmentation predictions and verify their reference frame."""
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile


def read_frame(path, page):
    with tifffile.TiffFile(path) as tif:
        if not 0 <= page < len(tif.pages):
            raise ValueError(f'Frame index outside 0..{len(tif.pages) - 1}')
        frame = tif.pages[page].asarray()
        frame_count = len(tif.pages)
    dtype = frame.dtype.name
    if frame.ndim != 2 or dtype not in ('uint16', 'float32') or not np.isfinite(frame).all():
        raise ValueError('Expected a finite two-dimensional uint16 or float32 TIFF page')
    data = frame.astype(frame.dtype.newbyteorder('<'), copy=False).tobytes()
    dataset = dict(source_name=path.name, frame_index=page, frame_count=frame_count,
                   frame_sha256=hashlib.sha256(data).hexdigest(), shape_yx=list(frame.shape),
                   dtype=dtype, byte_order='little',
                   display_range=np.percentile(frame, [2, 99]).tolist())
    if dtype == 'float32':
        rounded = np.clip(np.rint(frame), 0, 65535).astype('<u2')
        dataset['rounded_uint16_sha256'] = hashlib.sha256(rounded.tobytes()).hexdigest()
    return dataset, data

def mask_runs(pixels, width):
    """Encode sorted native flat pixel indices as [y, x_start, x_stop)."""
    y, x = np.divmod(pixels, width)
    cuts = np.r_[0, np.flatnonzero((np.diff(y) != 0) | (np.diff(x) != 1)) + 1, len(y)]
    return np.column_stack((y[cuts[:-1]], x[cuts[:-1]], x[cuts[1:] - 1] + 1)).tolist()

def read_predictions(path, dataset, model_id):
    report = json.loads((path.parent / 'report.json').read_text())
    if (report.get('input_sha256') != dataset['frame_sha256'] or report.get('input_dtype') != dataset['dtype']
            or dataset['frame_index'] not in (report.get('input_page'), report.get('frame'))):
        raise ValueError(f'{path} was generated from a different frame or lacks input provenance')
    contents = path.read_bytes()
    with np.load(path) as array:
        centers = array['centers']
        scores = array['scores']
        offsets = array['instance_offsets']
        pixels = array['instance_pixel_index']
        shape = array['shape_yx']
        source_indices = array['source_indices'] if 'source_indices' in array else None
    h, w = dataset['shape_yx']
    n = len(centers)
    if (not np.array_equal(shape, [h, w]) or centers.shape != (n, 2) or scores.shape != (n,)
            or not np.isfinite(centers).all() or np.any((centers < 0) | (centers >= [h, w]))
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))
            or offsets.shape != (n + 1,) or offsets.dtype.kind not in 'ui' or offsets[0] != 0
            or np.any(offsets[1:] <= offsets[:-1]) or offsets[-1] != len(pixels)
            or pixels.ndim != 1 or pixels.dtype.kind not in 'ui' or np.any((pixels < 0) | (pixels >= h*w))
            or report.get('instances') != n):
        raise ValueError(f'Invalid centers or sparse masks: {path}')
    model = {key: report[key] for key in
             ('run', 'checkpoint_sha256', 'denoiser_sha256', 'threshold', 'mask_threshold')}
    model |= dict(id=model_id, name=Path(report['run']).name, instances=n,
                  predictions_sha256=hashlib.sha256(contents).hexdigest())
    for key in ('name', 'filter', 'source_predictions_sha256', 'source_instances'):
        if key in report:
            model[key] = report[key]
    if source_indices is not None and (source_indices.shape != (n,) or source_indices.dtype.kind not in 'ui'
                                       or np.any(source_indices < 0) or len(np.unique(source_indices)) != n):
        raise ValueError(f'Invalid source indices: {path}')
    objects, footprints = [], []
    for i, ((y, x), score) in enumerate(zip(centers, scores)):
        footprint = np.unique(pixels[offsets[i]:offsets[i+1]])
        objects.append(dict(id=f'{model_id}:{i}', model_id=model_id, instance_index=i,
                            center_yx=[float(y), float(x)], score=float(score),
                            mask_runs_yx=mask_runs(footprint, w), area_px=int(footprint.size)))
        if source_indices is not None:
            objects[-1]['source_instance_index'] = int(source_indices[i])
        footprints.append(footprint)
    return model, objects, footprints
