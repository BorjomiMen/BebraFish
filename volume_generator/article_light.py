"""Render axial Light Lab emission and refine its local photometry."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, find_objects, gaussian_filter
from scipy.ndimage import gaussian_filter as smooth, grey_closing, maximum_filter, minimum_filter

from training.plane20.generate_median import light_fields, light_strength, render_somas
from training.plane20.photometry import (
    blend_reference_background,
    reference_background_weights,
    render_intensity_noise,
    spatial_noise,
)
from training.plane20.soma_growth import radial_reaches

from .article_geometry import SHOULDER_WIDTH_PX, STEM


def _geometry(labels):
    ids, centers, axes, angles = [], [], [], []
    for id_, box in enumerate(find_objects(labels), 1):
        if box is None:
            continue
        points = np.column_stack(np.nonzero(labels[box] == id_))
        mean = points.mean(axis=0)
        centered = points - mean
        covariance = centered.T @ centered / len(points) + np.eye(2) / 12
        values, vectors = np.linalg.eigh(covariance)
        if not np.any(np.all(points == np.rint(mean), axis=1)):
            mean = points[np.argmin(np.sum(centered**2, axis=1))]
        ids.append(id_)
        centers.append(mean + [item.start for item in box])
        axes.append(4 * np.sqrt(values[::-1]))
        angles.append(np.degrees(np.arctan2(vectors[0, 1], vectors[1, 1])))
    if not ids:
        return np.empty(0, dtype=int), np.empty((0, 2)), {}
    major, minor = np.asarray(axes).T
    return (
        np.asarray(ids),
        np.asarray(centers),
        dict(major_axis_px=major, minor_axis_px=minor, orientation_deg=np.asarray(angles)),
    )


def _init(state):
    global _STATE
    _STATE = state


def _render_slice(k):
    labels, seen, amplitudes, coefficients, config, seed = _STATE
    frame = labels[k]
    ids, centers, geom = _geometry(frame)
    signals = []
    for include in (seen[ids], ~seen[ids]):
        if not include.any():
            signals.append(np.zeros(frame.shape, dtype=np.float32))
            continue
        chosen = ids[include]
        mapping = np.full(len(seen), -1, dtype=np.int32)
        mapping[chosen] = np.arange(len(chosen))
        owners = mapping[frame]
        xy = centers[include]
        g = {key: values[include] for key, values in geom.items()}
        reaches = radial_reaches(owners, xy, g)
        rendered = render_somas(
            np.ones(frame.shape, dtype=bool),
            xy,
            g,
            config,
            {'amplitude_cv': 0.0},
            seed,
            amplitudes[chosen],
            coefficients[chosen],
            growth=(owners, reaches),
        )
        # Main's labels are compact and one-based. Confirm that the adapter handed
        # the renderer exactly the foreground and ownership of the source masks.
        np.testing.assert_array_equal(rendered['labels'], owners + 1)
        signals.append(rendered['signal'])
    return k, *signals


def corridor_correction(reference, cellpose, wall, rendered, baseline, cellular_light):
    narrowed = wall + SHOULDER_WIDTH_PX
    samples = (narrowed < 0.0) & (cellpose == 0)
    weights = gaussian_filter(samples.astype(np.float32), 3.2)
    filtered = gaussian_filter(np.where(samples, reference, 0.0).astype(np.float32), 3.2)
    local_background = np.full(reference.shape, np.median(reference[samples]), dtype=np.float32)
    np.divide(filtered, weights, out=local_background, where=weights > 0.025)
    phase = np.clip((3.0 - narrowed) / 5.0, 0.0, 1.0)
    taper = phase**2 * (3.0 - 2.0 * phase)
    shoulder = gaussian_filter(reference.astype(np.float32) - rendered, 11.0)
    local_light = gaussian_filter(cellular_light, 5.0)
    emission_weight = np.clip(cellular_light / np.maximum(local_light, 18.0), 0.0, 2.25)
    shoulder = np.minimum(shoulder, 0.0) + np.maximum(shoulder, 0.0) * emission_weight
    phase = np.clip((22.0 - wall) / 19.0, 0.0, 1.0)
    collar = phase**2 * (3.0 - 2.0 * phase)
    return taper * (local_background - baseline) + (1.0 - taper) * collar * shoulder


def match_light(raw, reference):
    # Both frames share anatomy. Use only coarse fields from the reference.
    scales = (0.9, 2.4, 5.0, 12.0)
    result = smooth(reference, scales[-1])
    real_high, synth_high = reference, raw
    for scale in scales:
        real_low, synth_low = smooth(reference, scale), smooth(raw, scale)
        band = synth_high - synth_low
        real_power = smooth((real_high - real_low) ** 2, 14.0)
        synth_power = smooth(band**2, 14.0)
        gain = np.clip(np.sqrt((real_power + 1.0) / (synth_power + 1.0)), 0.15, 5.0)
        result += gain * band
        real_high, synth_high = real_low, synth_low
    return result


def instance_edge(labels):
    inside = labels > 0
    # Compute distances to each instance boundary, including contacts.
    edge = np.zeros_like(inside)
    for axis in (0, 1):
        for offset in (-1, 1):
            edge |= labels != np.roll(labels, offset, axis=axis)
    return edge


def adjust_tissue(frame, ref, labels, ref_labels, wall, rng):
    # Estimate the local background at the same distance from an outline.
    gaps = distance_transform_edt(labels == 0)
    ref_gaps = distance_transform_edt(ref_labels == 0)
    correction = np.zeros_like(frame)
    total = np.zeros_like(frame)
    for radius, spread in ((1.0, 1.0), (3.5, 1.5), (7.0, 2.5), (12.0, 3.5)):
        averages = []
        for image, distances in ((ref, ref_gaps), (frame, gaps)):
            weights = (
                (wall > 0) * (distances > 0) * np.exp(-0.5 * ((distances - radius) / spread) ** 2)
            ).astype(np.float32)
            mass = smooth(weights, 18.0)
            mean = smooth(weights * image, 18.0) / np.maximum(mass, 1.0e-6)
            averages.append((mean, mass))
        (target, observed), (current, simulated) = averages
        confidence = np.clip(np.minimum(observed, simulated) / 0.04, 0.0, 1.0)
        w = np.exp(-0.5 * ((gaps - radius) / spread) ** 2).astype(np.float32)
        correction += w * confidence * np.clip(target - current, -30.0, 85.0)
        total += w
    fade = np.clip((wall + 3.0) / 5.0, 0.0, 1.0) * np.clip((18.0 - gaps) / 6.0, 0.0, 1.0)
    gap_weight = smooth(np.clip(gaps / 2.0, 0.0, 1.0), 0.9)
    adjusted = frame + fade * gap_weight * correction / np.maximum(total, 0.01)

    # Break up overly even arcs with band-limited variation at cellular scales.
    field = rng.standard_normal(frame.shape).astype(np.float32)
    detail = smooth(field, 1.1) - smooth(field, 3.8)
    detail /= detail.std()
    measured = ref - smooth(ref, 3.0)
    amplitude = np.sqrt(smooth(measured**2, 13.0))
    rim = smooth(instance_edge(labels).astype(np.float32), 1.6)
    return adjusted + 0.32 * amplitude * detail * fade * np.clip(2.5 * rim, 0.22, 1.0) * np.exp(
        -0.5 * (gaps / 4.0) ** 2
    )


def corridor_texture(frame, reference, labels, ref_labels, wall, rng):
    # Fit the low-frequency background only on pixels outside annotated somas.
    # Pool over several cells so that contours from the reference cannot enter.
    gap = distance_transform_edt(labels == 0)
    ref_gap = distance_transform_edt(ref_labels == 0)
    target_bg = np.clip(ref_gap / 3.0, 0.0, 1.0).astype(np.float32)
    model_bg = np.clip(gap / 3.0, 0.0, 1.0).astype(np.float32)

    def average(values, weights, scale):
        mass = smooth(weights, scale)
        return smooth(values * weights, scale) / np.maximum(mass, 0.002)

    border = np.clip((36.0 - wall) / 14.0, 0.0, 1.0)
    border *= border * (3.0 - 2.0 * border)
    sigma = 10.0
    reliability = np.clip(
        np.minimum(smooth(target_bg, sigma), smooth(model_bg, sigma)) / 0.12, 0.0, 1.0
    )
    # Around the wall the mean changes sharply across its normal. Estimate
    # a separate offset for each distance band to avoid mixing dark lumen
    # and bright shoulders within the same spatial window.
    shifts = np.zeros_like(frame)
    weights = np.zeros_like(frame)
    for position in range(-24, 43, 6):
        group = np.exp(-0.5 * ((wall - position) / 4.0) ** 2)
        original = target_bg * group
        synthetic = model_bg * group
        confidence = np.clip(
            np.minimum(smooth(original, sigma), smooth(synthetic, sigma)) / 0.035, 0.0, 1.0
        )
        offset = average(reference, original, sigma) - average(frame, synthetic, sigma)
        shifts += group * confidence * np.clip(offset, -85.0, 110.0)
        weights += group
    frame = frame + border * smooth(model_bg, 0.9) * shifts / np.maximum(weights, 0.01)
    # Smooth the sharp synthetic outlines near the wall. Replace the missing
    # background variation with independent bands at the observed amplitudes.
    frame = frame + border * 0.68 * (smooth(frame, 1.55) - frame)
    field = rng.standard_normal(frame.shape).astype(np.float32)
    for fine, coarse in ((0.55, 1.5), (1.5, 3.5), (3.5, 7.5)):
        real_band = smooth(reference, fine) - smooth(reference, coarse)
        model_band = smooth(frame, fine) - smooth(frame, coarse)
        target_power = average(real_band**2, target_bg, 13.0)
        model_power = average(model_band**2, model_bg, 13.0)
        texture = smooth(field, fine) - smooth(field, coarse)
        texture /= texture.std()
        amplitude = np.sqrt(np.maximum(1.35 * target_power - 0.85 * model_power, 0.0))
        wall_fade = 0.3 + 0.7 * np.clip((wall + 6.0) / 9.0, 0.0, 1.0)
        frame += (
            border
            * wall_fade
            * reliability
            * (0.45 + 0.95 * smooth(model_bg, 1.0))
            * texture
            * amplitude
        )
        field = rng.standard_normal(frame.shape).astype(np.float32)
    return frame


def intercellular_light(frame, reference, labels, ref_labels, wall):
    # At contacts, spread the surrounding light into narrow intercellular
    # shadows. Exclude soma interiors and the lumen of the dark corridor.
    yy, xx = np.ogrid[-14:15, -14:15]
    nearby = xx**2 + yy**2 <= 14**2
    highest = maximum_filter(labels, footprint=nearby)
    lowest = minimum_filter(np.where(labels > 0, labels, labels.max() + 1), footprint=nearby)
    between = smooth((lowest < highest).astype(np.float32), 1.8)
    gap = distance_transform_edt(labels == 0)
    interior = distance_transform_edt(~instance_edge(labels) & (labels > 0))
    near_gap = smooth(np.clip(gap / 2.0, 0.0, 1.0), 1.5)
    gate = between * near_gap * np.exp(-0.5 * (interior / 1.8) ** 2)
    gate *= np.clip((wall + 3.0) / 5.0, 0.0, 1.0)
    # Coarse illumination from Zenodo, fine structure from the synthetic frame.
    base = smooth(frame, 1.1)
    shoulder = grey_closing(base, footprint=(xx**2 + yy**2 <= 8**2))
    diffuse = 0.65 * shoulder + 0.35 * smooth(reference, 9.0)
    samples = (
        np.clip(distance_transform_edt(ref_labels == 0) - 1.0, 0.0, 1.0)
        * np.clip((wall + 2.0) / 4.0, 0.0, 1.0)
    ).astype(np.float32)
    mass = smooth(samples, 15.0)
    observed = smooth(reference * samples, 15.0) / np.maximum(mass, 0.002)
    added = np.clip(np.minimum(diffuse, observed) - base, 0.0, 95.0)
    # Limit the adjustment where existing gaps already match reference brightness.
    grid = [np.unique(np.r_[np.arange(0, n, 40), n - 1]) for n in frame.shape]
    budget = np.zeros(tuple(map(len, grid)), dtype=np.float32)
    tissue = wall > -2.0
    observed_gap = (
        (samples > 0.9) & tissue & (smooth((ref_labels > 0).astype(np.float32), 12.0) > 0.28)
    )
    synthetic_gap = (gap > 2.0) & tissue & (smooth((labels > 0).astype(np.float32), 12.0) > 0.28)
    for iy, y in enumerate(grid[0]):
        for ix, x in enumerate(grid[1]):
            roi = np.s_[max(0, y - 54) : y + 55, max(0, x - 54) : x + 55]
            orig = reference[roi][observed_gap[roi]]
            synth = frame[roi][synthetic_gap[roi]]
            if min(orig.size, synth.size) >= 20:
                budget[iy, ix] = max(0.0, np.median(orig) - np.median(synth))
    cap = RegularGridInterpolator(tuple(grid), budget)(tuple(np.indices(frame.shape)))
    added = np.minimum(added, 1.4 * cap)
    # Keep the accepted stem crop as a fixed control, tapering outside its edges.
    editable = np.ones(labels.shape, dtype=bool)
    editable[STEM] = False
    taper = np.clip(distance_transform_edt(editable) / 14.0, 0.0, 1.0)
    return frame + gate * taper * added


def render_slab(labels, z, mid, real, target, border, preset, workers):
    real = real.astype(np.float32)
    depth = z[mid]
    sigma = preset['axial_sigma_um']
    seed = preset['seed']
    config = preset['settings']
    weights = np.exp(-0.5 * ((z - depth) / sigma) ** 2)
    used = np.flatnonzero(np.abs(z - depth) <= preset['z_cutoff_sigma'] * sigma)
    weights /= weights[used].sum()
    seen = np.zeros(int(labels.max()) + 1, dtype=bool)
    seen[np.unique(labels[mid])] = True
    seen[0] = False
    anchor = np.zeros((len(seen), 2))
    assigned = np.zeros(len(seen), dtype=bool)
    for index in sorted(used, key=lambda i: abs(z[i] - depth)):
        ids, centers, _ = _geometry(labels[index])
        new = ~assigned[ids]
        anchor[ids[new]] = centers[new]
        assigned[ids] = True
    field, jitter, coefficients, _ = light_fields(real.shape, len(seen), config, seed)
    amplitudes = light_strength(field, anchor, config, jitter)
    state = labels, seen, amplitudes, coefficients, config, seed
    focus = np.zeros(real.shape, dtype=np.float32)
    offplane = np.zeros_like(focus)

    def accumulate(results):
        for index, on, off in results:
            focus[:] += weights[index] * on
            offplane[:] += weights[index] * off

    if workers == 1:
        _init(state)
        accumulate(map(_render_slice, used))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(state,)) as pool:
            accumulate(pool.map(_render_slice, used))

    density = gaussian_filter((target > 0).astype(np.float32), 17.0)
    support = (density > 0.13) | (gaussian_filter((labels[mid] > 0).astype(np.float32), 5.0) > 0.10)
    edge = np.clip(distance_transform_edt(support) / 2.0, 0.0, 1.0)
    focus, offplane = edge * focus, edge * offplane
    full = focus + offplane
    gain, offset = preset['gain_adu'], preset['background_offset_adu']
    noise_curve = spatial_noise(real)
    noise = render_intensity_noise(
        np.full(real.shape, offset, dtype=np.float32),
        gain * full,
        gaussian_filter(real, 12.0),
        labels[mid] > 0,
        noise_curve,
        seed,
    ) - (offset + gain * full)
    image = blend_reference_background(
        offset + gain * full + noise, real, reference_background_weights(support)
    )
    image = np.rint(np.clip(image, 0, 65535)).astype(np.uint16)
    if border:
        image[:border], image[-border:] = real[:border], real[-border:]
        image[:, :border], image[:, -border:] = real[:, :border], real[:, -border:]
    tissue = density > 0.35
    total = full[tissue].sum()
    share = float(offplane[tissue].sum() / total) if total > 0 else None
    return image, full * gain, share


def refine_local_light(image, full, slab, z, mid, reference, target, wall, preset):
    labels = slab[mid]
    offset = preset['background_offset_adu']
    narrowed = corridor_correction(reference, target, wall, image, offset, full)
    raw = np.rint(np.clip(image.astype(np.float32) + narrowed, 0, 65535)).astype(np.float32)
    reference = reference.astype(np.float32)
    depth = z[mid]
    axial = np.exp(-0.5 * ((z - depth) / preset['axial_sigma_um']) ** 2)
    ridge = np.zeros_like(raw)
    for section, weight in zip(slab, axial / axial.sum()):
        if weight > 1e-5:
            distance = distance_transform_edt(~instance_edge(section))
            ridge += weight * np.exp(-0.5 * (distance / 1.35) ** 2)
    rng = np.random.default_rng(preset['seed'] + int(depth))
    texture = smooth(rng.standard_normal(raw.shape).astype(np.float32), 3.2)
    texture /= texture.std()
    envelope = smooth(raw, 6.0)
    detail = (
        envelope
        + 0.65 * (raw - envelope)
        + 14.0 * smooth(ridge * (1.0 + 0.38 * np.tanh(texture)), 0.85)
    )
    candidate = match_light(detail, reference)
    support = smooth((labels > 0).astype(np.float32), 10.0)
    weight = np.maximum(np.clip(support / 0.08, 0.0, 1.0), (wall < 0.0).astype(np.float32))
    blended = raw + weight * (candidate - raw)
    anchors = np.arange(-20.0, 16.0, 2.0)
    offsets = []
    for center in anchors:
        band = np.abs(wall - center) < 1.0
        offsets.append(np.median(reference[band]) - np.median(blended[band]) if band.any() else 0.0)
    blended += np.interp(wall, [*anchors, 24.0], [*offsets, 0.0])
    blended = adjust_tissue(blended, reference, labels, target, wall, rng)
    blended = corridor_texture(blended, reference, labels, target, wall, rng)
    return np.rint(np.clip(blended, 0, 65535)).astype(np.uint16)
