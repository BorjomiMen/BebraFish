"""Build the degree-4 fish001/z002 Light Lab from the archived Dexter run."""

import csv
from io import BytesIO
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
import tifffile

from calibration_lab.light import LightPreview, arrays, mask_geometry, open_manifest
from calibration_lab.preview import display
from soma_shell_model import normalize_profiles, radial_profiles
from training.plane20.generate_median import AXES
from training.plane20.photometry import (BACKGROUND_BLEND, blend_reference_background,
                                         reference_background_weights)

ROOT = Path(__file__).resolve().parents[1]
ABLATION = ROOT / 'outputs/figure5lm_pipeline_ablation'
DEXTER = ROOT / 'outputs/figure5lm_core_fit/dexter'
SOURCE = DEXTER / 'no-added-background'
OUT = ROOT / 'outputs/figure5lm_simplified_light'
LABELS = {'stock': 'Исходный Light Lab', 'core-4': 'Рабочая сборка · степень 4'}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def quantize(image):
    return np.rint(np.clip(image, 0, 65535)).astype(np.uint16)


def within(points, y, x, size, margin=0):
    return ((points >= [y+margin, x+margin]) & (points < [y+size-margin, x+size-margin])).all(axis=1)


def metrics(frame, points, windows, size, support, geom=None, offset=0):
    frame = frame.astype(np.float32)
    high = frame-gaussian_filter(frame, 3)
    envelope = gaussian_filter(frame, 12)
    counts, distances, contrast, means, perpx, pairs = [], [], [], [], [], []
    selected = np.zeros(len(points), bool)
    for y, x in windows:
        crop = np.s_[y:y+size, x:x+size]
        mask = support[crop]
        if mask.mean() < .75:
            continue
        p = points[within(points, y, x, size)]
        selected |= within(points, y, x, size, 12)
        counts.append(len(p)*1000/mask.sum())
        if len(p) > 1:
            nn = cKDTree(p).query(p, k=2)[0][:, 1]
            margin = np.minimum(p-[y-.5, x-.5], [y+size-.5, x+size-.5]-p).min(axis=1)
            distances.extend(nn[nn <= margin])
        values = high[crop]
        contrast.append(np.std(values[mask]))
        means.append(np.mean(envelope[crop][mask]))
        p00, p01, p10, p11 = [frame[y+i:y+size:2, x+j:x+size:2] for i,j in ((0,0),(0,1),(1,0),(1,1))]
        good = mask[::2, ::2] & mask[1::2, ::2] & mask[::2, 1::2] & mask[1::2, 1::2]
        perpx.extend(((p00+p11-p01-p10)/2)[good])
        pairs.append([(values[:-1][mask[:-1]&mask[1:]], values[1:][mask[:-1]&mask[1:]]),
                      (values[:, :-1][mask[:, :-1]&mask[:, 1:]], values[:, 1:][mask[:, :-1]&mask[:, 1:]])])
    corr = [np.corrcoef(np.concatenate([p[a][0] for p in pairs]),
                        np.concatenate([p[a][1] for p in pairs]))[0,1] for a in (0,1)]
    result = dict(windows=len(counts), total_centers=len(points), density=np.mean(counts),
                  density_sd=np.std(counts), nn_n=len(distances), nn_p20=np.percentile(distances,20),
                  nn_median=np.median(distances), contrast=np.median(contrast),
                  contrast_iqr=np.subtract(*np.percentile(contrast,[75,25])), corr_y=corr[0], corr_x=corr[1],
                  grain=1.4826*np.median(np.abs(perpx-np.median(perpx))),
                  envelope_mean=np.mean(means), window_density=list(map(float,counts)), window_means=list(map(float,means)))
    if geom is not None:
        radii, samples = radial_profiles(frame, points[selected], *(a[selected] for a in geom),
                                         coordinate_offset=offset, return_samples=True)
        curves = np.median(samples, axis=-1)
        _, core, c = normalize_profiles(radii, curves)
        shell = samples[:, (radii>=.7)&(radii<=1.05), :].mean(axis=1)
        phase_corr = np.corrcoef((shell-shell.mean(axis=1,keepdims=True)).ravel(),
                                 np.roll(shell-shell.mean(axis=1,keepdims=True), 8, axis=1).ravel())[0, 1]
        log_contrast = np.log(np.maximum(c, 1))
        d = np.linalg.norm(points[selected, None]-points[None, selected], axis=-1)
        left, right = np.triu_indices(len(c), 1)
        separation = d[left,right]
        semivariance = (log_contrast[left]-log_contrast[right])**2/2
        near = (separation >= 10) & (separation <= 60)
        far = (separation >= 150) & (separation <= 300)
        result |= dict(gain_near=float(np.mean(semivariance[near])), gain_far=float(np.mean(semivariance[far])),
                       gain_near_pairs=int(near.sum()), gain_far_pairs=int(far.sum()), arc_corr=phase_corr,
                       diameter=np.median(np.sqrt(geom[0][selected]*geom[1][selected])))
        result |= dict(profile_n=int(selected.sum()), shell=np.median(c), core=np.median(core),
                       arc_adu=np.median(shell.std(axis=1)), profile=np.median(curves,axis=0).tolist())
    return {key: float(value) if isinstance(value, np.generic) else value for key,value in result.items()}


def panel(path, frames, boxes, scale=2):
    columns = 6
    cell = 64*scale
    nrows = (len(boxes)+columns-1)//columns
    canvas = Image.new('L', (columns*(cell+3), nrows*3*(cell+3)), 35)
    for idx,(y,x) in enumerate(boxes):
        row, col = divmod(idx, columns)
        for j,frame in enumerate(frames):
            crop = frame.crop((x,y,x+64,y+64)).resize((cell,cell), Image.Resampling.NEAREST)
            canvas.paste(crop, (col*(cell+3),(row*3+j)*(cell+3)))
    canvas.save(path, optimize=True)


def write_profiles(records):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 4.5), layout='constrained')
    axis = figure.subplots()
    for variant, label in {'reference': 'Референс', **LABELS}.items():
        profiles = [row['profile'] for row in records if row['variant'] == variant]
        curve = np.mean(profiles, axis=0)
        axis.plot(np.linspace(0, 1.8, len(curve)), curve, label=label)
    axis.set(xlabel='Нормированный радиус', ylabel='Яркость, ADU')
    axis.grid(alpha=.2)
    axis.legend(frameon=False)
    figure.savefig(OUT / 'profiles.png', dpi=150)


def write_gallery(report, crop):
    sections = []
    for index, seed in enumerate(report['seeds']):
        prefix = f'visual/{index}-stock-core-4'
        sections.append(f'''
<section><h2>Seed {seed}</h2>
<div class="frames">
<figure><img src="visual/reference.png" alt=""><figcaption>Референс</figcaption></figure>
<figure><img src="visual/{index}-stock.png" alt=""><figcaption>{LABELS['stock']}</figcaption></figure>
<figure><img src="visual/{index}-core-4.png" alt=""><figcaption>{LABELS['core-4']}</figcaption></figure>
</div>
<h3>Кроп пресета</h3><img src="{prefix}-preset.png" alt="Референс, база и вариант">
<h3>Окна оценки</h3><img src="{prefix}-windows.png" alt="В каждой тройке рядов референс, база и вариант">
</section>''')
    (OUT / 'index.html').write_text(f'''<!doctype html>
<html lang="ru"><meta charset="utf-8"><title>Упрощённый Light Lab</title>
<style>
body{{font:16px system-ui;background:#191919;color:#eee;max-width:1200px;margin:24px auto;padding:12px}}
a{{color:#a9d4ff}}section{{margin:3rem 0}}figure{{margin:0}}
.frames{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}}
img{{max-width:100%;height:auto}}
</style>
<h1>Упрощённый Light Lab · fish001/z002</h1>
<p><a href="metrics.csv">Метрики</a> · <a href="report.json">Условия сравнения</a></p>
<p>Общая шкала {report['display_adu'][0]:.0f}–{report['display_adu'][1]:.0f} ADU.
Кроп {tuple(crop)} в порядке y, x, h, w. В панелях окон порядок сверху вниз:
референс, база, вариант.</p>
<h2>Радиальные профили по окнам оценки</h2><img src="profiles.png" alt="Яркость в ADU в зависимости от радиуса">
{''.join(sections)}</html>
''')


def main():
    study = json.loads((ABLATION / 'report.json').read_text())
    preset = study['preset']
    windows = study['evaluation_windows_yx']
    limits = study['display_adu']
    crop = preset['crop']
    y, x, h, w = crop
    template = json.loads((SOURCE / 'manifest.json').read_text())
    job = DEXTER / template['source_run']
    archive_report = json.loads((job / 'report.json').read_text())
    reference_path = SOURCE / template['reference']
    masks_path = SOURCE / template['masks']
    reference = tifffile.imread(reference_path)
    geometry = mask_geometry(masks_path)
    background_support = arrays(ABLATION / 'profile.npz')['reference_background_support']
    weights = reference_background_weights(background_support)
    visual = OUT / 'visual'
    visual.mkdir(parents=True, exist_ok=True)
    reference_png = display(reference, limits)
    reference_png.save(visual / 'reference.png')
    full = (0, 0, *reference.shape)
    records = [study['reference'] | dict(variant='reference', seed='')]
    seeds = []
    with ZipFile(job / 'dataset.zip') as archive:
        profile = arrays(BytesIO(archive.read('profile.npz')))
        layouts = [arrays(BytesIO(archive.read(entry['path']))) for entry in archive_report['scenes']]
    for index, layout in enumerate(layouts):
        seed = str(int(layout['seed']))
        seeds.append(seed)
        verification = study['verification'][index]
        assert seed == verification['seed']
        offset = verification['offset']
        original = LightPreview(reference, profile, layout, geometry, [], 'packed')
        config = original.config | original.parse_settings(preset['settings'])
        config.update(angular_modes=1, spatial_blur=False, core_power=4)
        tuned = profile | dict(median_config=np.array(json.dumps(config)),
                               reference_background_support=background_support)
        preview = LightPreview(reference, tuned, layout, geometry, [], 'packed')
        light = preview.light(full, config)
        clean = blend_reference_background(light + offset, reference, weights)
        structured = blend_reference_background(light + original.noise + offset, reference, weights)
        scene = layout | dict(image=quantize(clean), image_structured=quantize(structured),
                              background_blend=np.array(BACKGROUND_BLEND))
        branch = OUT / f'seed-{seed}' / 'core-4'
        branch.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(branch / 'profile.npz', **tuned)
        np.savez_compressed(branch / 'scene.npz', **scene)
        manifest = branch / 'manifest.json'
        write_json(manifest, template | dict(
            reference=os.path.relpath(reference_path, branch),
            masks=os.path.relpath(masks_path, branch),
            profile='profile.npz',
            scene='scene.npz',
            uniform_offset_adu=offset,
            seed=seed,
            variant='core-4',
        ))
        saved = open_manifest(manifest)
        np.testing.assert_array_equal(saved.clean, scene['image'])
        np.testing.assert_array_equal(saved.light(crop, saved.config), light[y:y+h, x:x+w])
        print(f'{seed} core-4 {len(scene["centers"])} сом', flush=True)

        stock = arrays(ABLATION / 'scenes/stock' / f'scene_{index:05d}.npz')
        panels = [reference_png]
        for variant, data in (('stock', stock), ('core-4', scene)):
            frame = data['image_structured']
            values = metrics(frame, data['centers'], windows, 64, profile['neuron_support'],
                             [data[key] for key in AXES])
            records.append(values | dict(variant=variant, seed=seed))
            image = display(frame, limits)
            image.save(visual / f'{index}-{variant}.png')
            panels.append(image)
        prefix = visual / f'{index}-stock-core-4'
        panel(prefix.with_name(prefix.name + '-windows.png'), panels, windows)
        strip = Image.new('L', (3*w+6, h), 35)
        for column, frame in enumerate(panels):
            strip.paste(frame.crop((x, y, x+w, y+h)), (column*(w+3), 0))
        strip.save(prefix.with_name(prefix.name + '-preset.png'))
    with (OUT / 'metrics.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = dict(seeds=seeds, display_adu=limits, evaluation_windows_yx=windows,
                  preset_crop_yxhw=crop, reference='fish001/z002',
                  stock_source=str(ABLATION.relative_to(ROOT)),
                  default_manifest=f'seed-{seeds[0]}/core-4/manifest.json',
                  variants=LABELS, records=records)
    write_json(OUT / 'report.json', report)
    write_profiles(records)
    write_gallery(report, crop)


if __name__ == '__main__':
    main()
