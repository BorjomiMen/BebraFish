"""Export the appendix comparison sheets with shared display limits."""

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def export(work, real, synthetic, pitch, depths):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    frames = list(zip(real, synthetic))
    lo, hi = np.rint(np.percentile(real, [5, 99.5])).astype(int)
    crop_size = 128
    crops = [[('а', 64, 407), ('б', 486, 553)], [('в', 64, 407), ('г', 486, 553)]]
    accent = '#ffe778'

    def show(ax, frame, scale_um):
        ax.imshow(frame, cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
        ax.set_axis_off()
        h, w = frame.shape
        start, z = w * 0.06, h * 0.92
        ax.plot(
            [start, start + scale_um / pitch[1]],
            [z, z],
            color='white',
            solid_capstyle='butt',
            lw=1.8,
        )
        ax.text(
            start,
            z - h * 0.024,
            f'{scale_um} мкм',
            fontsize=7,
            color='white',
            va='bottom',
            bbox={'facecolor': 'black', 'alpha': 0.55, 'edgecolor': 'none', 'pad': 1.5},
        )

    def save(fig, name):
        fig.savefig(work / f'{name}.pdf', dpi=320)
        plt.close(fig)

    headings = ('Zenodo', 'Синтетика')
    fig, axes = plt.subplots(2, 2, figsize=(6.45, 6.35))
    fig.subplots_adjust(left=0.12, right=0.993, bottom=0.01, top=0.94, wspace=0.045, hspace=0.035)
    for row, (depth, pair, marked) in enumerate(zip(depths, frames, crops)):
        for col, (ax, frame) in enumerate(zip(axes[row], pair)):
            show(ax, frame, 50)
            for letter, y, x in marked:
                ax.add_patch(
                    Rectangle(
                        (x - 0.5, y - 0.5),
                        crop_size,
                        crop_size,
                        fill=False,
                        lw=1.2,
                        edgecolor=accent,
                    )
                )
                ax.text(
                    x + 5,
                    y + 5,
                    letter,
                    ha='left',
                    va='top',
                    color='black',
                    fontsize=8,
                    bbox={'facecolor': accent, 'edgecolor': 'none', 'pad': 1.5},
                )
            if row == 0:
                ax.set_title(headings[col], fontsize=10, pad=5)
        axes[row, 0].text(
            -0.07,
            0.5,
            f'$Z={depth:g}$ мкм',
            transform=axes[row, 0].transAxes,
            rotation=90,
            va='center',
            ha='center',
            fontsize=9,
        )
    save(fig, 'zenodo_3d_final_planes')

    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.06))
    fig.subplots_adjust(left=0.04, right=0.99, bottom=0.03, top=0.90, wspace=0.04, hspace=0.27)
    for row, (pair, marked) in enumerate(zip(frames, crops)):
        for group, (letter, y, x) in enumerate(marked):
            for col, (label, frame) in enumerate(zip(headings, pair)):
                ax = axes[row, 2 * group + col]
                show(ax, frame[y : y + crop_size, x : x + crop_size], 10)
                ax.set_title(label, fontsize=9, pad=4)
                if col == 0:
                    ax.text(
                        5,
                        5,
                        letter,
                        ha='left',
                        va='top',
                        color='black',
                        fontsize=9,
                        bbox={'facecolor': accent, 'edgecolor': 'none', 'pad': 2},
                    )
    save(fig, 'zenodo_3d_final_crops')
    print(f'Shared display limits: {lo}–{hi} ADU')
