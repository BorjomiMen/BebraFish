"""Plot held-out measurements for a real recording and its synthetic video."""


import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.spatial.distance import pdist

from reference_photometry import QUANTILES


STYLES = {
    'real': dict(color='#222222', lw=1.45, zorder=3),
    'new': dict(color='#00788C', lw=1.55, zorder=4),
}
DISTANCE_EDGES = np.array([0, 10, 20, 35, 50, 75, 100, 150, 200])


def correlation_by_distance(relative, centers):
    residual = relative - np.median(relative, axis=1, keepdims=True)
    usable = np.std(residual, axis=0) > 0
    distances = pdist(centers[usable])
    correlations = 1 - pdist(residual[:, usable].T, metric='correlation')
    bins = np.searchsorted(DISTANCE_EDGES, distances, side='right') - 1
    return np.array([np.median(correlations[bins == i]) if np.any(bins == i) else np.nan
                     for i in range(len(DISTANCE_EDGES) - 1)])


def draw_exceedance(ax, values, xmax, style):
    x, counts = np.unique(values, return_counts=True)
    share = 100 * np.cumsum(counts[::-1])[::-1] / len(values)
    ax.step(np.r_[0, x, xmax], np.r_[100, share, 0], where='pre', **style)


def plot(results, target, labels):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8,
        'axes.labelsize': 8, 'axes.titlesize': 9, 'axes.linewidth': .65,
        'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'xtick.major.width': .65, 'ytick.major.width': .65,
        'xtick.major.size': 3, 'ytick.major.size': 3,
        'pdf.fonttype': 42,
    })
    figure, axes = plt.subplots(2, 3, figsize=(7.4, 4.9))
    figure.subplots_adjust(left=.098, right=.987, bottom=.105, top=.855, wspace=.49, hspace=.68)
    figure.legend([Line2D([], [], **STYLES[key]) for key in labels], labels.values(),
                  loc='upper center', bbox_to_anchor=(.5, .995), frameon=False,
                  ncol=len(labels), handlelength=2.5, columnspacing=2)

    panels = (
        ('Pixel intensity', 'Quantile (%)', 'Synthetic − real (ADU)'),
        ('Image grain', 'Local intensity (ADU)', 'Grain (ADU)'),
        ('Somatic amplitude', 'P95 − median (ADU)', 'Somata at or below (%)'),
        ('Spatial coactivity', 'Soma separation (px)', 'Median residual Pearson r'),
        ('Extent of brightening', 'Brightened tissue tiles (%)', 'Frames at or above (%)'),
        ('Simultaneous soma rises', 'Brightened somata (%)', 'Frames at or above (%)'),
    )
    for label, ax, (title, xlabel, ylabel) in zip('ABCDEF', axes.flat, panels):
        ax.text(-.17, 1.07, label, transform=ax.transAxes, fontweight='bold', fontsize=10)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#E5E5E5', lw=.6)

    a, b, c, d, e, f = axes.flat
    a.axhline(0, color=STYLES['real']['color'], lw=.8, zorder=1)
    a.set(xlim=(0, 101), xticks=(0, 25, 50, 75, 100))
    # A log-like scale keeps differences in the tails visible and retains zero.
    c.set_xscale('symlog', linthresh=5)
    xmax = max(5.1, 1.1 * max(data['amplitude'].max() for data in results.values()))
    amplitude_ticks = [value for value in (0, 5, 10, 20, 50, 100, 200, 500) if value < xmax]
    c.set(xlim=(0, xmax), xticks=amplitude_ticks, xticklabels=list(map(str, amplitude_ticks)),
          ylim=(0, 100), yticks=(0, 25, 50, 75, 100))
    c.minorticks_off()
    d.axhline(0, color='#C8C8C8', lw=.65)
    d.set(xlim=(0, 200), xticks=(0, 50, 100, 150, 200))
    e.axvline(10, color='#B2B2B2', lw=.75, ls=':')
    maxima = {}
    for ax, metric in ((e, 'bright_tiles'), (f, 'bright_rois')):
        end = max(data[metric].max() for data in results.values())
        maxima[metric] = 5 * (int(end / 5) + 1)
        ax.set_yscale('symlog', linthresh=1, linscale=.55)
        ax.set(xlim=(0, maxima[metric]), ylim=(0, 105),
               yticks=(0, 1, 5, 20, 100), yticklabels=('0', '1', '5', '20', '100'))

    real_quantiles = np.array(results['real']['metrics']['displayed_quantiles_adu'])
    for key in labels:
        style = STYLES[key]
        data = results[key]
        quantiles = np.array(data['metrics']['displayed_quantiles_adu'])
        if key != 'real':
            a.plot(QUANTILES * 100, quantiles - real_quantiles, marker='o', ms=2.8, **style)
        bins = [np.mean(row['range_adu']) for row in data['grain']]
        b.plot(bins, [row['robust_sd_adu'] for row in data['grain']], marker='o', ms=2.8, **style)
        x, counts = np.unique(data['amplitude'], return_counts=True)
        c.step(np.r_[0, x], np.r_[0, 100 * np.cumsum(counts) / counts.sum()], where='post', **style)
        d.plot((DISTANCE_EDGES[:-1] + DISTANCE_EDGES[1:]) / 2,
               data['correlation'], marker='o', ms=2.8, **style)
        draw_exceedance(e, data['bright_tiles'], maxima['bright_tiles'], style)
        draw_exceedance(f, data['bright_rois'], maxima['bright_rois'], style)

    b.set_ylim(bottom=0)
    if target is None:
        return figure
    figure.savefig(target.with_suffix('.pdf'))
    figure.savefig(target.with_suffix('.png'), dpi=350)
    plt.close(figure)
