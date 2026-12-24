"""Figures of the paper, from the files written by the run scripts.

    python make_figures.py twin                 water content, uptake, ECa, inverted EC (figures 2 and 3)
    python make_figures.py sensitivity          precision against days since rain
    python make_figures.py da <run> [<run> ...] root depth and z90 through time, for each run
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import active_depth
import config as cfg
import line_model

INK, MUTED, TRUE = '#222222', '#666666', '#d9480f'
WATER = LinearSegmentedColormap.from_list('water', ['#eef4fb', '#a9c9ec', '#5a95d6', '#2a62a8', '#0f2f5c'])
UPTAKE = LinearSegmentedColormap.from_list('uptake', ['#ffffff', '#bfe3cd', '#62b58a', '#1f7f55', '#0a4029'])
DEPTHS = LinearSegmentedColormap.from_list('depths', ['#9ec5f4', '#2a78d6', '#0c2f5e'])
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'text.color': INK,
                     'axes.labelcolor': '#444444', 'xtick.color': '#555555', 'ytick.color': '#555555'})
MAX_DEPTH = 1.4


def save(fig, name):
    os.makedirs(cfg.FIGURES, exist_ok=True)
    path = os.path.join(cfg.FIGURES, name)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    print(path)


def draw_plants(ax, zroot=cfg.ZROOT_TRUE):
    for x, z in zip(cfg.PLANT_X, zroot):
        a, b = x - cfg.PLANT_WIDTH / 2, x + cfg.PLANT_WIDTH / 2
        ax.plot([a, a, b, b], [0, z, z, 0], color=TRUE, lw=1.3, solid_capstyle='butt')


def section_axes(ax, last, first, ylabel='depth (m)'):
    ax.set_xlim(0, (cfg.N_ELEC - 1) * cfg.ELEC_SPACING)
    ax.set_ylim(MAX_DEPTH, 0)
    if first:
        ax.set_ylabel(ylabel)
    if last:
        ax.set_xlabel('distance along the line (m)')


def uptake_section(grid, truth, day, forcing='weekly', step_h=3, zroot=cfg.ZROOT_TRUE):
    """Uptake during a day (% of volume; day 1 = first 24 h) and z90 at the centre of each plant.

    CATHY only writes the uptake summed over depth. The profile is computed with the same formula (etran.f) from
    the pressure heads and the demand of every forcing step, and summed over the day.
    """
    times, _, demand = line_model.forcing_series(forcing, int(truth['times'][-1] // 86400), step_h)
    steps = np.flatnonzero((times >= (day - 1) * 86400) & (times < day * 86400))
    psi = [grid.section(truth['psi'][k]) for k in steps]
    q, z90 = np.zeros_like(psi[0]), []
    dz = active_depth.node_thickness(grid.depth)
    for i, z in enumerate(zroot):
        for j in grid.plant_columns(i):
            q[:, j] = sum(100 * active_depth.uptake_profile(grid.depth, p[:, j], z,
                                                            cfg.ET_PLANT * 1e-3 * demand[k] * step_h * 3600)
                          for k, p in zip(steps, psi))
        z90.append(active_depth.depth_of_fraction(grid.depth, q[:, np.argmin(np.abs(grid.x - cfg.PLANT_X[i]))] * dz))
    return q, z90


def twin_figures(days=(1, 3, 6, 13)):
    import run_truth
    from line_ert import add_noise, invert

    truth, grid, line, times, rhoa = run_truth.twin('weekly', 14, 3, 24)
    row = {d: np.flatnonzero(truth['times'] == d * 86400)[0] for d in days}
    title = {d: f'day {d}' + (f', {d - 7} days after the second rain' if d > 7 else ' after the first rain') for d in days}

    fig, axes = plt.subplots(len(days), 2, figsize=(9.6, 7.6), sharex=True, sharey=True, layout='constrained')
    parts = {d: uptake_section(grid, truth, d) for d in days}
    top = max(np.percentile(q[q > 0], 98) for q, _ in parts.values())
    for k, d in enumerate(days):
        left, right = axes[k]
        water = left.pcolormesh(grid.x, grid.depth, cfg.POROSITY * grid.section(truth['sw'][row[d]]), cmap=WATER,
                                vmin=0.08, vmax=0.32, shading='nearest')
        left.set_title(title[d], loc='left', fontsize=9)
        q, z90 = parts[d]
        roots = right.pcolormesh(grid.x, grid.depth, q, cmap=UPTAKE, vmin=0, vmax=top, shading='nearest')
        for x, z in zip(cfg.PLANT_X, z90):
            right.plot([x - cfg.PLANT_WIDTH / 2, x + cfg.PLANT_WIDTH / 2], [z, z], color=INK, lw=2)
        for ax in (left, right):
            draw_plants(ax)
            section_axes(ax, k == len(days) - 1, ax is left)
    bar = dict(location='bottom', shrink=0.8, aspect=35)
    fig.colorbar(water, ax=axes[:, 0], label='water content (m³/m³)', extend='both', **bar)
    fig.colorbar(roots, ax=axes[:, 1], label=f'root uptake, demand {cfg.ET_PLANT:.0f} mm/day '
                                             '(% of volume per day)', extend='max', **bar)
    save(fig, 'fig2_twin_pycathy.png')

    fig, axes = plt.subplots(len(days), 3, figsize=(12, 7.8), sharex=True, layout='constrained')
    scale = dict(cmap=WATER, vmin=3, vmax=24)
    s = line.scheme
    a, b, m, n = [np.array(s[c], int) * cfg.ELEC_SPACING for c in 'abmn']
    pseudo = np.abs((a + b) / 2 - (m + n) / 2) / 2
    for k, d in enumerate(days):
        noisy = add_noise(rhoa[list(times).index(d * 86400)], 0, d * 86400)
        inv = invert(line.data(noisy))
        dots = axes[k, 0].scatter((a + b + m + n) / 4, pseudo, c=1000 / noisy, s=20, marker='s', lw=0, **scale)
        axes[k, 0].set_facecolor('#f3f3f1')
        axes[k, 1].tripcolor(mtri.Triangulation(*inv['nodes'].T, inv['tri']), inv['ec'], **scale)
        true_ec = 1000 / cfg.ARCHIE['rFluid_Archie'][0] * (cfg.POROSITY * grid.section(truth['sw'][row[d]])) ** 2
        axes[k, 2].pcolormesh(grid.x, grid.depth, true_ec, shading='nearest', **scale)
        axes[k, 0].set_title(title[d], loc='left', fontsize=9)
        for j, ax in enumerate(axes[k]):
            section_axes(ax, k == len(days) - 1, True, 'pseudo-depth (m)' if j == 0 else 'depth (m)')
            if j:
                draw_plants(ax)
    for ax, t in zip(axes[0], ('ECa from the simulated survey', 'EC inverted with pyGIMLi', 'True EC (pyCATHY + Archie)')):
        ax.annotate(t, (0.5, 1.22), xycoords='axes fraction', ha='center', weight='bold')
    fig.colorbar(dots, ax=axes, location='bottom', label='electrical conductivity (mS/m)', shrink=0.5, aspect=45,
                 extend='both')
    save(fig, 'fig3_twin_ert.png')


def end_labels(ax, x, items, gap):
    """Direct labels at the end of lines, pushed apart vertically so that they do not overlap (log or linear)."""
    last = -np.inf
    for y, text in sorted(items):
        pos = max(ax.transData.transform((x, y))[1], last + gap)
        last = pos
        ax.annotate(text, (x, ax.transData.inverted().transform((0, pos))[1]), xytext=(6, 0), va='center',
                    textcoords='offset points', annotation_clip=False)


def sensitivity_figure(forcing='single'):
    t = pd.read_csv(os.path.join(cfg.DATA, f'sensitivity_{forcing}.csv'))
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    zs = np.sort(t.zroot.unique())
    ends = []
    for k, z in enumerate(zs):
        g = t[t.zroot == z]
        ax.plot(g.day, 100 * g.sd_m, 'o-', color=DEPTHS(k / (len(zs) - 1)), lw=2, ms=6, mec='w')
        ends.append((100 * g.sd_m.iloc[-1], f'ZROOT {z:.2f} m'))
    ax.axhline(100 * cfg.TOLERANCE, color=TRUE, lw=1.3)
    ax.set_yscale('log')
    ax.set_yticks([0.1, 0.3, 1, 3, 10, 30], ['0.1', '0.3', '1', '3', '10', '30'])
    ax.minorticks_off()
    ax.annotate('success criterion, 5 cm', (t.day.max(), 100 * cfg.TOLERANCE), xytext=(0, 4), ha='right',
                textcoords='offset points', color=INK)
    ax.set_xlabel('days since the rain')
    ax.set_ylabel('best possible precision of ZROOT (cm)')
    fig.subplots_adjust(left=0.11, right=0.83, bottom=0.13, top=0.97)
    fig.canvas.draw()
    end_labels(ax, t.day.max(), ends, gap=14 * fig.dpi / 100)
    save(fig, f'fig5_detectability_{forcing}.png')


def da_figure(names):
    """Estimated ZROOT of each plant (columns) for each run (rows): members' 5-95 % range, mean and truth."""
    runs = []
    for n in names:
        d = os.path.join(cfg.DATA, 'da', n)
        with open(os.path.join(d, 'run.json')) as f:
            runs.append((json.load(f), pd.read_csv(os.path.join(d, 'params.csv'))))
    fig, axes = plt.subplots(len(runs), cfg.N_PLANTS, figsize=(11, 2.5 * len(runs) + 0.4), sharey=True, squeeze=False,
                             layout='constrained')
    for r, (info, t) in enumerate(runs):
        g = t.groupby('update')
        lo, hi, mean = g.quantile(0.05), g.quantile(0.95), g.mean()
        for i in range(cfg.N_PLANTS):
            ax, p, z = axes[r, i], f'ZROOT{i + 1}', cfg.ZROOT_TRUE[i]
            ax.axhspan(z - cfg.TOLERANCE, z + cfg.TOLERANCE, color=TRUE, alpha=0.15, lw=0)
            ax.axhline(z, color=TRUE, lw=1.3)
            ax.fill_between(mean.index, lo[p], hi[p], color='#2a78d6', alpha=0.25, lw=0)
            ax.plot(mean.index, mean[p], 'o-', color='#2a78d6', lw=2, ms=4)
            ax.set_ylim(1.5, 0)
            if r == 0:
                ax.set_title(f'plant {i + 1}, true {z:.2f} m', fontsize=9)
            ax.set_xlabel('ES-MDA iteration' if info['method'] == 'esmda' else 'day')
        label = {'enkf': 'EnKF', 'esmda': 'ES-MDA', 'pf': 'Particle filter', 'open': 'No assimilation'}[info['method']]
        loc = '' if info['loc'] == 'none' else f", {info['loc']}"
        axes[r, 0].set_ylabel(f'{label}{loc}\nZROOT (m)')
    save(fig, 'fig6_da_zroot.png')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['twin', 'sensitivity', 'da'])
    p.add_argument('runs', nargs='*')
    a = p.parse_args()
    if a.what == 'twin':
        twin_figures()
    elif a.what == 'sensitivity':
        sensitivity_figure()
    else:
        da_figure(a.runs)
