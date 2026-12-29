"""Figures of the paper, from the files written by the other scripts.

    python make_figures.py depth                what the active root depth is (figure 1)
    python make_figures.py twin                 water content, uptake, ECa, inverted EC (figures 2 and 3)
    python make_figures.py sensitivity          depth precision against days since rain (figure 4)
    python make_figures.py soils                days of uptake needed, by soil and ERT noise (figure 10)
    python make_figures.py da <run> [<run>]     estimated depths of the runs, one row per run (figure 5)
    python make_figures.py states <run>         maps and time series of a filter run (figures 6 to 9)
    python make_figures.py benchmark            methods and localisation compared, stage 1 (figure 11)
    python make_figures.py lift                 hydraulic lift on the agroforestry line (figure 12)

<run> is a folder of DATA/da. Every line, colour and symbol is named in the legend of its own figure,
and every figure through time has the forcing on top.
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import active_depth
import config as cfg
import line_model

INK, MUTED, TRUE = '#222222', '#666666', '#d9480f'
WATER = LinearSegmentedColormap.from_list('water', ['#eef4fb', '#a9c9ec', '#5a95d6', '#2a62a8', '#0f2f5c'])
UPTAKE = LinearSegmentedColormap.from_list('uptake', ['#ffffff', '#bfe3cd', '#62b58a', '#1f7f55', '#0a4029'])
DIFFERENCE = LinearSegmentedColormap.from_list('difference', ['#8a3b12', '#e0a37e', '#f2f2f0', '#7fb0e3', '#1c4f91'])
SPREAD = LinearSegmentedColormap.from_list('spread', ['#ffffff', '#c9bfe6', '#8672c4', '#3f2a86'])
BLUE = '#2a78d6'
DEPTHS = LinearSegmentedColormap.from_list('depths', ['#9ec5f4', '#2a78d6', '#0c2f5e'])
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False, 'text.color': INK,
                     'axes.labelcolor': '#444444', 'xtick.color': '#555555', 'ytick.color': '#555555',
                     'legend.frameon': False, 'axes.titlesize': 13})
MAX_DEPTH = 1.4


def save(fig, name):
    os.makedirs(cfg.FIGURES, exist_ok=True)
    path = os.path.join(cfg.FIGURES, name)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    print(path)


def top_legend(fig, handles, ncol=2):
    """Legend above the panels."""
    fig.legend(handles=handles, loc='outside upper left', ncol=ncol, handlelength=2.2, columnspacing=1.6)


RAIN, ET = '#5b6b7b', '#b07d00'


def forcing_panel(ax, forcing, days, step_h=3, surveys=None, shown=(), title='Forcing',
                  demands=(cfg.ET_PLANT, cfg.ET_BARE)):
    """Forcing against time (days): rain (bars as wide as the rain lasts), ET demand, surveys and days shown."""
    times, rain, demand = line_model.forcing_series(forcing, days, step_h)
    t, step = times[:-1] / 86400, step_h / 24
    day = np.arange(days)
    total = [1000 * rain[:-1][t // 1 == d].sum() * step * 86400 for d in day]
    wet = [(t[(t // 1 == d) & (rain[:-1] > 0)]) for d in day]
    for d, mm, hours in zip(day, total, wet):
        if mm:
            ax.bar(hours[0], mm, width=len(hours) * step, align='edge', color=RAIN, lw=0)
    for value, ls in zip(demands, ('-', (0, (2, 1.5)))):
        daily = [value * demand[:-1][t // 1 == d].sum() * step * 86400 for d in day]
        ax.step(np.r_[day, days], np.r_[daily, daily[-1]], where='post', color=ET, lw=2, ls=ls)
    top = 1.25 * max(total)
    if surveys is not None:
        ax.plot(surveys, np.full(len(surveys), 0.93 * top), '^', color=MUTED, ms=5, clip_on=False)
    for d in shown:
        ax.axvline(d, color=INK, lw=1.4, ls=':')
    ax.set(xlim=(0, days), ylim=(0, top), yticks=[0, 10, 20] if max(total) > 15 else [0, 5, 10])
    ax.set_ylabel('mm/day')
    if title:
        ax.set_title(title, loc='left')


def forcing_legend(surveys=True, shown=False, demands=('the plants', 'bare soil')):
    out = [Patch(color=RAIN, label='rain, total of the day (bar width = duration)'),
           Line2D([], [], color=ET, lw=2, label=f'ET demand of {demands[0]}'),
           Line2D([], [], color=ET, lw=2, ls=(0, (2, 1.5)), label=f'ET demand of {demands[1]}')]
    if surveys:
        out.append(Line2D([], [], color=MUTED, marker='^', ls='', ms=6, label='ERT survey'))
    if shown:
        out.append(Line2D([], [], color=INK, lw=1.4, ls=':', label='end of the days shown below'))
    return out


def sections_with_forcing(rows, cols, figsize, days, sharey=True, forcing='weekly', n_days=14, step_h=3, surveys=None):
    """Figure with a forcing strip on top of a grid of section panels. Returns (figure, axes of the sections)."""
    fig = plt.figure(figsize=figsize, layout='constrained')
    grid = fig.add_gridspec(rows + 1, cols, height_ratios=[0.6] + [1] * rows)
    strip = fig.add_subplot(grid[0, :])
    forcing_panel(strip, forcing, n_days, step_h, surveys, days, 'Forcing, by day of the run')
    strip.set_xticks(range(0, n_days + 1))
    axes = np.empty((rows, cols), object)
    for k in range(rows):
        for j in range(cols):
            axes[k, j] = fig.add_subplot(grid[k + 1, j], sharex=axes[0, 0], sharey=axes[0, 0] if sharey else None)
            axes[k, j].tick_params(labelbottom=k == rows - 1, labelleft=j == 0 or not sharey)
    return fig, axes


TRUE_BOX = Line2D([], [], color=TRUE, lw=1.8, label='true root zone: plant width and ZROOT')


def draw_plants(ax, zroot=cfg.ZROOT_TRUE, color=TRUE, ls='-'):
    for x, z in zip(cfg.PLANT_X, zroot):
        a, b = x - cfg.PLANT_WIDTH / 2, x + cfg.PLANT_WIDTH / 2
        ax.plot([a, a, b, b], [0, z, z, 0], color=color, ls=ls, lw=1.8, solid_capstyle='butt')


def section_axes(ax, last, first, ylabel='depth (m)', xlabel='distance along the line (m)'):
    ax.set_xlim(0, (cfg.N_ELEC - 1) * cfg.ELEC_SPACING)
    ax.set_ylim(MAX_DEPTH, 0)
    if first:
        ax.set_ylabel(ylabel)
    if last:
        ax.set_xlabel(xlabel)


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


def day_title(d):
    rain = 7 * ((d - 1) // 7)
    n = d - rain
    return f'Day {d}: {n} day{"s" if n > 1 else ""} after rain {2 if rain else 1}'


def depth_figure():
    fig, ax = plt.subplots(figsize=(8, 5.6), layout='constrained')
    r = np.linspace(0, 1, 2001)
    c = np.cumsum(active_depth.root_weight(r, 1.0))
    c /= c[-1]
    zs = np.sort(cfg.ZROOT_TRUE)
    for k, z in reversed(list(enumerate(zs))):
        color, z90 = DEPTHS(k / (len(zs) - 1)), active_depth.active_depth_unstressed(z)
        ax.plot(100 * c, r * z, color=color, lw=2.4, label=f'ZROOT {z:.2f} m, z90 {z90:.2f} m')
        ax.plot(90, z90, 'o', color=color, ms=9, mec='w', mew=1.5, zorder=5)
    ax.axvline(90, color=MUTED, ls=':', lw=1.4, zorder=0)
    handles, _ = ax.get_legend_handles_labels()
    handles += [Line2D([], [], marker='o', ls='', color=MUTED, ms=9, label='active root depth z90'),
                Line2D([], [], color=MUTED, ls=':', label='90 % of the uptake')]
    ax.legend(handles=handles, loc='lower left')
    ax.set(xlim=(0, 101), ylim=(0.95, 0), xlabel='share of the uptake above this depth (%)', ylabel='depth (m)')
    save(fig, 'fig1_active_depth.png')


def twin_figures(days=(1, 3, 6, 13)):
    import run_truth
    from line_ert import add_noise, invert

    truth, grid, line, times, rhoa = run_truth.twin('weekly', 14, 3, 24)
    row = {d: np.flatnonzero(truth['times'] == d * 86400)[0] for d in days}

    surveys = np.asarray(times) / 86400
    fig, axes = sections_with_forcing(len(days), 2, (11, 13), days, surveys=surveys)
    parts = {d: uptake_section(grid, truth, d) for d in days}
    top = max(np.percentile(q[q > 0], 98) for q, _ in parts.values())
    for k, d in enumerate(days):
        left, right = axes[k]
        water = left.pcolormesh(grid.x, grid.depth, cfg.POROSITY * grid.section(truth['sw'][row[d]]), cmap=WATER,
                                vmin=0.08, vmax=0.32, shading='nearest')
        left.set_title(day_title(d), loc='left')
        q, z90 = parts[d]
        roots = right.pcolormesh(grid.x, grid.depth, q, cmap=UPTAKE, vmin=0, vmax=top, shading='nearest')
        for x, z in zip(cfg.PLANT_X, z90):
            right.plot([x - cfg.PLANT_WIDTH / 2, x + cfg.PLANT_WIDTH / 2], [z, z], color=INK, lw=3)
        for ax in (left, right):
            draw_plants(ax)
            section_axes(ax, k == len(days) - 1, ax is left)
    bar = dict(location='bottom', shrink=0.9, aspect=30)
    fig.colorbar(water, ax=axes[:, 0], label='water content (m³/m³)', extend='both', **bar)
    fig.colorbar(roots, ax=axes[:, 1], label='root uptake (% of soil volume per day)', extend='max', **bar)
    top_legend(fig, [TRUE_BOX, Line2D([], [], color=INK, lw=3, label='active root depth z90: 90 % of uptake is above')] +
               forcing_legend(shown=True), ncol=2)
    save(fig, 'fig2_twin_pycathy.png')

    fig, axes = sections_with_forcing(len(days), 3, (14, 13), days, sharey=False, surveys=surveys)
    scale = dict(cmap=WATER, vmin=3, vmax=24)
    s = line.scheme
    a, b, m, n = [np.array(s[c], int) * cfg.ELEC_SPACING for c in 'abmn']
    pseudo = np.abs((a + b) / 2 - (m + n) / 2) / 2
    electrodes = np.arange(cfg.N_ELEC) * cfg.ELEC_SPACING
    for k, d in enumerate(days):
        noisy = add_noise(rhoa[list(times).index(d * 86400)], 0, d * 86400)
        inv = invert(line.data(noisy))
        dots = axes[k, 0].scatter((a + b + m + n) / 4, pseudo, c=1000 / noisy, s=30, marker='s', lw=0, **scale)
        axes[k, 0].plot(electrodes, 0 * electrodes + 0.03, 'v', color=INK, ms=4)
        axes[k, 0].set_facecolor('#f3f3f1')
        axes[k, 1].tripcolor(mtri.Triangulation(*inv['nodes'].T, inv['tri']), inv['ec'], **scale)
        true_ec = 1000 / cfg.ARCHIE['rFluid_Archie'][0] * (cfg.POROSITY * grid.section(truth['sw'][row[d]])) ** 2
        axes[k, 2].pcolormesh(grid.x, grid.depth, true_ec, shading='nearest', **scale)
        axes[k, 0].set_title(day_title(d), loc='left')
        for j, ax in enumerate(axes[k]):
            section_axes(ax, k == len(days) - 1, j < 2, 'pseudo-depth (m)' if j == 0 else 'depth (m)')
            if j:
                draw_plants(ax)
    for ax, t in zip(axes[0], ('ECa, simulated survey', 'EC inverted (pyGIMLi)', 'True EC (pyCATHY + Archie)')):
        ax.annotate(t, (0.5, 1.2), xycoords='axes fraction', ha='center', weight='bold')
    fig.colorbar(dots, ax=axes, location='bottom', label='electrical conductivity (mS/m)', shrink=0.6, aspect=45,
                 extend='both')
    top_legend(fig, [TRUE_BOX, Line2D([], [], marker='v', ls='', color=INK, ms=6, label='electrode'),
                     Line2D([], [], marker='s', ls='', color='#5a95d6', ms=7,
                            label='one measurement, at its pseudo-depth')] +
               forcing_legend(shown=True), ncol=3)
    save(fig, 'fig3_twin_ert.png')


def sensitivity_figure(forcing='single'):
    t = pd.read_csv(os.path.join(cfg.DATA, f'sensitivity_{forcing}.csv'))
    fig, (top, ax) = plt.subplots(2, 1, figsize=(8, 7.6), sharex=True, height_ratios=[1, 3.2], layout='constrained')
    forcing_panel(top, forcing, int(t.day.max()))
    zs = np.sort(t.zroot.unique())
    for k, z in reversed(list(enumerate(zs))):            # legend in the order of the curves
        g = t[t.zroot == z]
        ax.plot(g.day, 100 * g.sd_m, 'o-', color=DEPTHS(k / (len(zs) - 1)), lw=2.4, ms=8, mec='w',
                label=f'plant with true ZROOT {z:.2f} m')
    ax.axhline(100 * cfg.TOLERANCE, color=TRUE, lw=1.8, label='success criterion, 5 cm')
    ax.set_yscale('log')
    ax.set_yticks([1, 3, 10, 30], ['1', '3', '10', '30'])
    ax.minorticks_off()
    ax.set_xlabel('days since the rain')
    ax.set_ylabel('best precision of ZROOT\nfrom one survey (± cm)')
    ax.set_ylim(0.4, 90)
    ax.set_xticks(range(0, int(t.day.max()) + 1, 2))
    ax.legend(loc='upper right')
    top_legend(fig, forcing_legend(surveys=False), ncol=1)
    save(fig, f'fig4_detectability_{forcing}.png')


def days_needed(table, noise):
    """Days of uptake after which one survey gives each ZROOT within the tolerance, for a noise level (%)."""
    out = {}
    for z, g in table.groupby('zroot'):
        sd, day = g.sd_m.values * noise / cfg.NOISE_PCT, g.day.values
        k = np.flatnonzero(sd <= cfg.TOLERANCE)
        if not len(k):
            out[z] = np.nan
        elif k[0] == 0:
            out[z] = day[0]
        else:
            i = k[0]
            out[z] = np.interp(np.log(cfg.TOLERANCE), np.log(sd[[i, i - 1]]), day[[i, i - 1]])
    return pd.Series(out)


def soil_noise_figure(forcing='single', noises=(2, 5, 10, 20)):
    """Days of uptake needed after one rain, by rooting depth, soil (panels) and noise of the survey (curves)."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharex=True, sharey=True, layout='constrained')
    colors = [DEPTHS(k / (len(noises) - 1)) for k in range(len(noises))]
    for ax, soil in zip(axes.flat, cfg.SOILS):
        tag = '' if soil == 'loam' else f'_{soil}'
        t = pd.read_csv(os.path.join(cfg.DATA, f'sensitivity_{forcing}{tag}.csv'))
        last = t.day.max()
        for noise, color in zip(noises, colors):
            d = days_needed(t, noise)
            ax.plot(d.index, d, 'o-', color=color, lw=2.4, ms=8, mec='w')
            never = d.index[d.isna()]
            ax.plot(never, np.full(len(never), last + 1), 'x', color=color, ms=9, mew=2.4)
        porosity, _, alpha, n, ks = cfg.SOILS[soil]
        ax.set_title(f"{soil.replace('_', ' ').capitalize()}\nporosity {porosity}, α {alpha} 1/m, n {n}, Ks {24 * ks:.0f} cm/day",
                     loc='left')
        ax.axhline(last, color=MUTED, ls=':', lw=1.4)
        ax.set(xlim=(0.15, 0.95), ylim=(0, last + 2), xticks=np.sort(t.zroot.unique()), yticks=range(0, last + 1, 2))
    for ax in axes[:, 0]:
        ax.set_ylabel('days of uptake needed')
    for ax in axes[1]:
        ax.set_xlabel('true rooting depth ZROOT (m)')
    top_legend(fig, [Line2D([], [], color=c, marker='o', mec='w', ms=8, lw=2.4, label=f'ERT noise {n} %')
                     for n, c in zip(noises, colors)] +
               [Line2D([], [], color=MUTED, marker='x', ls='', ms=9, mew=2.4, label='not reached in 14 days'),
                Line2D([], [], color=MUTED, ls=':', label='end of the run')], ncol=3)
    save(fig, 'fig10_soil_and_noise.png')


METHOD = {'enkf': 'EnKF', 'esmda': 'ES-MDA', 'pf': 'Particle filter', 'open': 'No assimilation'}


def da_figure(names):
    """Estimated ZROOT of each plant (columns) for each run (rows): members' 5-95 % range, mean and truth."""
    runs = []
    for n in names:
        d = os.path.join(cfg.DATA, 'da', n)
        with open(os.path.join(d, 'run.json')) as f:
            runs.append((json.load(f), pd.read_csv(os.path.join(d, 'params.csv'))))
    # the forcing goes right above the first run that has a time axis (ES-MDA has iterations)
    timed = [k for k, (info, _) in enumerate(runs) if info['method'] != 'esmda']
    rows = list(range(len(runs)))
    if timed:
        rows.insert(timed[0], 'forcing')
    fig = plt.figure(figsize=(13, 3.6 * len(runs) + 3), layout='constrained')
    spec = fig.add_gridspec(len(rows), cfg.N_PLANTS, height_ratios=[0.5 if k == 'forcing' else 1 for k in rows])
    axes = np.empty((len(runs), cfg.N_PLANTS), object)
    for line, k in enumerate(rows):
        for i in range(cfg.N_PLANTS):
            ax = fig.add_subplot(spec[line, i])
            ax.tick_params(labelleft=i == 0)
            if k != 'forcing':
                axes[k, i] = ax
                continue
            info, t = runs[timed[0]]
            forcing_panel(ax, info['forcing'], info['days'], info['stepH'], t['update'].unique()[1:], title=None)
            ax.set_xlim(-0.4, info['days'] + 0.4)         # the axis of the panels below
            ax.set_xticks(range(0, info['days'] + 1, 7))
            if i:
                ax.set_ylabel('')
            ax.set_title(f'plant {i + 1}\ntrue {cfg.ZROOT_TRUE[i]:.2f} m')
    for r, (info, t) in enumerate(runs):
        g = t.groupby('update')
        lo, hi, mean = g.quantile(0.05), g.quantile(0.95), g.mean()
        for i in range(cfg.N_PLANTS):
            ax, p, z = axes[r, i], f'ZROOT{i + 1}', cfg.ZROOT_TRUE[i]
            ax.axhspan(z - cfg.TOLERANCE, z + cfg.TOLERANCE, color=TRUE, alpha=0.18, lw=0)
            ax.axhline(z, color=TRUE, lw=1.8)
            ax.fill_between(mean.index, lo[p], hi[p], color=BLUE, alpha=0.25, lw=0)
            ax.plot(mean.index, mean[p], 'o-', color=BLUE, lw=2.2, ms=5)
            ax.set_ylim(1.2, 0)
            ax.set_xticks(range(info['iter'] + 1) if info['method'] == 'esmda' else range(0, info['days'] + 1, 7))
            if info['method'] != 'esmda':
                ax.set_xlim(-0.4, info['days'] + 0.4)
            if r == 0 and not timed:
                ax.set_title(f'plant {i + 1}\ntrue {z:.2f} m')
            ax.set_xlabel('iteration (0 = prior)' if info['method'] == 'esmda' else 'day (0 = prior)')
        loc = '' if info['loc'] == 'none' else f", {info['loc']}"
        axes[r, 0].set_ylabel(f"{METHOD[info['method']]}{loc}\nrooting depth ZROOT (m)")
    top_legend(fig, [Line2D([], [], color=BLUE, marker='o', lw=2.2, ms=5, label='ensemble mean, after each update'),
                     Patch(color=BLUE, alpha=0.25, label='5 to 95 % of the members'),
                     Line2D([], [], color=TRUE, lw=1.8, label='true ZROOT'),
                     Patch(color=TRUE, alpha=0.18, label='success: within 5 cm of the truth')] +
               (forcing_legend() if timed else []), ncol=3)
    save(fig, 'fig5_da_zroot.png')


def benchmark_figure(stage='1'):
    """Error of the final ZROOT by method and localisation (columns), one dot per seed, one colour per plant."""
    import score

    t = score.score_stage(stage)
    names = {'none': 'no\nlocalisation', 'covariance': 'covariance', 'exclusion': 'data\nexclusion'}
    order = [(m, l) for m in ('open', 'pf') for l in ('none',)] + \
            [(m, l) for m in ('enkf', 'esmda') for l in ('none', 'covariance', 'exclusion')]
    order = [c for c in order if ((t.method == c[0]) & (t['loc'] == c[1])).any()]
    zs = np.sort(t.zroot.unique())
    fig, axes = plt.subplots(2, 1, figsize=(12, 9.5), sharex=True, height_ratios=[2, 1], layout='constrained')
    for k, (m, l) in enumerate(order):
        c = t[(t.method == m) & (t['loc'] == l)]
        for i, z in enumerate(zs):
            e = 100 * c[c.zroot == z].error
            axes[0].plot(np.full(len(e), k + (i - 2) * 0.14), e, 'o', color=DEPTHS(i / (len(zs) - 1)), ms=9, mec='w')
        for x, column, color in ((-0.18, 'recovered', BLUE), (0.18, 'covered', '#9aa5b1')):
            axes[1].bar(k + x, 100 * c[column].mean(), width=0.32, color=color)
    axes[0].axhspan(0, 100 * cfg.TOLERANCE, color=TRUE, alpha=0.18, lw=0)
    axes[0].set_ylabel('error of the final ZROOT (cm)')
    axes[0].set_ylim(bottom=0)
    axes[1].axhline(90, color=MUTED, ls=':', lw=1.4)
    axes[1].set(ylim=(0, 105), ylabel='share of plants\nand seeds (%)')
    axes[1].set_xticks(range(len(order)), [METHOD[m] + ('\n' + names[l] if m in ('enkf', 'esmda') else '') for m, l in order])
    top_legend(fig, [Line2D([], [], color=DEPTHS(i / (len(zs) - 1)), marker='o', ls='', ms=9, mec='w',
                            label=f'plant with true ZROOT {z:.2f} m, one dot per seed') for i, z in enumerate(zs)] +
               [Patch(color=TRUE, alpha=0.18, label='success: within 5 cm of the truth'),
                Patch(color=BLUE, label='recovered within 5 cm'),
                Patch(color='#9aa5b1', label='truth inside the 5 to 95 % range of the members'),
                Line2D([], [], color=MUTED, ls=':', label='90 %, expected for a correct range')], ncol=2)
    save(fig, 'fig11_benchmark_stage1.png')


def load_scores(stages, tables=None):
    """Score tables of some stages in one table. tables: paths of saved ones, to redraw without the runs."""
    import pandas as pd

    import score

    t = pd.concat([pd.read_csv(f) for f in tables] if tables else [score.score_stage(s) for s in stages],
                  ignore_index=True)
    defaults = dict(noise=10, err=10, nens=32, inflate=1.0, twin='easy', fit='roots', start='uniform')
    for column, default in defaults.items():               # the first tables do not hold them all
        t[column] = t[column].fillna(default) if column in t else default
    return t[(t['loc'] == 'none') & t.method.isin(['enkf', 'esmda'])]


def pick(t, method, noise=10, err=10, nens=32, inflate=1.0, twin='easy', fit='roots', start='uniform'):
    return t[(t.method == method) & (t.noise == noise) & (t.err == err) & (t.nens == nens) &
             (t.inflate == inflate) & (t.twin == twin) & (t.fit == fit) & (t.start == start)]


def error_and_spread(rows, name, xmax=7):
    """Mean error against mean spread, and coverage. rows: (label, score rows), or (group title, None)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 1.3 + 0.44 * len(rows)), sharey=True, width_ratios=[1.7, 1],
                             layout='constrained')
    for k, (_, c) in enumerate(rows):
        if c is None:
            continue
        error, sd, covered = 100 * c.error.mean(), 100 * c.sd.mean(), 100 * c.covered.mean()
        axes[0].plot([error, sd], [k, k], color='#c8ccd2', lw=3, zorder=1)
        axes[0].plot(error, k, 'o', color=TRUE, ms=10, mec='w')
        axes[0].plot(sd, k, 'o', color=BLUE, ms=10, mec='w')
        axes[1].barh(k, covered, height=0.55, color='#9aa5b1')
        inside = covered > 15
        axes[1].text(covered + (-2 if inside else 2), k, f'{covered:.0f} %', va='center',
                     ha='right' if inside else 'left', fontsize=11)
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows])
    for label, (_, c) in zip(axes[0].get_yticklabels(), rows):
        label.set_fontweight('bold' if c is None else 'normal')
    axes[0].set_ylim(len(rows) - 0.4, -0.6)
    axes[0].set(xlim=(0, xmax), xlabel='cm')
    axes[1].axvline(90, color=MUTED, ls=':', lw=1.4)
    axes[1].set(xlim=(0, 102), xticks=[0, 30, 60, 90], xlabel='truth inside the 5 to 95 % range (%)')
    for ax in axes:
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='x', alpha=0.25)
    top_legend(fig, [Line2D([], [], color=TRUE, marker='o', ls='', ms=10, label='mean error of the final ZROOT'),
                     Line2D([], [], color=BLUE, marker='o', ls='', ms=10, label='mean spread given by the DA'),
                     Line2D([], [], color=MUTED, ls=':', label='90 %, expected for a correct range')], ncol=3)
    save(fig, name)


def spread_figure(tables=None):
    """Why the spread is too small: stage 2, with the stage 1 runs it is compared with."""
    t = load_scores('12', tables)
    rows = [('Clean data (5 % noise, independent)', None)]
    rows += [(f'EnKF, {n} members' + (f', inflation {i}' if i > 1 else ''), pick(t, 'enkf', 5, 5, n, i))
             for n in (32, 128) for i in (1.0, 1.05)]
    rows += [('Realistic noise (10 %, 70 % repeated)', None)]
    rows += [(METHOD[m] + (', ERT error doubled in the DA' if e == 20 else ''), pick(t, m, err=e))
             for m in ('enkf', 'esmda') for e in (10, 20)]
    rows += [('Realistic noise, harder twin', None)]
    rows += [(METHOD[m], pick(t, m, twin='hard')) for m in ('enkf', 'esmda')]
    error_and_spread(rows, 'fig13_benchmark_stage2.png')


def wrong_model_figure(tables=None):
    """Error in the soil, the Archie law or the starting water (stage 3), and the soil estimated by the DA."""
    t = load_scores('123', tables)
    groups = [('Nothing wrong in the model', dict()), ('Wrong soil', dict(twin='soil')),
              ('Wrong Archie law', dict(twin='archie')), ('Wrong starting water', dict(twin='water')),
              ('Wrong soil and starting water', dict(twin='hard')),
              ('Same, soil estimated', dict(twin='hard', fit='soil')),
              ('Same, soil estimated, ERT error doubled', dict(twin='hard', fit='soil', err=20)),
              ('Nothing wrong, soil estimated', dict(fit='soil'))]
    rows = []
    for title, options in groups:
        cases = [(METHOD[m], pick(t, m, **options)) for m in ('enkf', 'esmda')]
        if all(len(c) for _, c in cases):
            rows += [(title, None)] + cases
    error_and_spread(rows, 'fig14_benchmark_stage3.png', xmax=8)


def remedy_figure(tables=None):
    """Uneven starting water in the ensemble, and Archie law estimated, against the same twins without them."""
    t = load_scores(['1', '2', '3', 'remedy'], tables)
    uneven, law = ('own uneven start', dict(start='uneven')), ('Archie law estimated', dict(fit='archie'))
    groups = [('Nothing wrong in the model', {}, None), ('Wrong starting water', dict(twin='water'), uneven),
              ('Wrong soil and starting water', dict(twin='hard'), uneven),
              ('Wrong Archie law', dict(twin='archie'), law),
              ('Wrong starting water and Archie law', dict(twin='field'),
               ('both remedies', dict(start='uneven', fit='archie')))]
    rows = []
    for title, twin, remedy in groups:
        rows.append((title, None))
        for m in ('enkf', 'esmda'):
            cases = [(METHOD[m], pick(t, m, **twin))]
            if remedy:
                cases.append((f'{METHOD[m]}, {remedy[0]}', pick(t, m, **twin, **remedy[1])))
            rows += [c for c in cases if len(c[1])]       # the last twin was only run with the remedies
    error_and_spread(rows, 'fig16_benchmark_remedies.png', xmax=8)


def assumed_error_figure(tables=None):
    """The remedies with the ERT error given to the DA at 10 % and doubled."""
    t = load_scores(['remedy', 'spread'], tables)
    groups = [('Wrong starting water', dict(twin='water', start='uneven')),
              ('Wrong soil and starting water', dict(twin='hard', start='uneven')),
              ('Wrong Archie law', dict(twin='archie', fit='archie')),
              ('Wrong starting water and Archie law', dict(twin='field', start='uneven', fit='archie'))]
    rows = []
    for title, case in groups:
        rows.append((title, None))
        rows += [(f'{METHOD[m]}, {err} % assumed', pick(t, m, err=err, **case))
                 for m in ('enkf', 'esmda') for err in (10, 20)]
    error_and_spread(rows, 'fig17_benchmark_assumed_error.png', xmax=5)


def frequency_figure(tables=None):
    """Error, spread and time to a stable estimate against the time between two surveys."""
    t = load_scores(['frequency'], tables)
    hours, names = [168, 24, 6], ['weekly', 'daily', '6-hourly']
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), layout='constrained', width_ratios=[1, 1, 1.5])
    for ax, m in zip(axes, ('enkf', 'esmda')):
        g = [t[(t.method == m) & (t.freqH == h)] for h in hours]
        for k, c in enumerate(g):
            per_seed = 100 * c.groupby('seed').error.mean()
            ax.plot(k + 0.08 * (np.arange(len(per_seed)) - 1), per_seed, 'o', color=TRUE, ms=6, alpha=0.4, mew=0)
            ax.text(k, 0.12, f'{100 * c.covered.mean():.0f} %', ha='center', color='#444444', fontsize=12)
        ax.plot(range(3), [100 * c.error.mean() for c in g], 'o-', color=TRUE, lw=2, ms=10, mec='w')
        ax.plot(range(3), [100 * c.sd.mean() for c in g], 'o-', color=BLUE, lw=2, ms=10, mec='w')
        ax.set_xticks(range(3), names)
        ax.set(xlim=(-0.4, 2.4), ylim=(0, 5), title=METHOD[m], ylabel='cm')
    order = np.argsort(cfg.ZROOT_TRUE)
    colors = DEPTHS([0.0, 0.5, 1.0])
    ax = axes[2]
    for j, h in enumerate(hours):
        for k, plant in enumerate(order):
            c = t[(t.method == 'enkf') & (t.freqH == h) & (t.plant == plant + 1)].sort_values('seed')
            x = k + 0.25 * (j - 1) + 0.06 * (np.arange(len(c)) - 1)
            ok = c.first_update.notna().to_numpy()
            ax.plot(x[ok], c.first_update[ok], 'o', color=colors[j], ms=8, mec='w', zorder=3)
            ax.plot(x[~ok], np.full((~ok).sum(), 30.5), 'x', color=colors[j], ms=8, mew=2, zorder=3)
    ax.axhline(28, color=MUTED, ls=':', lw=1.4)
    ax.set_xticks(range(len(order)), [f'{cfg.ZROOT_TRUE[p]:.2f}' for p in order])
    ax.set_yticks([0, 7, 14, 21, 28, 30.5], ['0', '7', '14', '21', '28', 'not yet'])
    ax.set(ylim=(-1, 32), xlabel='true root depth (m)', ylabel='day', title='EnKF: within 5 cm for good since day')
    for ax in axes:
        ax.grid(axis='y', alpha=0.25)
    top_legend(fig, [Line2D([], [], color=TRUE, marker='o', lw=2, ms=9, label='mean error (pale: each seed)'),
                     Line2D([], [], color=BLUE, marker='o', lw=2, ms=9, label='mean spread given by the DA'),
                     Line2D([], [], ls='', label='%: truth inside the 5 to 95 % range')] +
               [Line2D([], [], color=c, marker='o', ls='', ms=8, label=f'{n} surveys') for c, n in zip(colors, names)],
               ncol=3)
    save(fig, 'fig18_benchmark_frequency.png')


def repeated_figure(tables=None):
    """ERT errors that repeat between surveys: ignored by the DA, one offset per quadrupole, change since the first."""
    t = load_scores(['frequency', 'repeated'], tables)
    t['repeated'] = t.repeated.fillna('ignore') if 'repeated' in t else 'ignore'
    rows = []
    for title, h in (('Daily surveys', 24), ('6-hourly surveys', 6)):
        rows.append((title, None))
        rows += [(f'{METHOD[m]}, {label}', t[(t.freqH == h) & (t.method == m) & (t.repeated == kind)])
                 for m in ('enkf', 'esmda') for kind, label in (('ignore', 'repetition ignored'), ('offset', 'offsets'),
                                                                ('difference', 'change since first'))]
    error_and_spread(rows, 'fig19_benchmark_repeated.png', xmax=5)


def lift_runs_figure(table=None):
    """Tree depth, crop depth and lift conductance estimated on the agroforestry line, one dot per run."""
    import pandas as pd

    import score

    t = pd.read_csv(table) if table else score.score_parameters('lift', ['lift', 'surveys', 'noise'])
    lifts = {'both': 'lift in truth\nand model', 'truth': 'lift in the\ntruth only', 'model': 'lift in the\nmodel only'}
    panels = [('tree', 'tree root depth (m)'), ('crop', 'crop root depth (m)'), ('lift', 'conductance (10⁻⁹ 1/s)')]
    colors = {2: BLUE, 10: '#e08a1e'}
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), layout='constrained')
    for ax, (parameter, label) in zip(axes, panels):
        for k, lift in enumerate(lifts):
            c = t[(t.parameter == parameter) & (t.lift == lift)]
            if c.empty:
                ax.text(k, 2.0, 'not\nestimated', ha='center', va='center', color=MUTED, fontsize=11)
                continue
            ax.plot([k - 0.42, k + 0.42], [c.truth.iloc[0]] * 2, color=TRUE, lw=2.5, zorder=1)
            for i, noise in enumerate(colors):
                for j, surveys in enumerate(('dawn', 'dusk_dawn')):
                    r = c[(c.noise == noise) & (c.surveys == surveys)].sort_values('seed')
                    x = k + (2 * i + j - 1.5) * 0.21 + 0.05 * (np.arange(len(r)) - 1)
                    ax.errorbar(x, r.estimate, r.sd, fmt='o' if j == 0 else 's', ms=7, color=colors[noise],
                                mfc=colors[noise] if j == 0 else 'w', mew=1.6, elinewidth=1.4, zorder=2)
        ax.set_xticks(range(3), lifts.values())
        ax.set(xlim=(-0.5, 2.5), title=label)
        ax.grid(axis='y', alpha=0.25)
    axes[0].set_ylim(2.05, 2.65)
    axes[2].set_ylim(-0.1, 4.8)
    top_legend(fig, [Line2D([], [], color=TRUE, lw=2.5, label='truth')] +
               [Line2D([], [], color=colors[n], marker=m, mfc=colors[n] if m == 'o' else 'w', ls='', ms=7, mew=1.6,
                       label=f'{text}, survey at {when}') for n, text in ((2, '2 % noise'), (10, '10 % noise, 70 % repeated'))
                for m, when in (('o', 'dawn'), ('s', 'dusk and dawn'))], ncol=3)
    save(fig, 'fig15_lift_runs.png')


def lift_figure(days=(8, 17, 26), n_days=28, step_h=3):
    """Figure 12: water moved by the lift during one night, and what it changes in the ERT data."""
    import agroforestry as agro

    agro.use()
    truth, grid, _, times, rhoa = agro.twin(True, 'dawn', 'single', n_days, step_h)
    none, _, _, _, rhoa_none = agro.twin(False, 'dawn', 'single', n_days, step_h)
    per_day = 24 // step_h

    def night(run, day):                                  # change of the water content from 21:00 to 06:00 (%)
        a, b = (grid.section(run['sw'][k]) for k in (day * per_day - 1, day * per_day + 6 // step_h))
        return 100 * cfg.POROSITY * (b - a)

    fig = plt.figure(figsize=(13, 9.6), layout='constrained')
    gs = fig.add_gridspec(3, 3, height_ratios=[0.6, 1.15, 0.95])
    strip = fig.add_subplot(gs[0, :])
    dawn = times / 86400
    forcing_panel(strip, 'single', n_days, step_h, dawn, days, 'Forcing, by day of the run', (agro.ET_TREE, agro.ET_CROP))
    strip.set_xticks(range(0, n_days + 1, 2))
    limit = 0.6                                           # % of soil volume
    for j, day in enumerate(days):
        ax = fig.add_subplot(gs[1, j])
        x, z = np.meshgrid(grid.x, grid.depth)
        im = ax.pcolormesh(x, z, night(truth, day) - night(none, day), cmap=DIFFERENCE, vmin=-limit, vmax=limit,
                           shading='gouraud', rasterized=True)
        for tree in agro.TREE_X:
            ax.plot(tree + agro.TREE_REACH * np.array([-1, -1, 1, 1]), agro.TRUTH['tree'] * np.array([0, 1, 1, 0]),
                    color=TRUE, lw=1.6, ls='--')
            ax.plot(tree + agro.TREE_HALF * np.array([-1, 1]), [0, 0], color=TRUE, lw=6, solid_capstyle='butt',
                    clip_on=False)
        ax.axhline(agro.TRUTH['crop'], color=INK, lw=1.2, ls=':')
        ax.set(xlim=(0, 23.5), ylim=(3, 0), title=f'Night before day {day}, 06:00', xlabel='distance along the line (m)')
        if j == 0:
            ax.set_ylabel('depth (m)')
        else:
            ax.tick_params(labelleft=False)
    fig.colorbar(im, ax=fig.axes[1:4], label='water added (blue) or taken (brown)\nby the lift (% of soil volume)',
                 extend='both', pad=0.01)
    ax = fig.add_subplot(gs[2, :])
    effect = 100 * np.abs(rhoa / rhoa_none - 1)
    for value, color, label in ((effect.max(1), '#0c2f5e', 'largest of all measurements'),
                                (np.percentile(effect, 90, axis=1), BLUE, '10 % of the measurements are above'),
                                (np.median(effect, axis=1), '#9ec5f4', 'median')):
        ax.plot(dawn, value, color=color, lw=2.2, label=label)
    ax.set(xlim=(0, n_days), ylim=(0, None), xlabel='day', ylabel='effect of the lift on\nthe ERT data at dawn (%)')
    ax.set_xticks(range(0, n_days + 1, 2))
    ax.grid(axis='y', alpha=0.25)
    ax.legend(loc='upper left')
    handles = forcing_legend(shown=True, demands=('the trees', 'the crop'))
    handles[-1].set_label('nights shown below')
    top_legend(fig, handles + [Line2D([], [], color=TRUE, lw=6, label='tree strip'),
                               Line2D([], [], color=TRUE, lw=1.6, ls='--', label='zone reached by the tree roots'),
                               Line2D([], [], color=INK, lw=1.2, ls=':', label='root depth of the crop')], ncol=3)
    save(fig, 'fig12_hydraulic_lift.png')


def maps_figure(run, get, days, cmap, label, name, limits, step, spread, survey):
    """Sections for some days (rows): truth, ensemble mean, their difference and the spread of the members.

    The estimated root zone is the mean ZROOT after the survey of day d + survey (-1: the one in use during day d).
    """
    method = METHOD[run.info['method']]
    fig, axes = sections_with_forcing(len(days), 4, (13.5, 13), days, forcing=run.info['forcing'],
                                      n_days=run.info['days'], step_h=run.info['stepH'],
                                      surveys=run.params['update'].unique()[1:])
    for k, d in enumerate(days):
        true, members = get(d)
        mean = members.mean(0)
        main = axes[k, 0].pcolormesh(run.grid.x, run.grid.depth, true, cmap=cmap, vmin=limits[0], vmax=limits[1],
                                     shading='nearest')
        axes[k, 1].pcolormesh(run.grid.x, run.grid.depth, mean, cmap=cmap, vmin=limits[0], vmax=limits[1],
                              shading='nearest')
        diff = axes[k, 2].pcolormesh(run.grid.x, run.grid.depth, mean - true, cmap=DIFFERENCE, vmin=-step, vmax=step,
                                     shading='nearest')
        sd = axes[k, 3].pcolormesh(run.grid.x, run.grid.depth, members.std(0, ddof=1), cmap=SPREAD, vmin=0,
                                   vmax=spread, shading='nearest')
        axes[k, 0].set_title(day_title(d), loc='left')
        for j, ax in enumerate(axes[k]):
            draw_plants(ax)
            if j:
                draw_plants(ax, run.zroot(d + survey).mean(0), INK, (0, (3, 2)))
            section_axes(ax, k == len(days) - 1, j == 0, xlabel='distance (m)')
    for ax, t in zip(axes[0], ('Truth', f'{method} mean', f'{method} minus truth', 'Spread of the members')):
        ax.annotate(t, (0.5, 1.2), xycoords='axes fraction', ha='center', weight='bold')
    bar = dict(location='bottom', aspect=30)
    fig.colorbar(main, ax=axes[:, :2], label=label, extend='max' if limits[0] == 0 else 'both', shrink=0.7, **bar)
    b = fig.colorbar(diff, ax=axes[:, 2], label='difference, same unit', extend='both', shrink=0.8, **bar)
    b.set_ticks([-step, 0, step], labels=[f'−{step:g}', '0', f'+{step:g}'])
    b = fig.colorbar(sd, ax=axes[:, 3], label='standard deviation, same unit', extend='max', shrink=0.8, **bar)
    b.set_ticks([0, spread / 2, spread], labels=['0', f'{spread / 2:g}', f'{spread:g}'])
    top_legend(fig, [TRUE_BOX, Line2D([], [], color=INK, ls=(0, (3, 2)), lw=1.8,
                                      label=f'{method} root zone: mean ZROOT ' +
                                      ('used that day' if survey else 'after the survey of that day'))] +
               forcing_legend(shown=True), ncol=2)
    save(fig, name)


def series_figure(run, value, ylabel, name, points, depths, axis=None):
    """Truth and ensemble through time at a few depths, one panel per place along the line."""
    method, colors = METHOD[run.info['method']], ('#2a78d6', '#eb6834', '#1baf7a')
    n = len(points) // 2
    surveys = run.params['update'].unique()[1:]
    fig = plt.figure(figsize=(12, 3.5 * n + 4), layout='constrained')
    spec = fig.add_gridspec(n + 1, 2, height_ratios=[0.55] + [1] * n)
    for j in range(2):                                    # the same forcing above both columns
        ax = fig.add_subplot(spec[0, j])
        forcing_panel(ax, run.info['forcing'], run.info['days'], run.info['stepH'], surveys)
        ax.set_xticks(range(0, run.info['days'] + 1, 2))
        ax.tick_params(labelbottom=False, labelleft=j == 0)
        if j:
            ax.set_ylabel('')
    axes = np.empty((n, 2), object)
    for k in range(2 * n):
        i, j = divmod(k, 2)
        axes[i, j] = fig.add_subplot(spec[i + 1, j], sharex=axes[0, 0], sharey=axes[0, 0])
        axes[i, j].tick_params(labelbottom=i == n - 1, labelleft=j == 0)
    for ax, (x, title) in zip(axes.flat, points):
        for day in np.unique(run.times[run.rain > 0] // 86400):
            ax.axvspan(day, day + cfg.RAIN_HOURS / 24, color='#9aa5b1', alpha=0.45, lw=0)
        for z, color in zip(depths, colors):
            t, t_true, true, members = run.series(x, z)
            v = value(members)
            ax.fill_between(t, np.quantile(v, 0.05, 1), np.quantile(v, 0.95, 1), color=color, alpha=0.25, lw=0)
            ax.plot(t, v.mean(1), color=color, lw=2)
            ax.plot(t_true, value(true), color=INK, lw=1.3, ls=(0, (3, 2)))
        ax.plot(surveys, 0 * surveys + 0.03, '^', color=MUTED, ms=5, transform=ax.get_xaxis_transform(), clip_on=False)
        ax.set_title(title, loc='left')
        ax.set_xlim(0, run.info['days'])
        ax.set_xticks(range(0, run.info['days'] + 1, 2))
        if axis:
            axis(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes[-1]:
        ax.set_xlabel('day')
    top_legend(fig, [Line2D([], [], color=c, lw=2, label=f'{method} mean at {z:.2f} m depth') for z, c in zip(depths, colors)] +
               [Patch(color=colors[0], alpha=0.25, label='5 to 95 % of the members, in the same colour'),
                Line2D([], [], color=INK, lw=1.3, ls=(0, (3, 2)), label='truth'),
                Patch(color='#9aa5b1', alpha=0.45, label='hours of rain')] + forcing_legend(), ncol=2)
    save(fig, name)


def states_figures(name, days=(1, 3, 6, 13), depths=(0.10, 0.30, 0.60)):
    from da_states import FilterRun, saturation

    run = FilterRun(name)
    tag = run.info['method']
    maps_figure(run, lambda d: [cfg.POROSITY * saturation(p) for p in (run.true(run.step(d)), run.members(run.step(d)))],
                days, WATER, 'water content (m³/m³)', f'fig6_{tag}_water_content.png', (0.08, 0.32), 0.006, 0.010, 0)
    maps_figure(run, run.uptake, days, UPTAKE, 'root uptake during the day (% of soil volume)', f'fig7_{tag}_uptake.png',
                (0, 5), 1.0, 1.0, -1)

    points = [(x, f'Plant {i + 1}, true ZROOT {z:.2f} m') for i, (x, z) in enumerate(zip(cfg.PLANT_X, cfg.ZROOT_TRUE))]
    points.append((0.6, 'Bare soil, x = 0.6 m'))

    def log_suction(ax):
        ax.set_yscale('log')
        ax.set_ylim(15, 0.12)
        ax.set_yticks([0.2, 0.5, 1, 2, 5, 10], ['−0.2', '−0.5', '−1', '−2', '−5', '−10'])
        ax.minorticks_off()

    series_figure(run, saturation, 'saturation (-)', f'fig8_{tag}_saturation.png', points, depths)
    series_figure(run, lambda p: -np.minimum(p, -1e-3), 'pressure head (m)', f'fig9_{tag}_pressure_head.png', points,
                  depths, log_suction)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['depth', 'twin', 'sensitivity', 'soils', 'da', 'states', 'benchmark', 'spread', 'lift', 'lift_runs', 'wrong_model',
                                'remedy', 'assumed_error', 'frequency', 'repeated'])
    p.add_argument('runs', nargs='*')
    a = p.parse_args()
    if a.what == 'depth':
        depth_figure()
    elif a.what == 'twin':
        twin_figures()
    elif a.what == 'sensitivity':
        sensitivity_figure()
    elif a.what == 'soils':
        soil_noise_figure()
    elif a.what == 'benchmark':
        benchmark_figure()
    elif a.what == 'spread':
        spread_figure(a.runs)  # optional: saved score tables
    elif a.what == 'wrong_model':
        wrong_model_figure(a.runs)
    elif a.what == 'remedy':
        remedy_figure(a.runs)
    elif a.what == 'assumed_error':
        assumed_error_figure(a.runs)
    elif a.what == 'frequency':
        frequency_figure(a.runs)
    elif a.what == 'repeated':
        repeated_figure(a.runs)
    elif a.what == 'lift_runs':
        lift_runs_figure(*a.runs)
    elif a.what == 'lift':
        lift_figure()
    elif a.what == 'da':
        da_figure(a.runs)
    else:
        for run_name in a.runs:
            states_figures(run_name)
