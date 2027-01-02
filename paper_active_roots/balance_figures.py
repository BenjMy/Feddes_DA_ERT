"""Figures of the true water balance of the two lines, from the files of line_balance.py.

    python balance_figures.py

balance_budget.png     where the water came from and went, per plant
balance_plants_map.png the same terms per ground cell and day, plant line
balance_lift.png       effect of hydraulic lift along the agroforestry line
"""
import numpy as np

import agroforestry as agro
import config as cfg
import line_balance
import make_figures as mf
from make_figures import plt

BLUE, ORANGE, AQUA, YELLOW, VIOLET, PINK = '#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2', '#ee7fac'
# term of the budget: label, colour
PARTS = {
    'rain': ('rain', BLUE),
    'storage_root': ('change of root-zone storage', ORANGE),
    'lateral': ('sideways flow in the soil', AQUA),
    'et': ('evapotranspiration', YELLOW),
    'storage_below': ('change of storage below the roots', PINK),
    'root_transfer': ('moved by tree roots (hydraulic lift)', VIOLET),
}
GAIN = {'rain': 1, 'et': -1, 'lateral': -1, 'root_transfer': -1, 'storage_root': -1, 'storage_below': -1}


def budget_panel(ax, table, names, title):
    """Water brought to each group (up) and taken from it (down), mm."""
    for k, name in enumerate(names):
        up = down = 0.0
        for term, (_, color) in PARTS.items():
            v = GAIN[term] * table.loc[(name, 0.0), term]
            if abs(v) < 0.3:
                continue
            base = up if v > 0 else down
            ax.bar(k, v, 0.62, bottom=base, color=color, edgecolor='white', lw=1.5)
            if abs(v) > 12:
                ax.text(k, base + v / 2, f'{abs(v):.0f}', ha='center', va='center', fontsize=11,
                        color='white' if color in (BLUE, VIOLET) else mf.INK)
            up, down = (up + v, down) if v > 0 else (up, down + v)
    ax.axhline(0, color=mf.INK, lw=1)
    ax.set_xticks(range(len(names)), [n.replace(' roots', '\nroots', 1).replace('over tree', 'over\ntree')
                                      .replace('bare ', 'bare\n') for n in names])
    ax.set_title(title, loc='left')
    ax.tick_params(axis='x', length=0)


def budget(runs):
    plants = [n for _, n in sorted(zip(cfg.ZROOT_TRUE, line_balance.GROUPS['plants']))] + ['bare soil']
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.6), layout='constrained', sharey=True, width_ratios=[6, 3.2, 3.2])
    budget_panel(axes[0], runs['plants'][3], plants, 'Plant line, 80 mm of rain')
    strips = ['tree', 'crop over tree roots', 'crop']
    budget_panel(axes[1], runs['agro'][3], strips, 'Agroforestry, 20 mm of rain')
    budget_panel(axes[2], runs['lift'][3], strips, 'Same, with hydraulic lift')
    axes[0].set_ylabel('water used (down) and supplied (up), mm in 28 days')
    mf.top_legend(fig, [mf.Patch(color=color, label=label) for label, color in PARTS.values()], ncol=3)
    mf.save(fig, 'balance_budget.png')


def along(balance, values):
    """Mean of the two nodes across the line: (x, values along x)."""
    x = np.unique(balance.along.values.round(3))
    at = np.searchsorted(x, balance.along.values.round(3))
    w = balance.area.values
    return x, np.array([np.bincount(at, v * w) / np.bincount(at, w) for v in np.atleast_2d(values)])


def daily(balance, term):
    from pyCATHY.water_balance import sum_periods

    return sum_periods(balance.drop_vars(['group', 'along']), 'D')[term].values


def plants_map(balance, days=28):
    fig, axes = plt.subplots(5, 1, figsize=(12, 13), layout='constrained', sharex=True, height_ratios=[1, 2, 2, 2, 2])
    mf.forcing_panel(axes[0], 'weekly', days)
    panels = (('et', 1, 'Evapotranspiration (mm/day)', mf.UPTAKE, 0, 5),
              ('lateral', -1, 'Sideways flow (mm/day): blue = received from the neighbours', mf.DIFFERENCE, -3, 3),
              ('storage_root', 1, 'Root-zone storage since day 0 (mm): brown = depleted', mf.DIFFERENCE, -50, 50),
              ('drainage', 1, 'Flow below the roots since day 0 (mm): blue = down, brown = up', mf.DIFFERENCE, -12, 12))
    for ax, (term, sign, title, cmap, low, high) in zip(axes[1:], panels):
        x, v = along(balance, sign * daily(balance, term))
        if 'since' in title:
            v = np.cumsum(v, axis=0)
        bare = ~(np.abs(x[:, None] - cfg.PLANT_X) < cfg.PLANT_WIDTH / 2 - 1e-6).any(1)
        if term in ('storage_root', 'drainage'):                   # no plant, no root zone
            v = np.where(bare, np.nan, v)
        edges = np.r_[x[0], (x[1:] + x[:-1]) / 2, x[-1]]
        ax.set_facecolor('#dddddd')
        im = ax.pcolormesh(np.arange(days + 1), edges, v.T, cmap=cmap, vmin=low, vmax=high, rasterized=True)
        fig.colorbar(im, ax=ax, pad=0.01, extend='both' if low else 'neither')
        ax.set_title(title, loc='left')
        ax.set_yticks(cfg.PLANT_X, [f'{z:.2f} m' for z in cfg.ZROOT_TRUE])
        ax.set_ylabel('root depth of the plant')
        ax.spines[['left', 'bottom']].set_visible(False)
    axes[-1].set_xlabel('days (grey: bare soil, no root zone)')
    mf.top_legend(fig, [mf.Patch(color=mf.RAIN, label='rain (mm/day)'),
                        mf.Line2D([], [], color=mf.ET, lw=2, label='ET demand of the plants (mm/day)'),
                        mf.Line2D([], [], color=mf.ET, lw=2, ls=(0, (2, 1.5)), label='ET demand of the bare soil (mm/day)')],
                  ncol=3)
    mf.save(fig, 'balance_plants_map.png')


def lift(without, with_lift, days=28):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.5), layout='constrained')
    for data, color, label in ((without, mf.MUTED, 'without lift'), (with_lift, VIOLET, 'with lift')):
        x, v = along(data, data.et.sum('time').values)
        axes[0].plot(x, v[0], color=color, lw=2, label=label)
    x, moved = along(with_lift, -with_lift.root_transfer.sum('time').values)
    axes[1].fill_between(x, 0, np.maximum(moved[0], 0), color=AQUA, lw=0, label='column receives water')
    axes[1].fill_between(x, 0, np.minimum(moved[0], 0), color=ORANGE, lw=0, label='column gives water')
    axes[1].axhline(0, color=mf.INK, lw=1)
    axes[0].set_title('Evapotranspiration over 28 days (mm)', loc='left')
    axes[1].set_title('Water carried between columns by the tree roots over 28 days (mm)', loc='left')
    top = axes[0].get_ylim()[1]
    for ax in axes[:2]:
        for tree in agro.TREE_X:
            ax.axvspan(tree - agro.TREE_REACH, tree + agro.TREE_REACH, color='#f1f1ee', zorder=0, lw=0)
            ax.axvspan(tree - agro.TREE_HALF, tree + agro.TREE_HALF, color='#dcdcd6', zorder=0, lw=0)
        ax.set_xlim(x[0], x[-1])
        ax.set_xlabel('distance along the line (m)')
    for tree in agro.TREE_X:
        axes[0].text(tree, 0.97 * top, 'tree', ha='center', va='top')
    crop = with_lift.group.values == 'crop over tree roots'
    for data, color, label in ((without, mf.MUTED, 'without lift'), (with_lift, VIOLET, 'with lift')):
        v = np.average(daily(data, 'et')[:days, crop], axis=1, weights=data.area.values[crop])
        axes[2].plot(np.arange(days) + 0.5, v, color=color, lw=2, label=label)
    axes[2].axhline(agro.ET_CROP, color=mf.ET, lw=1.5, ls=(0, (2, 1.5)), label='ET demand of the crop')
    axes[2].set_ylim(0, 5)
    axes[2].set_title('Evapotranspiration of the crop above the tree roots (mm/day), 20 mm of rain on day 0', loc='left')
    axes[2].set_xlabel('days')
    axes[0].legend(loc='center left', bbox_to_anchor=(1, 0.5), title='dark grey: tree strip\nlight grey: tree roots\nunder the crop')
    for ax in axes[1:]:
        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    mf.save(fig, 'balance_lift.png')


if __name__ == '__main__':
    runs = {}
    for name, args in (('plants', ('plants', False)), ('agro', ('agro', False)), ('lift', ('agro', True))):
        balance, group, folder = line_balance.run(*args)
        runs[name] = balance, group, folder, line_balance.tables(balance, group, folder)['all']
    budget(runs)
    plants_map(runs['plants'][0])
    lift(runs['agro'][0], runs['lift'][0])
