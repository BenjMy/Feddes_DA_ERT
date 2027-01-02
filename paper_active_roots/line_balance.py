"""True water balance of the two rainfed lines, per surface node, plant and period (pyCATHY.water_balance).

    python line_balance.py plants              five plants with different root depths, weekly rain
    python line_balance.py agro                tree rows and crops, one rain
    python line_balance.py agro -lift          the same with hydraulic lift

The soil, the plants and the forcing are those of run_truth.py and agroforestry.py. CATHY runs again because the
balance needs more output times: the start and the middle of every forcing step. Files in DATA/balance/<name>/:
balance.nc (every interval and surface node) and balance_<day|week|all>.csv (mean of each group of nodes, mm).
"""
import argparse
import os

import numpy as np

import agroforestry as agro
import config as cfg
import line_model

GROUPS = {'plants': [f'{z:.2f} m roots' for z in cfg.ZROOT_TRUE] + ['bare soil'],
          'agro': ['tree', 'crop over tree roots', 'crop']}


def nodes_of(case, x):
    """(group, root depth, daily ET demand in m) of the surface nodes at x."""
    if case == 'agro':
        d = agro.tree_distance(x)
        group = np.where(d < agro.TREE_HALF - 1e-6, 0, np.where(d < agro.TREE_REACH - 1e-6, 1, 2))
        depth = np.where(group == 0, agro.TRUTH['tree'], agro.TRUTH['crop'])
        demand = np.where(group == 0, agro.ET_TREE, agro.ET_CROP)
    else:
        inside = np.abs(x[:, None] - cfg.PLANT_X) < cfg.PLANT_WIDTH / 2 - 1e-6
        group = np.where(inside.any(1), inside.argmax(1), cfg.N_PLANTS)
        depth = np.r_[cfg.ZROOT_TRUE, cfg.ZROOT_BARE][group]
        demand = np.where(inside.any(1), cfg.ET_PLANT, cfg.ET_BARE)
    return np.array(GROUPS[case], object)[group], depth, demand * 1e-3


def lift_at_nodes(psi, grid, area, x):
    """Water (m3/s) the tree roots take from each mesh node at night, the formula of hydraulic_lift.f."""
    n, n_layers = len(x), len(grid.depth)
    dz = np.r_[grid.depth[1] / 2, (grid.depth[2:] - grid.depth[:-2]) / 2, 0]
    ratio = grid.depth / agro.TRUTH['tree']
    weight = np.where((ratio < 1)[:, None], area * agro.root_density(x) * (dz * (1 - ratio) * np.exp(-ratio))[:, None], 0)
    psi = psi.reshape(n_layers, n)
    head = psi + grid.nodes[:, 2].reshape(n_layers, n)
    dry = 1 / (1 + (np.maximum(0, -psi) / 100) ** 3.22)
    out, owner = np.zeros((n_layers, n)), np.abs(x[:, None] - agro.TREE_X).argmin(1)
    for tree in range(len(agro.TREE_X)):
        at = (weight > 0) & (owner == tree)
        w, c, h = weight[at], dry[at], head[at]
        flow = (np.maximum.outer(c, c) * w * np.subtract.outer(h, h)).sum(1)
        ground = area[(owner == tree) & (agro.root_density(x) > 0)].sum()
        out[at] = agro.TRUTH['lift'] * agro.UNIT * ground * w * flow / w.sum() ** 2
    return out


def run(case, lift=False, days=28, step_h=3):
    """Balance per surface node (Dataset), group of each node and output folder. CATHY runs only if needed."""
    import xarray as xr

    from pyCATHY import cathy_tools
    from pyCATHY.water_balance import water_balance

    forcing = 'single' if case == 'agro' else 'weekly'
    if case == 'agro':
        agro.use()
    out = os.path.join(cfg.DATA, 'balance')
    name = f'{case}{"_lift" if lift else ""}_{forcing}_{days}d'
    path = os.path.join(out, name, 'balance.nc')
    if not os.path.exists(path):
        os.makedirs(out, exist_ok=True)
        simu = cathy_tools.CATHY(dirName=out, prj_name=name, notebook=False)
        if case == 'agro':
            grid = agro.build(simu, forcing, days, step_h, dict(agro.TRUTH, lift=agro.TRUTH['lift'] * lift))
        else:
            grid = line_model.build(simu, forcing, days, step_h)
        times, rain, demand = line_model.forcing_series(forcing, days, step_h)
        prints = np.union1d(times, (times[1:] + times[:-1]) / 2)
        simu.update_parm(TIMPRTi=prints.tolist(), VTKF=0)
        simu.run_processor(IPRT1=2, TRAFLAG=0, verbose=False)

        x = grid.surface_x
        group, depth, et = nodes_of(case, x)
        below = None
        if lift:
            below = lifted_below(simu, grid, x, depth, times, demand)
        balance = water_balance(simu, times, rain, demand[:, None] * et, depth, transfer_below=below)
        balance['group'] = 'node', group.astype(str)
        balance['along'] = 'node', x
        balance.attrs['storage_root_start'] = balance.attrs['storage_root_start'].tolist()
        balance.to_netcdf(path)
    balance = xr.load_dataset(path)
    return balance, balance.group.values, os.path.dirname(path)


def lifted_below(simu, grid, x, depth, times, demand):
    """Water (m/s) the tree roots take below the root zone at each output time; checked against CATHY."""
    from pyCATHY.water_balance import surface_areas

    area = surface_areas(grid.nodes, grid.tetra, len(x))
    psi = simu.read_outputs('psi')
    printed = psi.index.values.astype(float)
    night = demand[np.clip(np.searchsorted(times, printed * (1 - 1e-5)) - 1, 0, None)] == 0
    flow = np.array([lift_at_nodes(p, grid, area, x) * n for p, n in zip(psi.values, night)])
    written = simu.read_outputs('ET')['ACT. ETRA'].values.reshape(-1, len(x))[-len(printed):]
    error = np.abs(flow.sum(1) / area - written)[night].max() / np.abs(written[night]).max()
    print(f'lift per column against CATHY: largest difference {100 * error:.1f} % of the largest flow')
    return (flow * (grid.depth[:, None] >= depth - 1e-9)).sum(1) / area


def tables(balance, group, folder):
    """Mean balance of the groups per day, per week and over the run, written as csv."""
    from pyCATHY.water_balance import mean_by_group, sum_periods

    values = balance.drop_vars(['group', 'along'])
    out = {}
    for name, period in (('day', 'D'), ('week', 'W'), ('all', 'all')):
        out[name] = mean_by_group(sum_periods(values, period), group)
        out[name].round(3).to_csv(os.path.join(folder, f'balance_{name}.csv'))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('case', choices=list(GROUPS))
    p.add_argument('-lift', action='store_true')
    p.add_argument('-days', type=int, default=28)
    a = p.parse_args()
    balance, group, folder = run(a.case, a.lift, a.days)
    table = tables(balance, group, folder)['all']
    print(table.round(1).T.to_string())
    worst = np.abs(balance.closure.sum('time')).max()
    print(f'rain that did not infiltrate {balance.attrs["runoff"]:.2f} mm, largest closure error of a node {worst:.2f} mm')
