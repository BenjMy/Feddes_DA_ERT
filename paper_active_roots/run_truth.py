"""Twin model: run CATHY with the true root depths and simulate the ERT surveys.

    python run_truth.py -forcing weekly -days 14 -stepH 3 -freqH 24

Writes DATA/truth/<name>/truth.npz (pressure head and saturation at every forcing step) and
rhoa_<hours>h.npy (noise-free apparent resistivity) for every survey. Both are kept and reused.
"""
import argparse
import functools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import config as cfg
import line_model
from line_ert import LineERT


def smooth(a, length):
    """Square root of a Gaussian correlation between the positions a."""
    w = np.exp(-((a[:, None] - a) / length) ** 2)
    return w / np.sqrt((w ** 2).sum(1, keepdims=True))


def head_patterns(x, depth):
    """Main patterns (n, n_depth, n_x) of `uneven_head`, without its mean (m).

    Their sum weighted by independent standard normal numbers has the statistics of the uneven head. Only the
    patterns that hold START_VARIANCE of its variance are kept, scaled so that the variance stays the same.
    """
    uz, sz, _ = np.linalg.svd(smooth(np.asarray(depth), cfg.UNEVEN_PSI_Z))
    ux, sx, _ = np.linalg.svd(smooth(np.asarray(x), cfg.UNEVEN_PSI_X))
    size = np.outer(sz, sx)
    order = np.argsort(size.ravel())[::-1]
    share = np.cumsum(size.ravel()[order] ** 2) / (size ** 2).sum()
    n = np.searchsorted(share, cfg.START_VARIANCE) + 1
    iz, ix = np.unravel_index(order[:n], size.shape)
    scale = cfg.UNEVEN_PSI_SD / np.sqrt(share[n - 1])
    return scale * size[iz, ix][:, None, None] * uz.T[iz][:, :, None] * ux.T[ix][:, None, :]


def uneven_head(x, depth, seed):
    """Initial pressure head (n_depth, n_x) of the harder twin: a smooth random field around PSI_INI."""
    white = np.random.default_rng([int(seed), 7]).standard_normal((len(depth), len(x)))
    field = smooth(np.asarray(depth), cfg.UNEVEN_PSI_Z) @ white @ smooth(np.asarray(x), cfg.UNEVEN_PSI_X).T
    return np.minimum(cfg.PSI_INI + cfg.UNEVEN_PSI_SD * field, cfg.UNEVEN_PSI_MAX)


def build_other(simu, forcing, days, step_h, zroot, differs, seed):
    """line_model.build with another soil (config.TRUE_SOIL_FACTORS) and/or an uneven initial head."""
    grid = line_model.build(simu, forcing, days, step_h, zroot)
    if 'soil' in differs:
        soil = {k: [v[0] * cfg.TRUE_SOIL_FACTORS.get(k, 1.0)] for k, v in cfg.SOIL.items()}
        simu.update_soil(PMIN=-1e35, SPP_map=soil, FP_map=line_model.feddes_table(zroot))
    if 'water' in differs:
        head = uneven_head(grid.x, grid.depth, seed)[grid.index]
        simu.update_ic(INDP=1, IPOND=0, pressure_head_ini=head)
    return grid


def soil_tag():
    return '' if cfg.SOIL_NAME == 'loam' else f'_{cfg.SOIL_NAME}'


def twin_tag(kind, seed):
    """Only the uneven water depends on the seed."""
    return '' if kind == 'easy' else f'_{kind}{seed}' if 'water' in cfg.TWINS[kind] else f'_{kind}'


def truth_name(forcing, days, step_h):
    return f'{forcing}_{days}d_step{step_h}h' + soil_tag()


def folder(forcing, days, step_h):
    return os.path.join(cfg.DATA, 'truth', truth_name(forcing, days, step_h))


def survey_times(days, freq_h):
    """Survey times (s): every freq_h hours, never at t = 0 (the filters analyse at the end of a window)."""
    return np.arange(freq_h * 3600, days * 86400 + 1, freq_h * 3600)


def print_rows(printed, times):
    """Index of the CATHY output of each requested time: the first one printed at or after it."""
    return np.array([np.searchsorted(printed, t - 1e-3 * (1 + t / 1e4)) for t in times])


def run_cathy(forcing='weekly', days=14, step_h=3, zroot=cfg.ZROOT_TRUE, name=None, build=line_model.build):
    """States of a CATHY run at every forcing step: dict with times, psi, sw and the grid."""
    from pyCATHY import cathy_tools

    out = os.path.join(cfg.DATA, 'truth')
    os.makedirs(out, exist_ok=True)
    simu = cathy_tools.CATHY(dirName=out, prj_name=name or truth_name(forcing, days, step_h), notebook=False)
    build(simu, forcing, days, step_h, zroot)
    times = np.asarray(simu.atmbc['time'], float)
    simu.run_processor(IPRT1=2, TRAFLAG=0, verbose=False)
    psi, sw = simu.read_outputs('psi'), simu.read_outputs('sw')[0]
    printed = np.asarray(psi.index, float)
    rows = print_rows(printed, times)
    if rows.max() >= len(printed) or np.any(printed[rows] - times > cfg.DTMAX + 1):
        raise RuntimeError(f'CATHY stopped early or printed too late: last print {printed[-1]:.0f} s of {times[-1]:.0f} s')
    return {'times': times, 'psi': psi.values[rows], 'sw': sw.values[rows], 'nodes': simu.grid3d['mesh3d_nodes'],
            'tetra': simu.grid3d['mesh_tetra'], 'nnod': simu.grid3d['nnod'], 'zroot': np.asarray(zroot, float)}


def load(forcing='weekly', days=14, step_h=3, kind='easy', seed=None):
    """(truth dict, Grid), running CATHY if the truth does not exist yet. kind: see config.TWINS."""
    where = folder(forcing, days, step_h) + twin_tag(kind, seed)
    path = os.path.join(where, 'truth.npz')
    if not os.path.exists(path):
        build = functools.partial(build_other, differs=cfg.TWINS[kind], seed=seed)
        np.savez_compressed(path, **run_cathy(forcing, days, step_h, name=os.path.basename(where), build=build))
    t = dict(np.load(path))
    return t, line_model.Grid({'mesh3d_nodes': t['nodes'], 'mesh_tetra': t['tetra'], 'nnod': t['nnod']})


def actual_et(forcing='weekly', days=14, step_h=3):
    """Actual ET (mm/day) written by CATHY (fort.777), as (forcing steps, x), averaged across the line."""
    truth, grid = load(forcing, days, step_h)
    n = int(truth['nnod'])
    printed, rows = [], []
    with open(os.path.join(folder(forcing, days, step_h), 'fort.777')) as f:
        for line in f:
            if 'NSTEP' in line:
                printed.append(float(line.split()[1]))
            elif 'SURFACE' not in line and line.strip():
                rows.append(line.split()[-1])
    et = np.array(rows, float).reshape(len(printed), n)[print_rows(printed, truth['times'])] * 8.64e7
    column = np.searchsorted(grid.x, grid.surface_x.round(3))
    return np.array([np.bincount(column, e) / np.bincount(column) for e in et])


def _simulate(args):
    line, saturation, path = args
    np.save(path, line.simulate(saturation))


def surveys(truth, line, times, where, workers=None):
    """Noise-free apparent resistivity (n_times, n_quadrupoles); missing surveys are simulated in parallel."""
    paths = [os.path.join(where, f'rhoa_{int(t) // 3600:04d}h.npy') for t in times]
    todo = [(line, truth['sw'][np.flatnonzero(truth['times'] == t)[0]], p)
            for t, p in zip(times, paths) if not os.path.exists(p)]
    if todo:
        with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
            list(pool.map(_simulate, todo))
    return np.array([np.load(p) for p in paths])


def twin(forcing='weekly', days=14, step_h=3, freq_h=24, kind='easy', seed=None):
    """Everything a DA run needs: truth, grid, ERT line, survey times and noise-free data."""
    truth, grid = load(forcing, days, step_h, kind, seed)
    where = folder(forcing, days, step_h) + twin_tag(kind, seed)
    line = LineERT(os.path.join(where, 'ert'), grid)
    if 'archie' in cfg.TWINS[kind]:
        line.archie = cfg.TRUE_ARCHIE
    times = survey_times(days, freq_h)
    return truth, grid, line, times, surveys(truth, line, times, where)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-forcing', default='weekly', choices=list(cfg.FORCINGS))
    p.add_argument('-soil', default='loam', choices=list(cfg.SOILS))
    p.add_argument('-days', type=int, default=14)
    p.add_argument('-stepH', type=int, default=3)
    p.add_argument('-freqH', type=int, default=24)
    a = p.parse_args()
    cfg.use_soil(a.soil)
    truth, _, _, times, rhoa = twin(a.forcing, a.days, a.stepH, a.freqH)
    print(f'{len(truth["times"])} states, {len(times)} surveys of {rhoa.shape[1]} data, '
          f'ECa {1000 / rhoa.max():.1f} to {1000 / rhoa.min():.1f} mS/m')
