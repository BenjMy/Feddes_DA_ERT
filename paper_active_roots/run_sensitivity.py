"""What ERT can detect: best possible precision of each root depth, from one survey, against days since rain.

    python run_sensitivity.py -forcing single -days 14

Each plant's ZROOT is increased by 10 % in a CATHY run of its own; the change of the apparent resistivities
gives the linear standard deviation of the five depths, when they are the only unknowns and the data have 5 %
noise. A real assimilation, with unknown water states, cannot do better. Writes DATA/sensitivity_<forcing>.csv,
with the soil in the name when it is not the loam. The values are proportional to the noise level.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config as cfg
import run_truth

STEP = 0.10


def _perturbed(args):
    forcing, days, step_h, plant = args
    z = cfg.ZROOT_TRUE.copy()
    z[plant] *= 1 + STEP
    return run_truth.run_cathy(forcing, days, step_h, z, name=f'sens_{forcing}_{days}d_p{plant + 1}{run_truth.soil_tag()}')['sw']


def linear_sd(jacobian, relative_error):
    """Standard deviation of the parameters of a linear problem with independent relative errors."""
    return np.sqrt(np.diag(np.linalg.inv(jacobian.T @ jacobian / relative_error ** 2)))


def main(forcing='single', days=14, step_h=3, at_days=(1, 2, 3, 4, 5, 7, 10, 14), workers=None):
    workers = workers or os.cpu_count()
    truth, _, line, _, _ = run_truth.twin(forcing, days, step_h, freq_h=24)
    with ProcessPoolExecutor(workers) as pool:
        states = [truth['sw']] + list(pool.map(_perturbed, [(forcing, days, step_h, i) for i in range(cfg.N_PLANTS)]))
        rows = [np.flatnonzero(truth['times'] == d * 86400)[0] for d in at_days]
        rhoa = list(pool.map(line.simulate, [s[r] for r in rows for s in states]))
    rhoa = np.array(rhoa).reshape(len(rows), len(states), -1)
    out = []
    for d, r in zip(at_days, rhoa):
        jac = np.log(r[1:] / r[0]).T / (STEP * cfg.ZROOT_TRUE)
        sd = linear_sd(jac, cfg.NOISE_PCT / 100)
        change = 100 * np.abs(r[1:] / r[0] - 1).max(1)
        out += [{'day': d, 'plant': i + 1, 'zroot': cfg.ZROOT_TRUE[i], 'sd_m': sd[i], 'max_change_pct': change[i]}
                for i in range(cfg.N_PLANTS)]
    table = pd.DataFrame(out)
    table.to_csv(os.path.join(cfg.DATA, f'sensitivity_{forcing}{run_truth.soil_tag()}.csv'), index=False, float_format='%.4f')
    return table


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-forcing', default='single', choices=list(cfg.FORCINGS))
    p.add_argument('-soil', default='loam', choices=list(cfg.SOILS))
    p.add_argument('-days', type=int, default=14)
    p.add_argument('-workers', type=int, default=None)
    a = p.parse_args()
    cfg.use_soil(a.soil)
    t = main(a.forcing, a.days, workers=a.workers)
    print((100 * t.pivot(index='day', columns='zroot', values='sd_m')).round(1).to_string())
    print(t.pivot(index='day', columns='zroot', values='max_change_pct').round(1).to_string())
