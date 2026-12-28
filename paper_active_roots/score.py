"""Scores of the assimilation runs of a benchmark stage.

    python score.py -stage 1
    python score.py -stage lift

Writes DATA/score_stage<n>.csv, one row per run and plant (and score_stage<n>_soil.csv or _archie.csv, one row per
parameter, where the soil or the Archie law is estimated):
  estimate, sd   ensemble mean and standard deviation of ZROOT after the last update (m)
  error          |estimate - truth| (m)
  recovered      error within config.TOLERANCE
  covered        the truth lies in the 5 to 95 % range of the members
  first_update   first update (day or iteration) from which the error stays within the tolerance
and prints the mean over the seeds of every combination of options. For the agroforestry line the rows are the
tree depth, the crop depth (m) and the lift conductance (1e-9 1/s).

"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import config as cfg
import run_benchmark

OPTIONS = ['method', 'loc', 'forcing', 'soil', 'freqH', 'noise', 'err', 'persist', 'badelec', 'nens', 'inflate', 'twin',
           'fit', 'start', 'repeated']
# options that the first runs did not have
DEFAULTS = {'inflate': 1.0, 'twin': 'easy', 'fit': 'roots', 'start': 'uniform', 'repeated': 'ignore'}
PLANTS = [f'ZROOT{i + 1}' for i in range(cfg.N_PLANTS)]


def first_stable(label, inside):
    """First update from which every later one is inside the tolerance (nan if the last one is not)."""
    outside = np.flatnonzero(~np.asarray(inside))
    start = outside[-1] + 1 if len(outside) else 0
    return label[start] if start < len(label) else np.nan


def score_run(table, truth):
    """One row per plant from the params.csv table of a run."""
    g = table.groupby('update')[PLANTS]
    mean, sd, lo, hi = g.mean(), g.std(), g.quantile(0.05), g.quantile(0.95)
    rows = []
    for i, (p, z) in enumerate(zip(PLANTS, truth)):
        inside = (mean[p] - z).abs() <= cfg.TOLERANCE
        rows.append({'plant': i + 1, 'zroot': z, 'estimate': mean[p].iloc[-1], 'sd': sd[p].iloc[-1],
                     'error': abs(mean[p].iloc[-1] - z), 'recovered': bool(inside.iloc[-1]),
                     'covered': bool(lo[p].iloc[-1] <= z <= hi[p].iloc[-1]),
                     'first_update': first_stable(mean.index.values, inside)})
    return pd.DataFrame(rows)


def summary(t):
    """Mean over seeds and plants for every combination of the options that vary in the stage."""
    vary = [k for k in OPTIONS if k == 'method' or t[k].nunique() > 1]
    return t.groupby(vary).agg(runs=('seed', 'nunique'), error_cm=('error', lambda e: 100 * e.mean()),
                               sd_cm=('sd', lambda e: 100 * e.mean()), recovered=('recovered', 'mean'),
                               covered=('covered', 'mean'), minutes=('minutes', 'mean')).round(2)


def score_stage(stage):
    out = []
    for case in run_benchmark.STAGES[stage]():
        if not run_benchmark.finished(case):
            continue
        folder = run_benchmark.folder(case)
        with open(os.path.join(folder, 'run.json')) as f:
            info = json.load(f)
        s = score_run(pd.read_csv(os.path.join(folder, 'params.csv')), info['truth'])
        for k in OPTIONS + ['seed', 'minutes', 'members_left']:
            s[k] = info.get(k, DEFAULTS.get(k))
        out.append(s)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def score_parameters(stage, options):
    """One row per run and estimated parameter, whatever the parameter; options: run options to report."""
    out = []
    for case in run_benchmark.STAGES[stage]():
        if not run_benchmark.finished(case):
            continue
        with open(os.path.join(run_benchmark.folder(case), 'run.json')) as f:
            info = json.load(f)
        table = pd.read_csv(os.path.join(run_benchmark.folder(case), 'params.csv'))
        names = [c for c in table if c not in ('update', 'member')]
        last = table[table['update'] == table['update'].max()][names]
        for name, truth in zip(names, info['truth']):
            lo, hi = last[name].quantile([0.05, 0.95])
            out.append({**{k: info.get(k, DEFAULTS.get(k)) for k in options}, 'seed': info['seed'],
                        'parameter': name, 'truth': truth, 'estimate': last[name].mean(), 'sd': last[name].std(),
                        'error': abs(last[name].mean() - truth), 'covered': bool(lo <= truth <= hi),
                        'minutes': info['minutes'], 'members_left': info['members_left']})
    return pd.DataFrame(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-stage', default='1', choices=list(run_benchmark.STAGES))
    a = p.parse_args()
    t = score_parameters('lift', ['lift', 'surveys', 'noise']) if a.stage == 'lift' else score_stage(a.stage)
    if t.empty:
        raise SystemExit('no finished run')
    t.to_csv(os.path.join(cfg.DATA, f'score_stage{a.stage}.csv'), index=False, float_format='%.6g')
    if a.stage == 'lift':
        print(t.groupby(['parameter', 'lift', 'noise', 'surveys']).agg(
            runs=('seed', 'nunique'), truth=('truth', 'mean'), estimate=('estimate', 'mean'), error=('error', 'mean'),
            sd=('sd', 'mean'), covered=('covered', 'mean')).round(3).to_string())
    else:
        print(summary(t).to_string())
        for fit in sorted(set(t.fit) - {'roots'}):
            other = score_parameters(a.stage, OPTIONS)
            other = other[(other.fit == fit) & ~other.parameter.isin(PLANTS)]
            other.to_csv(os.path.join(cfg.DATA, f'score_stage{a.stage}_{fit}.csv'), index=False, float_format='%.6g')
            vary = [k for k in OPTIONS if k == 'method' or other[k].nunique() > 1]
            print(other.groupby(['parameter'] + vary).agg(runs=('seed', 'nunique'), truth=('truth', 'mean'),
                                                          estimate=('estimate', 'mean'), sd=('sd', 'mean'),
                                                          covered=('covered', 'mean')).to_string(float_format='%.3g'))
