"""Scores of the assimilation runs of a benchmark stage.

    python score.py -stage 1

Writes DATA/score_stage<n>.csv, one row per run and plant:
  estimate, sd   ensemble mean and standard deviation of ZROOT after the last update (m)
  error          |estimate - truth| (m)
  recovered      error within config.TOLERANCE
  covered        the truth lies in the 5 to 95 % range of the members
  first_update   first update (day or iteration) from which the error stays within the tolerance
and prints the mean over the seeds of every combination of options.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import config as cfg
import run_benchmark

OPTIONS = ['method', 'loc', 'forcing', 'soil', 'freqH', 'noise', 'err', 'persist', 'badelec', 'nens', 'inflate', 'twin']
DEFAULTS = {'inflate': 1.0, 'twin': 'easy'}                 # options that the first runs did not have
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


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-stage', type=int, default=1, choices=list(run_benchmark.STAGES))
    a = p.parse_args()
    t = score_stage(a.stage)
    if t.empty:
        raise SystemExit('no finished run')
    t.to_csv(os.path.join(cfg.DATA, f'score_stage{a.stage}.csv'), index=False, float_format='%.4f')
    print(summary(t).to_string())
