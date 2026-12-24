"""Run the cases of a benchmark stage one after the other; finished cases are skipped, so it can be restarted.

    python run_benchmark.py -stage 1            run what is missing
    python run_benchmark.py -stage 1 -list      only show the state of the cases
    python run_benchmark.py -stage 1 -copy DIR  also copy the small result files of each case to DIR

Every case is a run_da.py call in its own process and uses all the cores. A case that fails is reported with the
end of its log (DATA/da/<name>/log.txt) and the next one starts.
"""
import argparse
import os
import shutil
import subprocess
import sys

import config as cfg
import run_da

# main noise case: 10 % noise, 70 % of its variance the same in every survey, as in field data
NOISE = '-noise 10 -persist 0.7'
SEEDS = (1, 2, 3)


def stage_1():
    """Method and localisation type: loam, 14 days, daily surveys, weekly rain."""
    methods = ['-method enkf -loc none', '-method esmda -loc none', '-method open',
               '-method enkf -loc covariance', '-method enkf -loc exclusion',
               '-method esmda -loc covariance', '-method esmda -loc exclusion', '-method pf']
    return [f'{m} {NOISE} -seed {s}' for s in SEEDS for m in methods]


def stage_2():
    """Why the spread is too small: members and inflation, error given to the DA, and a harder twin."""
    cases = [f'-method enkf -nens {n} -inflate {f}' for n in (32, 128) for f in (1, 1.05)]     # clean data
    cases += [f'-method {m} {NOISE} -err 20' for m in ('enkf', 'esmda')]
    cases += [f'-method {m} {NOISE} -twin hard' for m in ('enkf', 'esmda')]
    return [f'{c} -seed {s}' for s in SEEDS for c in cases]


STAGES = {1: stage_1, 2: stage_2}
RESULTS = ('run.json', 'params.csv', 'states.npz')


def folder(case):
    return os.path.join(cfg.DATA, 'da', run_da.run_name(run_da.parse(case.split())))


def finished(case):
    return os.path.exists(os.path.join(folder(case), 'run.json'))       # written last


def main(stage, copy=None):
    for case in STAGES[stage]():
        out = folder(case)
        if not finished(case):
            os.makedirs(out, exist_ok=True)
            print('start', os.path.basename(out), flush=True)
            with open(os.path.join(out, 'log.txt'), 'w') as log:
                subprocess.run([sys.executable, 'run_da.py'] + case.split(), cwd=cfg.HERE, stdout=log,
                               stderr=subprocess.STDOUT)
            if not finished(case):
                with open(os.path.join(out, 'log.txt')) as log:
                    print('FAILED', os.path.basename(out), *log.readlines()[-3:], flush=True)
                continue
            print('done', os.path.basename(out), flush=True)
        if copy:
            target = os.path.join(copy, os.path.basename(out))
            os.makedirs(target, exist_ok=True)
            for name in RESULTS:
                shutil.copyfile(os.path.join(out, name), os.path.join(target, name))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-stage', type=int, default=1, choices=list(STAGES))
    p.add_argument('-list', action='store_true')
    p.add_argument('-copy', default=None)
    a = p.parse_args()
    if a.list:
        for c in STAGES[a.stage]():
            print('done   ' if finished(c) else 'missing', os.path.basename(folder(c)))
    else:
        main(a.stage, a.copy)
