"""Run the cases of a benchmark stage one after the other; finished cases are skipped, so it can be restarted.

    python run_benchmark.py -stage 1            run what is missing
    python run_benchmark.py -stage 1 -list      only show the state of the cases
    python run_benchmark.py -stage 1 -copy DIR  also copy the small result files of each case to DIR
    python run_benchmark.py -stage lift         agroforestry line with hydraulic lift (agroforestry.py)

Every case is a run_da.py (or agroforestry.py) call in its own process and uses all the cores. A case that fails is reported with the
end of its log (DATA/da/<name>/log.txt) and the next one starts.
"""
import argparse
import os
import shutil
import subprocess
import sys

import agroforestry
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


def stage_3():
    """Wrong model: which part matters (soil, starting water, Archie law), and does estimating the soil help?"""
    both = [f'-method {m} {NOISE}' for m in ('enkf', 'esmda')]
    cases = [f'{c} -twin {t}' for t in ('soil', 'water', 'archie') for c in both]
    cases += [f'{c} -twin hard -fit soil' for c in both]
    cases += [f'{c} -twin hard -fit soil -err 20' for c in both]
    cases += [f'{c} -fit soil' for c in both]        # the price of estimating a soil that was right
    return [f'{c} -seed {s}' for s in SEEDS for c in cases]


def stage_remedy():
    """Remedies for the two largest model errors: uneven starting water in the ensemble, Archie law estimated."""
    both = [f'-method {m} {NOISE}' for m in ('enkf', 'esmda')]
    options = ['-twin water -start uneven', '-twin hard -start uneven', '-twin archie -fit archie',
               '-twin field -start uneven -fit archie']
    return [f'{c} {o} -seed {s}' for s in SEEDS for o in options for c in both]


def stage_spread():
    """The remedies again, with the ERT error given to the DA doubled to widen the spread."""
    return [c.replace(NOISE, f'{NOISE} -err 20') for c in stage_remedy()]


def stage_frequency():
    """Survey every 6 h, day or week over 28 days, wrong start and Archie law, with the remedies and a doubled error."""
    return [f'-method {m} {NOISE} -err 20 -twin field -start uneven -fit archie -days 28 -freqH {h} -seed {s}'
            for s in SEEDS for h in (24, 168, 6) for m in ('enkf', 'esmda')]


def stage_seeds():
    """Is the error of a plant a bias or chance? One case with seven more truths, priors and noises."""
    return [f'-method {m} {NOISE} -err 20 -twin field -start uneven -fit archie -seed {s}'
            for m in ('esmda', 'enkf') for s in range(4, 11)]


def stage_repeated():
    """ERT errors that repeat between surveys: change since the first survey, or one offset per quadrupole.

    To compare with the daily and 6-hourly runs of the frequency stage, where the DA ignores the repetition.
    """
    return [f'-method {m} {NOISE} -err 20 -twin field -start uneven -fit archie -days 28 -freqH {h} -repeated {r} '
            f'-seed {s}' for h in (24, 6) for s in SEEDS for r in ('offset', 'difference') for m in ('enkf', 'esmda')]


def stage_lift():
    """Hydraulic lift in the truth and the model, or in one of them; survey hours; data quality."""
    return [f'-lift {lift} -surveys {surveys} {noise} -method enkf -loc covariance -seed {s}'
            for s in SEEDS for lift in ('both', 'truth', 'model') for surveys in agroforestry.SURVEY_HOURS
            for noise in ('-noise 2', NOISE)]


STAGES = {'1': stage_1, '2': stage_2, '3': stage_3, 'remedy': stage_remedy, 'spread': stage_spread,
          'frequency': stage_frequency, 'seeds': stage_seeds,
          'repeated': stage_repeated, 'lift': stage_lift}
RESULTS = ('run.json', 'params.csv', 'states.npz')


def folder(case):
    if '-lift' in case:
        a = agroforestry.parse(case.split())
        name = agroforestry.Agroforestry(a.lift).run_name(a)
    else:
        name = run_da.run_name(run_da.parse(case.split()))
    return os.path.join(cfg.DATA, 'da', name)


def finished(case):
    return os.path.exists(os.path.join(folder(case), 'run.json'))       # written last


def main(stage, copy=None):
    for case in STAGES[stage]():
        out = folder(case)
        if not finished(case):
            os.makedirs(out, exist_ok=True)
            print('start', os.path.basename(out), flush=True)
            with open(os.path.join(out, 'log.txt'), 'w') as log:
                script = 'agroforestry.py' if '-lift' in case else 'run_da.py'
                subprocess.run([sys.executable, script] + case.split(), cwd=cfg.HERE, stdout=log,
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
    p.add_argument('-stage', default='1', choices=list(STAGES))
    p.add_argument('-list', action='store_true')
    p.add_argument('-copy', default=None)
    a = p.parse_args()
    if a.list:
        for c in STAGES[a.stage]():
            print('done   ' if finished(c) else 'missing', os.path.basename(folder(c)))
    else:
        main(a.stage, a.copy)
