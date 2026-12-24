"""Agroforestry line: two tree rows with deep roots, crops in between, with or without hydraulic lift.

    python agroforestry.py -lift both  -surveys dawn      -method enkf -noise 2
    python agroforestry.py -lift truth -surveys dusk_dawn -method esmda -noise 10 -persist 0.7

At night the tree roots carry water from the moist to the dry soil (hydraulic redistribution), up, down and
sideways: the root system of a tree is one pathway between all the nodes it reaches (Couvreur et al. 2012, HESS
16, 2957), and its conductance falls in dry soil (Ryel et al. 2002, Oecologia 130, 173). CATHY has no such process: hydraulic_lift.f is added to the copy of its source in each project folder,
pyCATHY itself is not changed. -lift says who has it: the truth and the model of the members (both), the truth
only, or the model only. The DA estimates the root depth of the trees and of the crop, and the lift conductance
when the model has it. It is the pipeline of run_da.py with another plant layout.
"""
import argparse
import os

import numpy as np
from scipy.stats import truncnorm

import config as cfg
import line_model
import run_da
import run_truth
from line_ert import LineERT

TREE_X = np.array([6.0, 18.0])
TREE_HALF = 1.0                                          # half-width of the tree strip
TREE_REACH = 3.0                                         # tree roots grow under the crop up to this distance
CROP, CROP_AND_TREE, TREE = 1, 2, 3                      # vegetation classes; see plant_map for the order
ET_TREE, ET_CROP = 5.0, 4.0                              # mm/day
UNIT = 1e-9                                              # of the lift conductance: 1e-9 m/s of water per m of head

TRUTH = {'tree': 2.5, 'crop': 0.4, 'lift': 2.64}         # root depths (m), conductance (UNIT)
PRIOR = {'tree': (1.8, 0.5), 'crop': (0.6, 0.2), 'lift': (5.0, 2.0)}
BOUNDS = {'tree': (0.5, 4.5), 'crop': (0.05, 1.5), 'lift': (0.0, 12.0)}
PYCATHY_NAME = {'tree': f'ZROOT{TREE - 1}', 'crop': f'ZROOT{CROP - 1}', 'lift': 'LIFT'}
SURVEY_HOURS = {'dawn': (6,), 'dusk_dawn': (6, 21)}      # the demand starts at 06:00 and ends at 20:00


def use():
    """Make this line the geometry of every CATHY and pyGIMLi run of this process."""
    cfg.OFFSET, cfg.DX, cfg.NX, cfg.BASE = 0.75, 0.25, 100, 5.0
    cfg.LAYER_EDGES = np.r_[np.arange(0, 0.30, 0.05), np.arange(0.30, 1.0, 0.10), np.arange(1.0, 3.0, 0.25),
                            np.arange(3.0, 5.01, 0.5)]
    cfg.N_ELEC, cfg.ELEC_SPACING, cfg.FWD_CELL = 48, 0.50, 0.04


# --- plants -----------------------------------------------------------------------------------------------
def tree_distance(x):
    return np.abs(np.asarray(x, float)[:, None] - TREE_X).min(1)


def plant_map():
    """Vegetation class of each cell: crop, crop with tree roots below, tree.

    The class that lies between the two others must have the middle number, because CATHY gives an edge node the
    integer part of the mean class of its cells.
    """
    d = tree_distance(line_model.cell_x())
    return np.tile(np.where(d < TREE_HALF, TREE, np.where(d < TREE_REACH, CROP_AND_TREE, CROP)), (cfg.NY, 1))


def surface_flux(node_x, rain, demand):
    et = np.where(tree_distance(node_x) < TREE_HALF - 1e-6, ET_TREE, ET_CROP) * 1e-3
    return [r - et * d for r, d in zip(rain, demand)]


# --- hydraulic lift ---------------------------------------------------------------------------------------
def add_lift_to_cathy(project):
    """Add hydraulic_lift.f to the root uptake routine of the CATHY source of a project, before it is compiled."""
    with open(os.path.join(project, 'src', 'etran.f'), errors='replace') as f:
        if 'HRREAD' in f.read():                          # project of an earlier run
            return

    def edit(name, *replacements):
        path = os.path.join(project, 'src', name)
        with open(path, errors='replace') as f:
            text = f.read()
        for old, new in replacements:
            if text.count(old) != 1:
                raise RuntimeError(f'{name}: this CATHY version is not the one the lift add-on was written for')
            text = text.replace(old, new)
        return path, text

    path, etran = edit('etran.f',
                       ('PNODI,VEG_TYPE,QTRANIE)', 'PNODI,VEG_TYPE,QTRANIE,\n     &                 ARENOD)'),
                       ('      DATA    ZERO/0.0d+00/',
                        '      INTEGER J2,K2,NL,IT,NTREE,LHR(N),ITREE(NODMAX)\n'
                        '      REAL*8  ARENOD(*),HRW(N),HRC(N),WS,AHR,QHR,CHR\n'
                        '      REAL*8  ZHR(NODMAX),DHR(NODMAX)\n'
                        '      LOGICAL HRREAD\n      SAVE    HRREAD,NTREE,ITREE,ZHR,DHR,CHR\n'
                        '      DATA    HRREAD/.FALSE./\n      DATA    ZERO/0.0d+00/'))
    end = etran.rindex('      RETURN')
    with open(os.path.join(cfg.HERE, 'hydraulic_lift.f')) as f:
        etran = etran[:end] + f.read() + etran[end:]
    call = 'CALL ETRAN(N,NNOD,NSTR,ATMPOT,Z,PNEW,PNODI,VEG_TYPE,QTRANIE'
    main_path, main = edit('cathy_main.f', (call + ')', call + ',\n     &                 ARENOD)'))
    for p, text in ((path, etran), (main_path, main)):
        with open(p, 'w') as f:
            f.write(text)


def root_density(x):
    """Relative density of the tree roots: 1 under the tree, then a linear decrease to 0 at TREE_REACH."""
    return np.clip((TREE_REACH - tree_distance(x)) / (TREE_REACH - TREE_HALF), 0, 1)


def write_lift(folder, node_x, tree, lift):
    """File read by hydraulic_lift.f; node_x: x of the surface nodes, in the order of CATHY."""
    density = root_density(node_x)
    number = np.where(density > 0, np.abs(node_x[:, None] - TREE_X).argmin(1) + 1, 0)
    with open(os.path.join(folder, 'hr'), 'w') as f:
        f.write(f'{lift * UNIT:.6e}\n')
        f.writelines(f'{n} {tree:.6f} {d:.6f}\n' for n, d in zip(number, density))


def build(simu, forcing, days, step_h, values):
    """Write the CATHY project of the line; values: root depths and conductance, as in TRUTH."""
    project = os.path.join(simu.workdir, simu.project_name)
    add_lift_to_cathy(project)
    feddes = line_model.feddes_rows([values['crop'], values['crop'], values['tree']])
    grid = line_model.build(simu, forcing, days, step_h, plants=(plant_map(), feddes, surface_flux))
    write_lift(project, grid.surface_x, values['tree'], values['lift'])
    return grid


# --- truth ------------------------------------------------------------------------------------------------
def truth_folder(lift, forcing, days, step_h):
    return os.path.join(cfg.DATA, 'truth', f'agro_{"lift" if lift else "nolift"}_'
                        + run_truth.truth_name(forcing, days, step_h))


def load(lift, forcing='single', days=28, step_h=3):
    """(truth, Grid) of the line with or without hydraulic lift, running CATHY if needed."""
    path = os.path.join(truth_folder(lift, forcing, days, step_h), 'truth.npz')
    if not os.path.exists(path):
        values = dict(TRUTH, lift=TRUTH['lift'] * bool(lift))
        name = os.path.basename(os.path.dirname(path))
        np.savez_compressed(path, **run_truth.run_cathy(
            forcing, days, step_h, list(values.values()), name,
            build=lambda simu, f, d, h, z: build(simu, f, d, h, dict(zip(TRUTH, z)))))
    t = dict(np.load(path))
    return t, line_model.Grid({'mesh3d_nodes': t['nodes'], 'mesh_tetra': t['tetra'], 'nnod': t['nnod']})


def survey_times(days, surveys):
    """Survey times (s) at the given hours of every day."""
    return np.array([(d * 24 + h) * 3600 for d in range(days) for h in SURVEY_HOURS[surveys]])


def twin(lift, surveys, forcing='single', days=28, step_h=3):
    """Truth, grid, ERT line, survey times and noise-free data, as run_truth.twin."""
    truth, grid = load(lift, forcing, days, step_h)
    where = truth_folder(lift, forcing, days, step_h)
    line = LineERT(os.path.join(where, 'ert'), grid)
    times = survey_times(days, surveys)
    return truth, grid, line, times, run_truth.surveys(truth, line, times, where)


# --- assimilation -----------------------------------------------------------------------------------------
def scenario():
    """Prior of the two root depths and of the initial head, in the pyCATHY format (one ZROOT per class)."""
    order = ['crop', 'crop', 'tree']
    mean, sd = [PRIOR[p][0] for p in order], [PRIOR[p][1] for p in order]
    # 1 % wider than the values allowed, so that the log-ratio transform stays finite
    bounds = [{'min': BOUNDS[p][0] * 0.99, 'max': BOUNDS[p][1] * 1.01} for p in order]
    return {'per_type': [None, None], 'per_name': ['ic', 'ZROOT'], 'per_nom': [cfg.PRIOR_PSI[0], mean],
            'per_mean': [cfg.PRIOR_PSI[0], mean], 'per_sigma': [cfg.PRIOR_PSI[1], sd], 'per_bounds': [None, bounds],
            'sampling_type': ['normal', 'normal'], 'transf_type': [None, 'log-ratio'],
            'listUpdateParm': ['St. var.']}


def lift_prior(nens, seed):
    """Entry of the conductance in the pyCATHY perturbation dictionary (pyCATHY has no such parameter)."""
    mean, sd = PRIOR['lift']
    lo, hi = BOUNDS['lift']
    values = truncnorm.rvs((lo - mean) / sd, (hi - mean) / sd, mean, sd, nens, random_state=np.random.default_rng([int(seed), 99]))
    return {'type_parm': 'LIFT', 'nominal': mean, 'mean': mean, 'sd': sd, 'units': '1e-9 1/s',
            'sampling_type': 'normal', 'ensemble_size': nens, 'per_type': None, 'savefig': 'LIFT.png',
            'surf_zones_param': '', 'clip_min': lo, 'clip_max': hi, 'pert_control_name': None,
            'transf_type': 'log-ratio', 'transf_bounds': {'A': lo, 'B': hi}, 'ini_perturbation': values,
            'sampling': values}


def data_mask(centres, names):
    """Data of each parameter for the localisation by exclusion: over the crop, or near the trees."""
    d = tree_distance(centres)
    near = {'crop': d >= TREE_HALF, 'tree': d < TREE_REACH, 'lift': d < TREE_REACH}
    return np.array([near.get(n, np.ones(len(d), bool)) for n in names])


def da_class():
    """run_da.line_da_class() with the parameters of this line."""

    class AgroDA(run_da.line_da_class()):
        def _update_parameter_member(self, ctx, key, key_root, ens_nb):
            if key != PYCATHY_NAME['lift']:
                super()._update_parameter_member(ctx, key, key_root, ens_nb)
            if key == PYCATHY_NAME['crop']:               # the same crop where tree roots grow below it
                self._update_feddes_member(ctx, key, ['ZROOT', str(CROP_AND_TREE - 1)], ens_nb)
            if key == PYCATHY_NAME['tree']:               # working directory: the folder of the member
                lift = ctx.dict_parm_pert.get(PYCATHY_NAME['lift'])
                nodes = np.asarray(self.grid3d['mesh3d_nodes'], float)[:int(self.grid3d['nnod']), 0]
                write_lift('.', nodes - cfg.OFFSET, ctx.dict_parm_pert[key][ctx.update_key][ens_nb],
                           0.0 if lift is None else lift[ctx.update_key][ens_nb])

    return AgroDA


class Agroforestry:
    """The case for run_da.run (see run_da.FivePlants)."""
    da_class = staticmethod(da_class)
    data_mask = staticmethod(data_mask)

    def __init__(self, lift):
        self.lift_in_truth, self.lift_in_model = lift in ('both', 'truth'), lift in ('both', 'model')
        self.names = {k: v for k, v in PYCATHY_NAME.items() if k != 'lift' or self.lift_in_model}
        self.truth = [TRUTH[k] * (k != 'lift' or self.lift_in_truth) for k in self.names]

    def run_name(self, a):
        return f'agro_lift-{a.lift}_{a.surveys}_' + run_da.run_name(a).replace(f'_every{a.freqH}h', '')

    def twin(self, a):
        return twin(self.lift_in_truth, a.surveys, a.forcing, a.days, a.stepH)

    def build(self, simu, a):
        start = {k: PRIOR[k][0] for k in PRIOR}
        return build(simu, a.forcing, a.days, a.stepH, dict(start, lift=start['lift'] * self.lift_in_model))

    def sample_prior(self, simu, a):
        ens = run_da.sample_prior(simu, a.nens, a.seed, scenario())
        del ens[f'ZROOT{CROP_AND_TREE - 1}']              # not a parameter of its own: it follows the crop
        if self.lift_in_model:
            ens['LIFT'] = lift_prior(a.nens, a.seed)
        return ens


def parse(argv=None):
    p = run_da.parser()
    p.description, p.formatter_class = __doc__, argparse.RawDescriptionHelpFormatter
    p.add_argument('-lift', default='both', choices=('both', 'truth', 'model'), help='who has hydraulic lift')
    p.add_argument('-surveys', default='dawn', choices=list(SURVEY_HOURS), help='replaces -freqH')
    p.set_defaults(forcing='single', days=28)
    a = run_da.parse(argv, p)
    if any(h % a.stepH for h in SURVEY_HOURS[a.surveys]):
        p.error('-stepH must divide the survey hours')
    return a


def run(a):
    use()
    return run_da.run(a, Agroforestry(a.lift))


if __name__ == '__main__':
    r = run(parse())
    print(f"{r['name']}: {r['minutes']} min, {r['members_left']} members left")
    for name, t, m, s in zip(Agroforestry(r['lift']).names, r['truth'], r['mean'], r['sd']):
        print(f'  {name}: true {t:.2f}, estimated {m:.2f} +/- {s:.2f} ' + ('1e-9 1/s' if name == 'lift' else 'm'))
