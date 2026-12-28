"""One assimilation run on the 2D line: estimate the root depth of the five plants.

    python run_da.py -method enkf  -loc covariance -freqH 24 -seed 1
    python run_da.py -method esmda -loc exclusion  -iter 4

Every plant starts from the same prior (config.PRIOR_ZROOT). Results go to DATA/da/<name>/:
params.csv (every member at every update), states.npz (last forecast, ensemble mean and sd) and run.json.
"""
import argparse
import json
import os
import shutil
import time

import numpy as np
import pandas as pd

import config as cfg
import line_model
import localisation
import repeated_errors
import run_truth
from line_ert import add_noise, quadrupole_centres

METHODS = ('enkf', 'esmda', 'pf', 'open')
PLANTS = [f'ZROOT{i + 1}' for i in range(cfg.N_PLANTS)]
# pyCATHY numbers ZROOT by vegetation class from 0, and the bare-soil classes come first (fixed root depth)
PYCATHY_NAME = {p: f'ZROOT{cfg.N_BARE + i}' for i, p in enumerate(PLANTS)}
START = 'start'                                          # weights of the starting patterns: start0, start1, ...
LOC_C = 3.0                                              # correlation threshold: best of 1 and 3 in the rhizotron


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-method', default='enkf', choices=METHODS)
    p.add_argument('-loc', default='none', choices=localisation.KINDS)
    p.add_argument('-forcing', default='weekly', choices=list(cfg.FORCINGS))
    p.add_argument('-soil', default='loam', choices=list(cfg.SOILS), help='of the truth and of the members')
    p.add_argument('-days', type=int, default=14)
    p.add_argument('-stepH', type=int, default=3, help='forcing step (h); must divide the survey interval')
    p.add_argument('-freqH', type=int, default=24, help='hours between two surveys')
    p.add_argument('-noise', type=float, default=cfg.NOISE_PCT, help='noise of the ERT data (%%)')
    p.add_argument('-err', type=float, default=None, help='data error given to the DA (%%); default: the noise')
    p.add_argument('-persist', type=float, default=0.0, help='correlation of the noise between surveys (0 to 1)')
    p.add_argument('-repeated', default='ignore', choices=repeated_errors.KINDS,
                   help='errors that repeat between surveys (-persist): ignored by the DA, removed by taking the '
                        'change since the first survey, or estimated as one offset per quadrupole')
    p.add_argument('-badelec', type=int, default=0, help='number of electrodes out of order, drawn with the seed')
    p.add_argument('-nens', type=int, default=32)
    p.add_argument('-inflate', type=float, default=1.0, help='EnKF: factor on the spread after each update')
    p.add_argument('-twin', default='easy', choices=list(cfg.TWINS),
                   help='what differs between the truth and the members: soil, water (uneven at the start), '
                        'archie, hard (soil and water) or field (water and archie)')
    p.add_argument('-fit', default='roots', choices=('roots', 'soil', 'archie'),
                   help='estimated with the root depths: soil (Ks, n and psi_s) or archie (rFluid and n)')
    p.add_argument('-start', default='uniform', choices=('uniform', 'uneven'),
                   help='uneven: every member starts from its own uneven head, which ES-MDA also corrects')
    p.add_argument('-iter', type=int, default=4, help='ES-MDA iterations')
    p.add_argument('-seed', type=int, default=1, help='prior, filter and data noise')
    p.add_argument('-keep', action='store_true', help='keep the CATHY folders of the members')
    return p


def parse(argv=None, p=None):
    p = p or parser()
    a = p.parse_args(argv)
    a.err = a.noise if a.err is None else a.err
    if a.freqH % a.stepH:
        p.error('-freqH must be a multiple of -stepH')
    if a.loc != 'none' and a.method not in ('enkf', 'esmda'):
        p.error('-loc applies to enkf and esmda only')
    if a.loc == 'exclusion' and a.start == 'uneven':
        p.error('-start uneven has no data exclusion rule')
    if a.repeated != 'ignore' and (a.method not in ('enkf', 'esmda') or a.loc == 'exclusion' or not a.persist):
        p.error('-repeated needs -persist, enkf or esmda, and no data exclusion')
    if a.inflate != 1 and a.method != 'enkf':
        p.error('-inflate applies to enkf only')
    return a


def run_name(a):
    it = f'{a.iter}' if a.method == 'esmda' else ''
    options = [(a.soil != 'loam', a.soil), (a.noise != cfg.NOISE_PCT, f'noise{a.noise:g}'),
               (a.err != a.noise, f'err{a.err:g}'), (a.persist, f'persist{a.persist:g}'),
               (a.repeated != 'ignore', a.repeated), (a.badelec, f'bad{a.badelec}'), (a.inflate != 1, f'inflate{a.inflate:g}'), (a.twin != 'easy', a.twin),
               (a.fit != 'roots', f'fit{a.fit}'), (a.start != 'uniform', 'unevenstart')]
    extra = ''.join(f'_{text}' for used, text in options if used)
    return f'{a.method}{it}_{a.loc}_{a.forcing}_{a.days}d_step{a.stepH}h_every{a.freqH}h_N{a.nens}{extra}_s{a.seed}'


def scenario():
    """Prior in the pyCATHY scenario format; one ZROOT per vegetation class, no spread for the bare soil."""
    mean, sd = cfg.PRIOR_ZROOT
    z_mean = line_model.zroot_per_class([mean] * cfg.N_PLANTS)
    bounds = {'min': cfg.ZROOT_BOUNDS['min'] * 0.99, 'max': cfg.ZROOT_BOUNDS['max']}
    return {'per_type': [None, None], 'per_name': ['ic', 'ZROOT'],
            'per_nom': [cfg.PRIOR_PSI[0], z_mean], 'per_mean': [cfg.PRIOR_PSI[0], z_mean],
            'per_sigma': [cfg.PRIOR_PSI[1], [0.0] * cfg.N_BARE + [sd] * cfg.N_PLANTS],
            'per_bounds': [None, [bounds] * len(z_mean)],
            'sampling_type': ['normal', 'normal'], 'transf_type': [None, 'log-ratio'],
            'listUpdateParm': ['St. var.']}


def sample_prior(simu, nens, seed, prior=None):
    """Prior ensemble (pyCATHY perturbation dictionary); prior: a pyCATHY scenario, default `scenario()`."""
    from pyCATHY.DA import perturbate

    np.random.seed(seed)
    ens = {}
    for p in perturbate.perturbate(simu, prior or scenario(), nens):
        ens = perturbate.perturbate_parm(ens, parm=p, type_parm=p['type_parm'], mean=p['mean'], sd=p['sd'],
                                         sampling_type=p['sampling_type'], ensemble_size=nens,
                                         per_type=p['per_type'], savefig=False)
    return ens


def soil_scenario():
    """Prior of the soil parameters (config.SOIL_PRIOR), the same value in the whole soil."""
    names, columns, sds, bounds = zip(*cfg.SOIL_PRIOR.values())
    mean = [cfg.SOIL[c][0] for c in columns]
    log = [b is None for b in bounds]
    return {'per_type': [None] * len(names), 'per_name': list(names), 'per_nom': mean, 'per_mean': mean,
            'per_sigma': list(sds), 'per_bounds': [None if b is None else {'min': b[0], 'max': b[1]} for b in bounds],
            'sampling_type': ['lognormal' if x else 'normal' for x in log],
            'transf_type': ['log' if x else 'log-ratio' for x in log], 'listUpdateParm': ['St. var.']}


def sample_soil(simu, nens, seed):
    """Prior ensemble of the soil parameters. pyCATHY only draws Ks as a log-normal, so psi_s is drawn here."""
    ens = sample_prior(simu, nens, 1000 + seed, soil_scenario())
    key, column, sd, _ = cfg.SOIL_PRIOR['psi_s']
    draw = cfg.SOIL[column][0] * np.exp(sd * np.random.default_rng([seed, 11]).standard_normal(nens))
    for k in ('ini_perturbation', 'sampling'):
        if k in ens[key]:
            ens[key][k] = draw.copy()
    return ens


def archie_scenario():
    """Prior of the Archie parameters (config.ARCHIE_PRIOR)."""
    names = list(cfg.ARCHIE_PRIOR)
    mean = [cfg.ARCHIE[p][0] for p in names]
    sds, bounds = zip(*cfg.ARCHIE_PRIOR.values())
    return {'per_type': [None] * len(names), 'per_name': names, 'per_nom': mean, 'per_mean': mean,
            'per_sigma': list(sds), 'per_bounds': [{'min': b[0], 'max': b[1]} for b in bounds],
            'sampling_type': ['normal'] * len(names), 'transf_type': ['log-ratio'] * len(names),
            'listUpdateParm': ['St. var.']}


def sample_start(ens, n_patterns, seed):
    """Weights of the patterns of the uneven starting head (run_truth.head_patterns), one entry per pattern."""
    n_ens = np.size(ens['ic']['ini_perturbation'])
    draw = np.random.default_rng([seed, 13]).standard_normal((n_patterns, n_ens))
    return {f'{START}{i}': dict(ens['ic'], type_parm=f'{START}{i}', nominal=0.0, mean=0.0, sd=1.0,
                                ini_perturbation=w.copy(), sampling=w.copy()) for i, w in enumerate(draw)}


def observations(line, times, rhoa, a, folder):
    """pyCATHY observations of the surveys, in time order, with their noise."""
    from pyCATHY.DA.observations import read_observations

    meta = line.meta()
    err = a.err
    if a.method == 'open':                                # a huge error leaves the ensemble unchanged
        err = 1e30
        meta.pop('data_err_unit')
    obs = {}
    for t, r in zip(times, rhoa):
        path = os.path.join(folder, f'survey_{int(t) // 3600:04d}h.data')
        line.data(add_noise(r, a.seed, t, a.noise, a.persist), a.err).save(path, 'a b m n k r rhoa err valid')
        obs = read_observations(obs, path, data_type='ERT', data_err=err, tA=float(t), obs_cov_type='data_err',
                                meta=meta, fwdNoiseLevel=0)
    return obs


def update_times(method, times, n_iter):
    """Label of every row of params.csv: day of the update (filters) or iteration (ES-MDA); 0 = prior."""
    return np.arange(n_iter + 1) if method == 'esmda' else np.r_[0, np.asarray(times) / 86400]


def parameter_table(ens, method, times, n_iter, history=None, names=PYCATHY_NAME):
    """Long table update, member, one column per parameter; names: {column: name in pyCATHY}."""
    first = list(names)[0]
    label = update_times(method, times, n_iter)
    if history is None:
        n_up = len(label)
        missing = np.full(np.size(ens[names[first]]['ini_perturbation']), np.nan)
        history = {p: np.array([np.ravel(ens[key]['ini_perturbation'])] +
                               [np.ravel(ens[key].get(f'update_nb{k}', missing)) for k in range(1, n_up)])
                   for p, key in names.items()}
    n_up, n_ens = history[first].shape
    return pd.DataFrame({'update': np.repeat(label[:n_up], n_ens), 'member': np.tile(np.arange(n_ens), n_up),
                         **{p: history[p].ravel() for p in names}})


def line_da_class():
    """pyCATHY's DA class, with the water state carried over the windows that precede the first survey.

    pyCATHY (main, Dec 2026) writes the state of a window as the start of the next one only after the first
    analysis: until then every forcing window restarts from the prior initial condition, so the rain and uptake
    before the first survey are lost.
    When root depths and soil parameters are updated together, pyCATHY also writes the soil file of every member
    with the root depths of the last member; here each member keeps its own.
    With `start_patterns` (n, nodes) set, the starting head of a member is its uniform head plus its own mix of
    these patterns.
    """
    from pyCATHY.DA import cathy_DA
    from pyCATHY.importers import cathy_inputs

    class LineDA(cathy_DA.DA):
        start_patterns = None

        def _update_parameter_member(self, ctx, key, key_root, ens_nb):
            if key_root[0] != START:                      # the weights are written with 'ic'
                super()._update_parameter_member(ctx, key, key_root, ens_nb)

        def _update_ic_member(self, cycle_nb, dict_parm_pert, ens_nb, key, shellprint_update):
            if self.start_patterns is None:
                return super()._update_ic_member(cycle_nb, dict_parm_pert, ens_nb, key, shellprint_update)
            if cycle_nb == 0:
                w = [dict_parm_pert[f'{START}{i}']['ini_perturbation'][ens_nb]
                     for i in range(len(self.start_patterns))]
                head = dict_parm_pert[key]['ini_perturbation'][ens_nb] + np.asarray(w) @ self.start_patterns
                self.update_ic(INDP=1, IPOND=0, pressure_head_ini=np.minimum(head, cfg.UNEVEN_PSI_MAX),
                               filename=os.path.join(os.getcwd(), 'input', 'ic'), backup=False,
                               shellprint_update=shellprint_update)

        def _write_member_soil(self, df, pert_control_name, shellprint_update):
            # working directory: the folder of the member, whose file already holds its new root depths
            _, feddes = cathy_inputs.read_soil(os.path.join('input', 'soil'), self.dem_parameters,
                                               self.cathyH['MAXVEG'])
            self.soil_FP['FP_map'] = feddes
            super()._write_member_soil(df, pert_control_name, shellprint_update)

        def _update_states_from_analysis(self, list_parm2update, cycle_nb, analysis):
            if cycle_nb == 0 and analysis is not None and len(analysis):
                cycle_nb = 1
            super()._update_states_from_analysis(list_parm2update, cycle_nb, analysis)

    return LineDA


class FivePlants:
    """What `run` needs to know about a case; agroforestry.py has another one."""
    da_class = staticmethod(line_da_class)
    data_mask = staticmethod(localisation.plant_data_mask)

    def __init__(self, a):
        self.names = dict(PYCATHY_NAME)                   # estimated parameters: {our name: pyCATHY name}
        self.truth = list(cfg.ZROOT_TRUE)                 # their true values
        if a.fit == 'soil':
            factors = cfg.TRUE_SOIL_FACTORS if 'soil' in cfg.TWINS[a.twin] else {}
            for name, (key, column, _, _) in cfg.SOIL_PRIOR.items():
                self.names[name] = key
                self.truth.append(cfg.SOIL[column][0] * factors.get(column, 1.0))
        if a.fit == 'archie':
            true_law = cfg.TRUE_ARCHIE if 'archie' in cfg.TWINS[a.twin] else cfg.ARCHIE
            for key in cfg.ARCHIE_PRIOR:
                name = key.replace('_Archie', '')
                self.names[name] = key
                self.truth.append(true_law[key][0])

    def run_name(self, a):
        return run_name(a)

    def twin(self, a):
        return run_truth.twin(a.forcing, a.days, a.stepH, a.freqH, a.twin, a.seed)

    def build(self, simu, a):
        grid = line_model.build(simu, a.forcing, a.days, a.stepH, zroot=[cfg.PRIOR_ZROOT[0]] * cfg.N_PLANTS)
        if a.start == 'uneven':
            simu.start_patterns = run_truth.head_patterns(grid.x, grid.depth)[:, grid.index[0], grid.index[1]]
        return grid

    def sample_prior(self, simu, a):
        ens = sample_prior(simu, a.nens, a.seed)
        if a.fit == 'soil':                          # drawn apart: the root depths are those of the other runs
            ens = ens | sample_soil(simu, a.nens, a.seed)
        if a.fit == 'archie':
            ens = ens | sample_prior(simu, a.nens, 2000 + a.seed, archie_scenario())
        if a.start == 'uneven':
            ens = ens | sample_start(ens, len(simu.start_patterns), a.seed)
        return ens


def run(a, case=None):
    from pyCATHY.DA import analysis as analysis_registry
    from pyCATHY.DA import cathy_DA, esmda, esmda_cathy
    from pyCATHY.DA.analysis import AnalysisConfig, DAConfig
    from pyCATHY.DA.observations import make_data_cov

    cathy_DA.RESERVED_CPUS = 0                            # pyCATHY keeps 5 CPUs free by default: 1 worker on 4 CPUs
    cfg.use_soil(a.soil)
    case = case or FivePlants(a)
    params = list(case.names)
    name = case.run_name(a)
    out = os.path.join(cfg.DATA, 'da', name)
    os.makedirs(out, exist_ok=True)
    truth, _, line, times, rhoa = case.twin(a)
    if a.badelec:
        bad = np.random.default_rng(a.seed).choice(cfg.N_ELEC, a.badelec, replace=False)
        line, kept = line.without(bad, out)
        rhoa = rhoa[:, kept]

    started = time.time()
    projects = os.path.join(cfg.DATA, 'projects')
    shutil.rmtree(os.path.join(projects, name), ignore_errors=True)   # members of an interrupted run
    simu = case.da_class()(dirName=projects, prj_name=name, notebook=False)
    grid = case.build(simu, a)
    simu.create_mesh_vtk()
    obs = observations(line, times, rhoa, a, out)
    make_data_cov(simu, obs, list_assimilated_obs='all', diagonal=True)
    ens = case.sample_prior(simu, a)
    simu.set_Archie_parm(porosity=[cfg.POROSITY], **cfg.ARCHIE)

    extra = [k for k in ens if k == 'ic' or k.startswith(START)] if a.method == 'esmda' else []
    names = list(case.names.values()) + extra             # the filters correct the state, ES-MDA its start
    c = LOC_C if a.loc == 'covariance' else 0.0
    mask = case.data_mask(quadrupole_centres(line.scheme), params + extra) if a.loc == 'exclusion' else None
    da_config = dict(seed=a.seed, threshold_rejected=80, use_log_transformed_obs=True, psi_bounds=cfg.PSI_BOUNDS,
                     cleanup_vtk='all')
    cathy_options = dict(TRAFLAG=0, DTMIN=cfg.DTMIN, DELTAT=1.0, DTMAX=cfg.DTMAX, TOLUNS=cfg.TOLUNS)

    if a.method == 'esmda':
        esmda_cathy.PRINT_LAG_TOL = cfg.DTMAX             # CATHY prints up to one time step late, as in the truth
        plain = esmda.esmda_update
        esmda.esmda_update = localisation.localised_update(plain, c, None if mask is None
                                                           else np.tile(mask, (1, len(times))))
        if a.repeated != 'ignore':
            esmda.esmda_update = repeated_errors.smoother_update(esmda.esmda_update, a.repeated, a.persist, len(times))
        try:
            res = simu.run_DA_esmda(dict_obs=obs, list_parm2update=names, dict_parm_pert=ens, parallel=True,
                                    list_assimilated_obs='all', da_config=DAConfig(**da_config),
                                    config=esmda.ESMDAConfig(n_iter=a.iter, seed=a.seed), **cathy_options)
        finally:
            esmda.esmda_update = plain
        history = {p: np.array([np.ravel(simu.transform_parameters([case.names[p]], param=h[j], back=True)[0])
                                for h in res.param_history]) for j, p in enumerate(params)}
        table = parameter_table(ens, a.method, times, a.iter, history, case.names)
        table.loc[~res.valid[table['member']], params] = np.nan
        misfit = np.asarray(res.misfit_history).tolist()
    else:
        localisation.adaptive.register(c)
        if a.repeated != 'ignore':
            filters = analysis_registry.ANALYSES
            filters[localisation.adaptive.FILTER_NAME] = repeated_errors.FilterUpdate(
                filters[localisation.adaptive.FILTER_NAME], a.repeated, a.persist)
        analysis = AnalysisConfig(localisation_matrix=mask, inflation_states=a.inflate, inflation_params=a.inflate)
        filter_name = 'pf' if a.method == 'pf' else localisation.adaptive.FILTER_NAME
        simu.run_DA_sequential(dict_obs=obs, list_assimilated_obs='all', list_parm2update=['St. var.'] + names,
                               DA_type=filter_name, dict_parm_pert=ens, parallel=True,
                               config=DAConfig(analysis=analysis, **da_config),
                               **cathy_options)
        table = parameter_table(ens, a.method, times, a.iter, names=case.names)
        misfit = None

    table.to_csv(os.path.join(out, 'params.csv'), index=False, float_format='%.6g')
    save_states(simu, truth, grid, out)
    last = table[table['update'] == table['update'].max()][params]
    info = dict(vars(a), name=name, minutes=round((time.time() - started) / 60, 1), misfit=misfit,
                members_left=int(last.notna().all(axis=1).sum()), params=params, truth=np.asarray(case.truth).tolist(),
                mean=[float(f'{v:.5g}') for v in last.mean()], sd=[float(f'{v:.5g}') for v in last.std()])
    with open(os.path.join(out, 'run.json'), 'w') as f:
        json.dump(info, f, indent=1)
    if not a.keep:
        shutil.rmtree(os.path.join(projects, name, 'DA_Ensemble'), ignore_errors=True)
    return info


def save_states(simu, truth, grid, out):
    """Ensemble mean and sd of the last forecast, and the truth at the same time, as sections."""
    ds = simu.states_dataset().isel(cycle=-1)
    keep = {}
    for v in ('psi', 'sw'):
        x = np.asarray(ds[v].transpose('member', 'node').values, float)
        keep[v + '_mean'], keep[v + '_sd'] = grid.section(np.nanmean(x, 0)), grid.section(np.nanstd(x, 0))
        keep[v + '_true'] = grid.section(truth[v][-1])
    np.savez_compressed(os.path.join(out, 'states.npz'), x=grid.x, depth=grid.depth, time=truth['times'][-1], **keep)


if __name__ == '__main__':
    r = run(parse())
    print(f"{r['name']}: {r['minutes']} min, {r['members_left']} members left")
    for name, t, m, s in zip(r['params'], r['truth'], r['mean'], r['sd']):
        print(f'  {name}: true {t:.3g}, estimated {m:.3g} +/- {s:.2g}')
