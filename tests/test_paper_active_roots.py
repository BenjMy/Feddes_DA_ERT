"""Tests of paper_active_roots/ (virtual 2D line). The CATHY ones need gfortran and take about a minute."""
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

PAPER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'paper_active_roots')
sys.path.insert(0, PAPER)

import active_depth  # noqa: E402
import config as cfg  # noqa: E402
import line_model  # noqa: E402
import localisation  # noqa: E402

needs_cathy = pytest.mark.skipif(shutil.which('gfortran') is None, reason='CATHY needs gfortran')


def fake_grid():
    """Grid object with the geometry of the line, without running CATHY."""
    x, y = np.meshgrid(np.arange(cfg.NX + 1) * cfg.DX, np.arange(cfg.NY + 1) * cfg.DX)
    surface = np.c_[x.ravel(), y.ravel()]
    nodes = np.vstack([np.c_[surface, np.full(len(surface), -d)] for d in cfg.LAYER_EDGES])
    ny, nx = x.shape
    tetra = []
    for k in range(len(cfg.LAYER_EDGES) - 1):
        for i in range(nx - 1):
            for j in range(ny - 1):
                c = [k * nx * ny + j * nx + i + o for o in (0, 1, nx, nx + 1)]
                a0, a1, a2, a3 = c
                b0, b1, b2, b3 = (v + nx * ny for v in c)
                tetra += [(a0, a1, a3, b3), (a0, a3, a2, b3), (a0, a2, b2, b3), (a0, b2, b0, b3), (a0, b0, b1, b3),
                          (a0, b1, a1, b3)]
    return line_model.Grid({'mesh3d_nodes': nodes, 'mesh_tetra': np.array(tetra) + 1, 'nnod': len(surface)})


def test_active_depth_without_stress():
    assert active_depth.active_depth_unstressed(0.40) == pytest.approx(0.245, abs=0.002)
    depth = np.linspace(0, 1, 2001)
    assert active_depth.active_depth(depth, np.full(2001, -1.0), 0.40) == pytest.approx(0.245, abs=0.002)


def test_uptake_sums_to_the_demand_and_dry_topsoil_deepens_z90():
    depth = np.linspace(0, 1, 401)
    psi = np.full(401, -1.0)
    q = active_depth.uptake_profile(depth, psi, 0.5, 5.0)
    assert np.sum(q * active_depth.node_thickness(depth)) == pytest.approx(5.0)
    dry = np.where(depth < 0.1, -60.0, psi)
    assert active_depth.active_depth(depth, dry, 0.5) > active_depth.active_depth(depth, psi, 0.5)


def test_plants_do_not_touch_and_have_ten_cells():
    veg = line_model.plant_map()[0]
    assert np.bincount(veg)[cfg.N_BARE + 1:].tolist() == [10] * cfg.N_PLANTS
    veg = veg[cfg.N_BARE:]
    assert np.all((np.diff(veg) == 0) | (veg[1:] == 1) | (veg[:-1] == 1))
    assert set(line_model.plant_map().ravel()) == set(range(1, cfg.N_BARE + cfg.N_PLANTS + 1))


@pytest.mark.parametrize('name', list(cfg.FORCINGS))
@pytest.mark.parametrize('step_h', [1, 3, 6])
def test_forcing_water_amounts(name, step_h):
    t, rain, demand = line_model.forcing_series(name, 14, step_h)
    dt = np.diff(t)
    dose, every = cfg.FORCINGS[name]
    n_rain = 1 if every is None else int(np.ceil(14 / every))
    assert np.sum(rain[:-1] * dt) == pytest.approx(dose * 1e-3 * n_rain)
    assert np.sum(demand[:-1] * dt) == pytest.approx(14)


def test_uniform_soil_gives_its_own_resistivity(tmp_path):
    from line_ert import LineERT

    line = LineERT(str(tmp_path), fake_grid())
    rhoa = line.simulate(np.full(len(line.grid.nodes), 0.5))
    rho = cfg.ARCHIE['rFluid_Archie'][0] / (cfg.POROSITY * 0.5) ** 2
    assert rhoa == pytest.approx(rho, rel=0.01)


def test_mapping_puts_cathy_values_at_the_right_place(tmp_path):
    import pygimli as pg
    from line_ert import LineERT

    grid = fake_grid()
    line = LineERT(str(tmp_path), grid)
    x, depth = grid.nodes[:, 0] - cfg.OFFSET, -grid.nodes[:, 2]
    # Archie resistivity that is linear in x and depth: the interpolation must return it exactly
    target = 100 + 5 * x + 20 * depth
    sat = np.sqrt(cfg.ARCHIE['rFluid_Archie'][0] / target) / cfg.POROSITY
    mesh = pg.load(line.bms)
    cells = np.array([c.center() for c in mesh.cells()])
    inside = (cells[:, 0] > 0) & (cells[:, 0] < 9.4) & (cells[:, 1] > -1.8)
    got = line.resistivity(sat)[inside]
    assert got == pytest.approx(100 + 5 * cells[inside, 0] - 20 * cells[inside, 1], rel=2e-3)


def test_edge_nodes_do_not_get_the_roots_of_another_plant():
    z = np.array(line_model.zroot_per_class(cfg.ZROOT_TRUE))
    nodes = z[line_model.node_class(line_model.plant_map()[0]) - 1]
    x = np.arange(cfg.NX + 1) * cfg.DX - cfg.OFFSET
    for xp, zp in zip(cfg.PLANT_X, cfg.ZROOT_TRUE):
        d = np.abs(x - xp)
        assert np.all(nodes[d < cfg.PLANT_WIDTH / 2 - 1e-6] == zp)
        assert np.all(nodes[np.isclose(d, cfg.PLANT_WIDTH / 2)] == cfg.ZROOT_BARE)


@needs_cathy
def test_uptake_formula_gives_the_et_of_cathy(tmp_path, monkeypatch):
    """The uptake drawn in the figures, summed over depth, equals the actual ET that CATHY writes."""
    import active_depth
    import run_truth

    monkeypatch.setattr(cfg, 'DATA', str(tmp_path))
    monkeypatch.chdir(tmp_path)
    truth, grid = run_truth.load('weekly', 4, 3)
    et = run_truth.actual_et('weekly', 4, 3)
    times, _, demand = line_model.forcing_series('weekly', 4, 3)
    dz = active_depth.node_thickness(grid.depth)
    k = np.flatnonzero((times > 86400) & (demand > 0))    # after the first day: no fast infiltration in a time step
    for i, z in enumerate(cfg.ZROOT_TRUE):
        cols = grid.plant_columns(i)
        ours = [np.mean([np.sum(active_depth.uptake_profile(grid.depth, grid.section(truth['psi'][s])[:, j], z,
                                                            cfg.ET_PLANT * demand[s] * 86400) * dz) for j in cols])
                for s in k]
        assert et[np.ix_(k, cols)].mean(1) == pytest.approx(ours, rel=0.01)


def test_noise_level_and_persistence():
    from line_ert import add_noise

    noise = np.array([add_noise(np.ones(20000), 1, t, 10.0, 0.7) - 1 for t in (86400, 172800)])
    assert noise.std(1) == pytest.approx([0.10, 0.10], rel=0.03)
    assert np.corrcoef(noise)[0, 1] == pytest.approx(0.7, abs=0.02)
    noise = np.array([add_noise(np.ones(20000), 1, t) - 1 for t in (86400, 172800)])
    assert abs(np.corrcoef(noise)[0, 1]) < 0.02


def test_bad_electrodes_are_removed(tmp_path):
    from line_ert import LineERT

    line = LineERT(str(tmp_path), fake_grid())
    short, kept = line.without([3, 20], tmp_path)
    before, after = line.scheme, short.scheme             # pyGIMLi frees the arrays of a temporary container
    used = np.array([np.array(after[c], int) for c in 'abmn'])
    assert not np.isin(used, [3, 20]).any()
    assert after.size() == kept.sum() < before.size()
    assert np.allclose(np.array(after['k']), np.array(before['k'])[kept])


def test_run_name_lists_the_options_that_are_not_default():
    import run_da

    assert run_da.run_name(run_da.parse([])) == 'enkf_none_weekly_14d_step3h_every24h_N32_s1'
    name = run_da.run_name(run_da.parse(['-soil', 'clay_loam', '-noise', '10', '-err', '5', '-badelec', '4']))
    assert name == 'enkf_none_weekly_14d_step3h_every24h_N32_clay_loam_noise10_err5_bad4_s1'


def test_exclusion_mask():
    centres = np.array([1.7, 3.0, 4.0, 6.2])              # over plant 1, plant 2, bare soil, plant 4
    m = localisation.plant_data_mask(centres, ['ZROOT1', 'ZROOT2', 'ZROOT4', 'ic'])
    assert m.tolist() == [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [1, 1, 1, 1]]


def test_localised_esmda_update():
    from pyCATHY.DA.esmda import esmda_update

    rng = np.random.default_rng(0)
    p = rng.standard_normal((2, 200))
    pred = np.vstack([p[0], p[1]])                        # datum i sees parameter i only
    data, cov = np.array([1.0, 5.0]), np.array([0.01, 0.01])
    plain = esmda_update(p, pred, data, cov, 1.0, rng=np.random.default_rng(1))
    same = localisation.localised_update(esmda_update)(p, pred, data, cov, 1.0, rng=np.random.default_rng(1))
    assert np.allclose(plain, same)
    only_first = localisation.localised_update(esmda_update, mask=np.array([[True, False], [False, False]]))
    out = only_first(p, pred, data, cov, 1.0, rng=np.random.default_rng(1))
    assert out[0].mean() == pytest.approx(1.0, abs=0.05)
    assert np.array_equal(out[1], p[1])                   # no data: unchanged


def test_esmda_with_a_correlation_threshold():
    """Same update as pyCATHY when every correlation is kept, and no divergence with many data and few members."""
    from pyCATHY.DA.esmda import esmda_update

    rng = np.random.default_rng(0)
    h = rng.standard_normal((400, 5)) + 2                 # every datum sees every parameter: spurious cut-offs
    p = 0.2 * rng.standard_normal((5, 32)) + 0.2
    data, cov = np.zeros(400), np.full(400, 0.1 ** 2)
    plain = esmda_update(p, h @ p, data, cov, 4.0, rng=np.random.default_rng(1))
    assert np.allclose(localisation.thresholded_update(p, h @ p, data, cov, 4.0, 1e-9, np.random.default_rng(1)), plain)
    update = localisation.localised_update(esmda_update, c=3.0)
    for _ in range(4):
        p = update(p, h @ p, data, cov, 4.0, rng=rng)
    assert np.abs(p).max() < 0.2


def correlated_case():
    """Linear case with a drifting signal: data y[t] = h[t] p + error, 70 % of the error variance repeated."""
    rng = np.random.default_rng(3)
    n_t, n_q, share, s2 = 8, 6, 0.7, 0.3 ** 2
    h = rng.standard_normal((n_q, 2)) * np.linspace(0.3, 1, n_t)[:, None, None]
    fixed = rng.standard_normal(n_q)
    error = np.sqrt(s2) * (np.sqrt(share) * fixed + np.sqrt(1 - share) * rng.standard_normal((n_t, n_q)))
    y = h @ np.array([0.8, -0.5]) + error
    full = s2 * np.kron(share * np.ones((n_t, n_t)) + (1 - share) * np.eye(n_t), np.eye(n_q))
    tall = h.reshape(-1, 2)
    cov = np.linalg.inv(np.eye(2) + tall.T @ np.linalg.solve(full, tall))        # exact posterior, prior N(0, 1)
    return h, y, share, s2, cov @ tall.T @ np.linalg.solve(full, y.ravel()), np.sqrt(np.diag(cov)), rng


@pytest.mark.parametrize('method', ['enkf', 'esmda'])
def test_offset_per_quadrupole_gives_the_exact_posterior(method):
    import repeated_errors
    from pyCATHY.DA import analysis
    from pyCATHY.DA.esmda import esmda_update

    h, y, share, s2, mean, sd, rng = correlated_case()
    np.random.seed(0)
    p = rng.standard_normal((2, 20000))
    if method == 'esmda':
        update = repeated_errors.smoother_update(esmda_update, 'offset', share, len(h))
        for _ in range(4):
            p = update(p, h.reshape(-1, 2) @ p, y.ravel(), np.full(y.size, s2), 4.0, rng=rng)
    else:
        localisation.adaptive.register(0.0)
        step = repeated_errors.FilterUpdate(analysis.ANALYSES[localisation.adaptive.FILTER_NAME], 'offset', share)
        for ht, yt in zip(h, y):                          # the state is a copy of the parameters
            out = step(yt, np.full(len(yt), s2), p, p.copy(), ht @ p, analysis.AnalysisConfig())
            p = out.analysis_param.T
            assert out.analysis.shape == p.shape and np.allclose(out.analysis, p)
            assert len(out.diagnostics['A']) == 4 and len(out.diagnostics['dAS']) == 2
    assert np.allclose(p.mean(1), mean, atol=0.01) and np.allclose(p.std(1), sd, rtol=0.05)


@pytest.mark.parametrize('method', ['enkf', 'esmda'])
def test_difference_ignores_a_constant_error(method):
    import repeated_errors
    from pyCATHY.DA import analysis
    from pyCATHY.DA.esmda import esmda_update

    h, y, share, s2, *_ = correlated_case()
    prior = np.random.default_rng(0).standard_normal((2, 50))
    shift = 5 * np.random.default_rng(1).standard_normal(y.shape[1])
    result = []
    for data in (y, y + shift):
        p, rng = prior.copy(), np.random.default_rng(2)
        np.random.seed(2)
        if method == 'esmda':
            update = repeated_errors.smoother_update(esmda_update, 'difference', share, len(h))
            p = update(p, h.reshape(-1, 2) @ p, data.ravel(), np.full(y.size, s2), 1.0, rng=rng)
        else:
            localisation.adaptive.register(0.0)
            step = repeated_errors.FilterUpdate(analysis.ANALYSES[localisation.adaptive.FILTER_NAME], 'difference',
                                                share)
            for t, (ht, yt) in enumerate(zip(h, data)):
                p = step(yt, np.full(len(yt), s2), p, p.copy(), ht @ p, analysis.AnalysisConfig()).analysis_param.T
                assert t or np.allclose(p, prior)         # the first survey is only the reference
        result.append(p)
    assert np.allclose(*result) and not np.allclose(result[0], prior)


def test_linear_sd():
    from run_sensitivity import linear_sd

    assert linear_sd(np.array([[2.0, 0], [0, 4.0]]), 0.1) == pytest.approx([0.05, 0.025])


def spy_on_predictions(method, monkeypatch):
    """List filled with the apparent resistivities predicted by the members during the next DA run."""
    from pyCATHY.DA import cathy_DA, esmda

    seen = []
    if method == 'enkf':
        original = cathy_DA.DA._validate_prediction

        def spy(self, prediction, *args, **kw):
            seen.append(np.asarray(prediction, float))
            return original(self, prediction, *args, **kw)
        monkeypatch.setattr(cathy_DA.DA, '_validate_prediction', spy)
    else:
        original = esmda.run_esmda

        def spy(param, forward, data, *args, **kw):
            def forward_spy(p, valid):
                pred, ok = forward(p, valid)
                seen.append(10 ** pred - 1e-3)
                return pred, ok
            return original(param, forward_spy, data, *args, **kw)
        monkeypatch.setattr(esmda, 'run_esmda', spy)
    return seen


@needs_cathy
@pytest.mark.parametrize('method', ['enkf', 'esmda'])
def test_members_with_the_true_parameters_reproduce_the_truth(method, tmp_path, monkeypatch):
    """No spread around the true values and no noise: the predicted data must equal the surveys.

    Fails if a survey is compared with the state of another time (the 6 h lag of the rhizotron EnKF runs), or
    if the water state is not carried from one forcing window to the next before the first survey.
    """
    import run_da
    import run_truth

    monkeypatch.setattr(cfg, 'DATA', str(tmp_path))
    monkeypatch.setattr(run_da, 'add_noise', lambda r, *options: r)
    prior = run_da.scenario()
    i = prior['per_name'].index('ZROOT')
    prior['per_nom'][i] = prior['per_mean'][i] = line_model.zroot_per_class(cfg.ZROOT_TRUE)
    prior['per_sigma'] = [1e-6, [0.0] * cfg.N_BARE + [1e-6] * cfg.N_PLANTS]
    monkeypatch.setattr(run_da, 'scenario', lambda: prior)

    seen = spy_on_predictions(method, monkeypatch)
    monkeypatch.chdir(tmp_path)
    a = run_da.parse(['-method', method, '-days', '2', '-stepH', '6', '-freqH', '24', '-nens', '3', '-iter', '1'])
    run_da.run(a)
    _, _, _, times, rhoa = run_truth.twin(a.forcing, a.days, a.stepH, a.freqH)
    pred = np.array(seen) if method == 'enkf' else seen[0].reshape(len(times), -1, 3)
    assert pred.shape == (2, rhoa.shape[1], 3)
    # 1 %: small next to the 5 % data error; one survey later or earlier differs by more than 10 %
    assert np.abs(pred / rhoa[:, :, None] - 1).max() < 0.01
    assert np.abs(rhoa[1] / rhoa[0] - 1).max() > 0.10


@needs_cathy
def test_members_with_the_true_soil_reproduce_the_truth(tmp_path, monkeypatch):
    """Twin with another soil, estimated by the EnKF: at the true soil and root depths the data must match."""
    import run_da
    import run_truth

    monkeypatch.setattr(cfg, 'DATA', str(tmp_path))
    monkeypatch.setattr(run_da, 'add_noise', lambda r, *options: r)
    roots, soil = run_da.sample_prior, run_da.sample_soil
    seen = spy_on_predictions('enkf', monkeypatch)

    def at_the_truth(ens, values):
        for key, v in values.items():
            ens[key]['ini_perturbation'] = v * (1 + 1e-6 * np.arange(3))
        return ens
    monkeypatch.setattr(run_da, 'sample_prior', lambda simu, nens, seed, prior=None: at_the_truth(
        roots(simu, nens, seed, prior), {} if prior else dict(
            {run_da.PYCATHY_NAME[p]: z for p, z in zip(run_da.PLANTS, cfg.ZROOT_TRUE)}, ic=cfg.PSI_INI)))
    monkeypatch.setattr(run_da, 'sample_soil', lambda simu, nens, seed: at_the_truth(
        soil(simu, nens, seed), {key: cfg.SOIL[c][0] * cfg.TRUE_SOIL_FACTORS[c]
                                 for key, c, _, _ in cfg.SOIL_PRIOR.values()}))
    monkeypatch.chdir(tmp_path)
    a = run_da.parse('-days 2 -stepH 6 -nens 3 -twin soil -fit soil'.split())
    run_da.run(a)
    rhoa = run_truth.twin(a.forcing, a.days, a.stepH, a.freqH, 'soil')[-1]
    other = run_truth.twin(a.forcing, a.days, a.stepH, a.freqH)[-1]
    assert np.abs(np.array(seen) / rhoa[:, :, None] - 1).max() < 0.01
    assert np.abs(other / rhoa - 1).max() > 0.03          # the soil matters for the data


@needs_cathy
@pytest.mark.parametrize('method', ['enkf', 'esmda'])
def test_every_member_runs_with_its_own_roots_and_soil(method, tmp_path, monkeypatch):
    """The CATHY input of each member must hold the values that the DA gave to that member."""
    import run_da

    monkeypatch.setattr(cfg, 'DATA', str(tmp_path))
    monkeypatch.chdir(tmp_path)
    seen = []
    info = run_da.run(run_da.parse(['-method', method, '-fit', 'soil', '-keep'] +
                                   '-days 1 -stepH 6 -nens 4 -iter 1 -noise 10'.split()))
    table = pd.read_csv(tmp_path / 'da' / info['name'] / 'params.csv')
    for m in range(4):
        path = tmp_path / 'projects' / info['name'] / 'DA_Ensemble' / f'cathy_{m + 1}' / 'input' / 'soil'
        with open(path) as f:
            lines = [x.split() for x in f if x.strip()]
        roots = [float(x[3]) for x in lines[3 + cfg.N_BARE:3 + cfg.N_BARE + cfg.N_PLANTS]]
        soil = [x for x in lines if len(x) == 8 and x[0][0].isdigit()][-1]
        file_values = np.array(roots + [float(soil[0]), float(soil[5]), float(soil[7])])
        seen.append(file_values)
        given = table[table.member == m][info['params']].to_numpy()
        assert (np.abs(given / file_values - 1).max(1) < 0.01).any()
    assert np.std(seen, axis=0).min() > 0


@needs_cathy
@pytest.mark.parametrize('method', ['enkf', 'esmda'])
def test_members_with_the_true_start_and_archie_law_reproduce_the_truth(method, tmp_path, monkeypatch):
    """Twin 'field': with the true uneven start, Archie law and root depths the predicted data must match."""
    import run_da
    import run_truth

    monkeypatch.setattr(cfg, 'DATA', str(tmp_path))
    monkeypatch.setattr(cfg, 'START_VARIANCE', 0.9999)    # enough patterns to write the true start exactly
    monkeypatch.setattr(run_da, 'add_noise', lambda r, *options: r)
    prior, start = run_da.sample_prior, run_da.sample_start
    values = {run_da.PYCATHY_NAME[p]: z for p, z in zip(run_da.PLANTS, cfg.ZROOT_TRUE)}
    values |= {key: cfg.TRUE_ARCHIE[key][0] for key in cfg.ARCHIE_PRIOR} | {'ic': cfg.PSI_INI}
    near_one = 1 + 1e-6 * np.arange(3)

    def true_prior(*args):
        ens = prior(*args)
        for key in set(ens) & set(values):
            ens[key]['ini_perturbation'] = values[key] * near_one
        return ens

    def true_start(ens, n, seed):
        grid = run_truth.load('weekly', 2, 6, 'field', seed)[1]
        patterns = run_truth.head_patterns(grid.x, grid.depth).reshape(n, -1)
        field = run_truth.uneven_head(grid.x, grid.depth, seed).ravel() - cfg.PSI_INI
        weights = np.linalg.lstsq(patterns.T, field, rcond=None)[0]
        ens = start(ens, n, seed)
        for i, w in enumerate(weights):
            ens[f'{run_da.START}{i}']['ini_perturbation'] = w * near_one
        return ens
    monkeypatch.setattr(run_da, 'sample_prior', true_prior)
    monkeypatch.setattr(run_da, 'sample_start', true_start)
    seen = spy_on_predictions(method, monkeypatch)
    monkeypatch.chdir(tmp_path)
    a = run_da.parse(['-method', method] + '-days 2 -stepH 6 -nens 3 -iter 1 -twin field -start uneven '
                                           '-fit archie'.split())
    info = run_da.run(a)
    assert info['truth'][5:] == [5.5, 1.8] and info['params'][5:] == ['rFluid', 'n']
    rhoa = run_truth.twin(a.forcing, a.days, a.stepH, a.freqH, 'field', a.seed)[-1]
    pred = np.array(seen) if method == 'enkf' else seen[0].reshape(2, -1, 3)
    assert np.abs(pred / rhoa[:, :, None] - 1).max() < 0.01
    for kind in ('water', 'archie'):                      # each of the two differences matters for the data
        assert np.abs(run_truth.twin(a.forcing, a.days, a.stepH, a.freqH, kind, a.seed)[-1] / rhoa - 1).max() > 0.03


@needs_cathy
@pytest.mark.parametrize('method', ['enkf', 'esmda'])
def test_every_member_has_its_own_start_and_archie_law(method, tmp_path, monkeypatch):
    import run_da
    from pyCATHY.DA import cathy_DA, mapper

    heads, laws = [], []
    write_ic, predict = cathy_DA.DA.update_ic, mapper._map_ERT_parallel

    def ic_spy(self, *args, **kw):
        if 'cathy_' in os.getcwd() and np.ndim(kw.get('pressure_head_ini')) == 1:
            heads.append(np.array(kw['pressure_head_ini']))
        return write_ic(self, *args, **kw)

    def map_spy(dict_obs, count, project, archie, *args, **kw):
        laws.append([np.array(archie[key], float) for key in cfg.ARCHIE_PRIOR])
        return predict(dict_obs, count, project, archie, *args, **kw)
    monkeypatch.setattr(cathy_DA.DA, 'update_ic', ic_spy)
    monkeypatch.setattr(mapper, '_map_ERT_parallel', map_spy)
    monkeypatch.setattr(cfg, 'DATA', str(tmp_path))
    monkeypatch.chdir(tmp_path)
    a = run_da.parse(['-method', method] + '-days 2 -stepH 6 -nens 4 -iter 1 -noise 10 -start uneven '
                                           '-fit archie'.split())
    info = run_da.run(a)
    table = pd.read_csv(tmp_path / 'da' / info['name'] / 'params.csv')
    first = np.array(heads[:4])
    assert first.std(1).min() > 0.1 and first.std(0).mean() > 0.2      # uneven, and different between the members
    assert np.array(laws[0]).shape == (2, 4)
    for k in (0, 1):                                      # the law of each prediction is that of the member
        given = table[table['update'] == table['update'].unique()[k]][['rFluid', 'n']].to_numpy().T
        assert np.allclose(laws[k if method == 'enkf' else 2 * k], given, rtol=1e-4)      # ES-MDA: 2 surveys a run
    if method == 'esmda':                                 # the start is corrected too
        assert np.abs(np.array(heads[-4:]) - first).max() > 0.01


def test_twins_and_stage_3():
    import run_benchmark
    import run_da
    import run_truth

    assert run_truth.twin_tag('easy', 1) == '' and run_truth.twin_tag('hard', 2) == '_hard2'
    assert run_truth.twin_tag('soil', 1) == run_truth.twin_tag('soil', 2)
    cases = run_benchmark.STAGES['3']()
    assert len({run_benchmark.folder(c) for c in cases}) == len(cases) == 36
    others = {run_benchmark.folder(c) for s in ('1', '2') for c in run_benchmark.STAGES[s]()}
    assert not others & {run_benchmark.folder(c) for c in cases}
    case = run_da.FivePlants(run_da.parse(['-twin', 'hard', '-fit', 'soil']))
    assert case.truth[5] == pytest.approx(2 * cfg.SOIL['PERMX'][0]) and list(case.names)[5:] == ['Ks', 'n', 'psi_s']
    assert run_da.FivePlants(run_da.parse(['-fit', 'soil'])).truth[5] == cfg.SOIL['PERMX'][0]


def test_later_stages_have_new_cases():
    import run_benchmark

    folders = {s: [run_benchmark.folder(c) for c in run_benchmark.STAGES[s]()] for s in ('1', '2', '3', 'remedy', 'spread', 'frequency', 'seeds', 'repeated')}
    assert len(set(folders['remedy'])) == len(set(folders['spread'])) == 24
    assert len(set(folders['frequency'])) == 18 and len(set(folders['repeated'])) == 24
    assert len(set(sum(folders.values(), []))) == sum(len(set(f)) for f in folders.values())


def test_score_of_a_run():
    import score
    truth = [0.35, 0.70, 0.20, 0.90, 0.50]
    # two members, three updates: plant 1 enters the tolerance at update 1 and stays, plant 2 leaves it at the end
    rows = []
    for up, (a, b) in enumerate([(0.60, 0.70), (0.36, 0.70), (0.35, 0.80)]):
        for m, d in enumerate((-0.02, 0.02)):
            rows.append([up, m, a + d, b + d, 0.20 + d, 0.90 + d, 0.50 + d])
    s = score.score_run(pd.DataFrame(rows, columns=['update', 'member'] + score.PLANTS), truth)
    assert s.recovered.tolist() == [True, False, True, True, True]
    assert s.covered.tolist() == [True, False, True, True, True]
    assert s.first_update[0] == 1 and np.isnan(s.first_update[1]) and s.first_update[2] == 0
    assert s.error[1] == pytest.approx(0.10)

    runs = [s.assign(seed=k, minutes=1.0, **dict(dict.fromkeys(score.OPTIONS, 0), method='enkf', nens=n))
            for n in (32, 128) for k in (1, 2)]
    assert score.summary(pd.concat(runs)).runs.to_dict() == {('enkf', 32): 2, ('enkf', 128): 2}


def test_uneven_initial_head_of_the_harder_twin():
    import run_truth

    x, depth = np.arange(0, 10.01, 0.1), cfg.LAYER_EDGES
    fields = np.array([run_truth.uneven_head(x, depth, s) for s in range(40)])
    assert np.array_equal(fields[3], run_truth.uneven_head(x, depth, 3))
    assert fields.mean() == pytest.approx(cfg.PSI_INI, abs=0.05)
    assert fields.std() == pytest.approx(cfg.UNEVEN_PSI_SD, rel=0.1)
    near, far = fields[:, 5, 50] - fields[:, 5, 51], fields[:, 5, 50] - fields[:, 5, 90]
    assert near.std() < 0.3 * far.std()                   # smooth along the line

    patterns = run_truth.head_patterns(x, depth)          # the start of the members has the same statistics
    draw = np.random.default_rng(0).standard_normal((400, len(patterns)))
    members = np.tensordot(draw, patterns, 1)
    assert members.std() == pytest.approx(cfg.UNEVEN_PSI_SD, rel=0.1)
    assert np.diff(members, axis=2).std() == pytest.approx(np.diff(fields, axis=2).std(), rel=0.1)


# --- agroforestry line --------------------------------------------------------------------------------------
@pytest.fixture
def agro(monkeypatch):
    """The agroforestry module with its geometry in use; the five-plant line is back after the test."""
    import agroforestry

    for name in ('OFFSET', 'DX', 'NX', 'BASE', 'LAYER_EDGES', 'N_ELEC', 'ELEC_SPACING', 'FWD_CELL'):
        monkeypatch.setattr(cfg, name, getattr(cfg, name))
    agroforestry.use()
    return agroforestry


def test_agroforestry_edge_nodes_and_data_mask(agro):
    cells = agro.plant_map()[0]
    x = np.arange(cfg.NX + 1) * cfg.DX - cfg.OFFSET
    nodes = line_model.node_class(cells)
    d = agro.tree_distance(x)
    assert (nodes[d < agro.TREE_HALF - 1e-6] == agro.TREE).all()
    assert (nodes[d > agro.TREE_REACH + 1e-6] == agro.CROP).all()
    assert set(nodes) == {agro.CROP, agro.CROP_AND_TREE, agro.TREE}
    assert agro.root_density(np.array([6.0, 6.9, 8.0, 9.0, 12.0])).tolist() == pytest.approx([1, 1, 0.5, 0, 0])
    m = agro.data_mask([6.0, 8.0, 12.0], ['tree', 'crop', 'lift', 'ic'])
    assert m.tolist() == [[1, 1, 0], [0, 1, 1], [1, 1, 0], [1, 1, 1]]


@needs_cathy
def test_lift_creates_no_water_and_moves_it_sideways(agro, tmp_path, monkeypatch):
    """One day: rain in the morning, demand until 20:00. The water is counted from 21:00 to 06:00, with no flux."""
    import run_truth

    monkeypatch.setattr(cfg, 'DATA', str(tmp_path))
    monkeypatch.setattr(cfg, 'PSI_INI', -20.0)            # dry soil: strong gradients after the rain
    monkeypatch.setattr(cfg, 'DTMAX', 300.0)
    monkeypatch.chdir(tmp_path)

    def night(lift, name, build=agro.build):
        values = dict(agro.TRUTH, lift=lift)
        t = run_truth.run_cathy('single', 2, 3, list(values.values()), name,
                                build=lambda simu, f, d, h, z: build(simu, f, d, h, dict(zip(agro.TRUTH, z))))
        grid = line_model.Grid({'mesh3d_nodes': t['nodes'], 'mesh_tetra': t['tetra'], 'nnod': t['nnod']})
        d = grid.depth
        dz = np.r_[d[1] / 2, (d[2:] - d[:-2]) / 2, (d[-1] - d[-2]) / 2]
        width = np.full(len(grid.x), cfg.DX) * np.r_[0.5, np.ones(len(grid.x) - 2), 0.5]
        water = [cfg.POROSITY * grid.section(t['sw'][k]) * dz[:, None] * width * 1000 for k in (7, 10)]
        return grid, water[1] - water[0], t['psi']

    def standard(simu, forcing, days, step_h, values):    # CATHY without the add-on
        feddes = line_model.feddes_rows([values['crop'], values['crop'], values['tree']])
        return line_model.build(simu, forcing, days, step_h, plants=(agro.plant_map(), feddes, agro.surface_flux))

    _, _, psi_standard = night(0.0, 'standard', standard)
    grid, still, psi_zero = night(0.0, 'zero')
    _, lifted, _ = night(20.0, 'lifted')
    assert np.allclose(psi_zero, psi_standard)            # no conductance: the standard CATHY
    moved = np.abs(lifted - still).sum() / 2
    assert moved > 1.0                                    # litres per metre of line width
    assert abs(lifted.sum() - still.sum()) < 0.02 * moved
    reach = agro.tree_distance(grid.x) < agro.TREE_REACH
    assert np.abs((lifted - still)[:, ~reach]).sum() < 0.02 * moved      # only where tree roots grow
    columns = (lifted - still).sum(0)
    assert np.abs(columns).max() > 1e-3 * moved           # some water goes from one column to another


@needs_cathy
@pytest.mark.parametrize('method', ['enkf', 'esmda'])
def test_agroforestry_members_with_the_true_parameters_reproduce_the_truth(method, agro, tmp_path, monkeypatch):
    """Tree depth, crop depth and conductance reach the CATHY files of the members (strong lift, dry soil)."""
    import run_da

    monkeypatch.setattr(cfg, 'DATA', str(tmp_path))
    monkeypatch.setattr(cfg, 'PSI_INI', -20.0)
    monkeypatch.setattr(cfg, 'PRIOR_PSI', (-20.0, 1e-6))
    monkeypatch.setattr(agro, 'TRUTH', dict(agro.TRUTH, lift=20.0))
    monkeypatch.setattr(agro, 'BOUNDS', dict(agro.BOUNDS, lift=(0.0, 100.0)))
    monkeypatch.setattr(agro, 'PRIOR', {k: (v, 1e-6) for k, v in agro.TRUTH.items()})
    monkeypatch.setattr(run_da, 'add_noise', lambda r, *options: r)
    monkeypatch.chdir(tmp_path)
    seen = spy_on_predictions(method, monkeypatch)
    a = agro.parse(['-method', method, '-days', '2', '-nens', '3', '-iter', '1'])
    agro.run(a)
    _, _, _, times, rhoa = agro.twin(True, a.surveys, a.forcing, a.days, a.stepH)
    pred = np.array(seen) if method == 'enkf' else seen[0].reshape(len(times), -1, 3)
    assert pred.shape == (2, rhoa.shape[1], 3)
    assert np.abs(pred / rhoa[:, :, None] - 1).max() < 0.01
    without = agro.twin(False, a.surveys, a.forcing, a.days, a.stepH)[-1]
    assert np.abs(without / rhoa - 1).max() > 0.03        # the test sees the lift
