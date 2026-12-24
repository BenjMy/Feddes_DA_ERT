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


def test_linear_sd():
    from run_sensitivity import linear_sd

    assert linear_sd(np.array([[2.0, 0], [0, 4.0]]), 0.1) == pytest.approx([0.05, 0.025])


@needs_cathy
@pytest.mark.parametrize('method', ['enkf', 'esmda'])
def test_members_with_the_true_parameters_reproduce_the_truth(method, tmp_path, monkeypatch):
    """No spread around the true values and no noise: the predicted data must equal the surveys.

    Fails if a survey is compared with the state of another time (the 6 h lag of the rhizotron EnKF runs), or
    if the water state is not carried from one forcing window to the next before the first survey.
    """
    import run_da
    import run_truth
    from pyCATHY.DA import cathy_DA, esmda

    monkeypatch.setattr(cfg, 'DATA', str(tmp_path))
    monkeypatch.setattr(run_da, 'add_noise', lambda r, *options: r)
    prior = run_da.scenario()
    i = prior['per_name'].index('ZROOT')
    prior['per_nom'][i] = prior['per_mean'][i] = line_model.zroot_per_class(cfg.ZROOT_TRUE)
    prior['per_sigma'] = [1e-6, [0.0] * cfg.N_BARE + [1e-6] * cfg.N_PLANTS]
    monkeypatch.setattr(run_da, 'scenario', lambda: prior)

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

    monkeypatch.chdir(tmp_path)
    a = run_da.parse(['-method', method, '-days', '2', '-stepH', '6', '-freqH', '24', '-nens', '3', '-iter', '1'])
    run_da.run(a)
    _, _, _, times, rhoa = run_truth.twin(a.forcing, a.days, a.stepH, a.freqH)
    pred = np.array(seen) if method == 'enkf' else seen[0].reshape(len(times), -1, 3)
    assert pred.shape == (2, rhoa.shape[1], 3)
    # 1 %: small next to the 5 % data error; one survey later or earlier differs by more than 10 %
    assert np.abs(pred / rhoa[:, :, None] - 1).max() < 0.01
    assert np.abs(rhoa[1] / rhoa[0] - 1).max() > 0.10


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
