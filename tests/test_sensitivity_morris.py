"""sensitivity_morris: problem, samples, inputs, misfit and Morris analysis (no CATHY run)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("SALib")

import sensitivity_morris as sm  # noqa: E402
from rhizo_scenarii.DA_scenarii_paper import load_scenario  # noqa: E402

SCEN = load_scenario("sensitivity")["uniroot_ic_ALL_FEDDES_noise5"]


def test_problem_from_scenario():
    pb = sm.build_problem(SCEN)
    assert pb["names"] == ["ic", "ZROOT", "PCREF", "PZ", "OMGC", "PCWLT"]
    b = dict(zip(pb["names"], pb["bounds"]))
    # nominal +/- 2 sd ...
    assert b["ic"] == pytest.approx([-5 - 2 * 1.75, -5 + 2 * 1.75])
    # ... clipped to per_bounds (ZROOT in [1e-4, 0.45], PZ / OMGC in [0, 1], PCWLT in [-180, -5])
    assert b["ZROOT"] == pytest.approx([0.4 - 0.1, 0.45])
    assert 0 <= b["OMGC"][0] < b["OMGC"][1] <= 1
    assert all(lo < hi for lo, hi in pb["bounds"])


def test_problem_subset_and_errors():
    assert sm.build_problem(SCEN, ["ZROOT", "PCREF"])["num_vars"] == 2
    with pytest.raises(ValueError):
        sm.build_problem(SCEN, ["Ks"])
    bad = {**SCEN, "per_bounds": [None, {"min": 0.9, "max": 1.0}, None, None, None, None]}
    with pytest.raises(ValueError):
        sm.build_problem(bad, ["ZROOT"])


def test_samples_within_bounds_and_reproducible():
    pb = sm.build_problem(SCEN)
    s1, s2 = sm.sample(pb, 4, 6, seed=3), sm.sample(pb, 4, 6, seed=3)
    assert s1.shape == (4 * (pb["num_vars"] + 1), pb["num_vars"])
    np.testing.assert_array_equal(s1, s2)
    lo, hi = np.array(pb["bounds"]).T
    assert ((s1 >= lo - 1e-12) & (s1 <= hi + 1e-12)).all()


def test_sample_inputs_apply_ic_and_feddes():
    sol = {"PCANA": [0.0], "PCREF": [-4.0], "PCWLT": [-80.0], "ZROOT": [0.001, 0.4], "PZ": [1.0], "OMGC": [1.0]}
    feddes, ic = sm.sample_inputs(["ic", "ZROOT", "PCREF"], [-6.0, 0.3, -5.0], sol)
    assert ic == -6.0
    assert feddes["ZROOT"] == [0.3, 0.3] and feddes["PCREF"] == [-5.0] and feddes["PCWLT"] == [-80.0]
    with pytest.raises(ValueError):
        sm.sample_inputs(["Ks"], [1.0], sol)


def test_weighted_misfit():
    obs = np.array([[0.3, 0.4], [0.5, np.nan]])
    assert sm.weighted_misfit(obs, obs, 0.025) == 0
    sim = obs * 1.025
    assert sm.weighted_misfit(sim, obs, 0.025) == pytest.approx(np.sqrt(3))
    assert np.isnan(sm.weighted_misfit([np.nan], [1.0], 0.1))


def test_morris_ranks_a_toy_model():
    """y = 10 a + b^2 + 0 c: a first, c last with mu* ~ 0."""
    pb = {"num_vars": 3, "names": ["a", "b", "c"], "bounds": [[0, 1], [0, 1], [0, 1]], "groups": None}
    x = sm.sample(pb, 20, 6, seed=1)
    y = 10 * x[:, 0] + x[:, 1] ** 2
    si = sm.analyze(pb, x, y, 6)
    assert list(si.index) == ["a", "b", "c"]
    assert si.loc["a", "mu_star"] == pytest.approx(10, rel=1e-6) and si.loc["c", "mu_star"] == pytest.approx(0)
    with pytest.raises(ValueError):
        sm.analyze(pb, x, np.r_[y[:-1], np.nan], 6)


def test_resume_marker(tmp_path):
    p = tmp_path / "sample1"
    (p / "output").mkdir(parents=True)
    assert not sm.is_done(str(p))
    (p / "output" / "sw").write_text("x")
    assert not sm.is_done(str(p))          # an output without DONE can be a killed run
    (p / "DONE").write_text("")
    assert sm.is_done(str(p))


def test_dry_run(tmp_path, capsys):
    assert sm.main(["--dry-run", "--trajectories", "2", "--out", str(tmp_path)]) == 0
    assert "14 samples" in capsys.readouterr().out


def test_zroot_upper_bound_is_clipped_above_the_column_bottom():
    sc = {**SCEN, "per_bounds": None}
    pb = sm.build_problem(sc, ["ZROOT"], k_sd=10, zroot_max=0.45)
    assert pb["bounds"][0][1] == 0.45


def test_folder_of_another_design_is_refused(tmp_path):
    names = ["a", "b"]
    x = np.arange(6.0).reshape(3, 2)
    sm.check_same_design(str(tmp_path), x, names)  # empty folder: fine
    pd.DataFrame(x, columns=names).to_csv(tmp_path / "morris_samples.csv")
    sm.check_same_design(str(tmp_path), x, names)  # same design: fine
    with pytest.raises(ValueError):
        sm.check_same_design(str(tmp_path), x + 1, names)


def test_sample_gets_the_reference_mesh_vtk(tmp_path):
    ref = tmp_path / "model_ref"
    (ref / "vtk").mkdir(parents=True)
    (ref / "vtk" / "model_ref.vtk").write_text("mesh")
    sample = tmp_path / "samples" / "sample3"
    (sample / "vtk").mkdir(parents=True)
    dst = sm.link_mesh_vtk(str(sample), str(ref))
    assert open(dst).read() == "mesh" and dst.endswith("sample3/vtk/sample3.vtk")


def test_read_rhoa_copies_and_refuses_empty(tmp_path):
    class Fake:
        def load(self, path):
            return {"rhoa": [1.0, 2.0]} if "ok" in path else {"rhoa": []}

    assert sm.read_rhoa("ok.data", Fake()).tolist() == [1.0, 2.0]
    with pytest.raises(ValueError):
        sm.read_rhoa("empty.data", Fake())
