"""ensemble_size_study: grid, registry, scores and the choice of N (no CATHY run)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("da_diagnostics")

import ensemble_size_study as es  # noqa: E402


def test_grid_and_resume():
    grid = es.build_grid([32, 8], [1, 2], "per-N")
    assert [es.run_key(r) for r in grid] == ["N8_s1_DA", "N8_s2_DA", "N8_s1_OL", "N32_s1_DA", "N32_s2_DA", "N32_s1_OL"]
    assert len(es.build_grid([8], [1, 2], "all")) == 4
    assert len(es.build_grid([8], [1, 2], "none")) == 2
    reg = pd.DataFrame([dict(key="N8_s1_DA", status="ok"), dict(key="N8_s2_DA", status="failed (1)")])
    assert [es.run_key(r) for r in es.todo(grid, reg)][:2] == ["N8_s2_DA", "N8_s1_OL"]


def test_registry_open_loop_parsed_as_bool(tmp_path):
    p = tmp_path / "runs.csv"
    pd.DataFrame([dict(key="a", nens=8, seed=1, open_loop=False, id="12", status="ok"),
                  dict(key="b", nens=8, seed=1, open_loop=True, id="13", status="ok")]).to_csv(p, index=False)
    reg = es.load_registry(str(p))
    assert reg["open_loop"].tolist() == [False, True] and reg["id"].tolist() == ["12", "13"]


def test_estimate_hours():
    grid = es.build_grid([8, 16], [1], "none")
    assert es.estimate_hours(grid, minutes_per_member=6, workers=8) == pytest.approx((1 + 2) * 6 / 60)


def test_run_args_carry_seed_and_parallel():
    args = es.get_cmd(["--nens", "8"])
    a = es.run_args(args, dict(nens=8, seed=3, open_loop=True))
    assert a[a.index("-seed") + 1] == "3" and a[a.index("-parallel") + 1] == "1"
    assert a[a.index("-openLoop") + 1] == "1"


def test_project_id_from_log(tmp_path):
    args = es.get_cmd([])
    base = dict(study="test", sc=1, freq=6, DAtype="enkf_dual_analysis", dataErr=100.0, damping=1.0, parallel=1,
                dataErrPct=0.0, pfLiuWest=0.0, pfTemper=0.0, obsAlign=1)
    log = pd.DataFrame([dict(base, nens=8, openLoop=0, seed=1, datetime="2026-12-19 01:00", id=60),
                        dict(base, nens=8, openLoop=0, seed=2, datetime="2026-12-19 02:00", id=61)])
    log.to_csv(tmp_path / "log.csv")
    f = str(tmp_path / "log.csv")
    assert es.project_id(args, dict(nens=8, seed=2, open_loop=False), f) == "61"
    assert es.project_id(args, dict(nens=16, seed=2, open_loop=False), f) is None
    # lines from before -obsAlign (sequential filters lagged one survey) are never reused
    log.drop(columns=["obsAlign"]).to_csv(f)
    assert es.project_id(args, dict(nens=8, seed=2, open_loop=False), f) is None
    # lines without the Dec 2026 options (ERT survey index bug) are never reused
    log.drop(columns=["dataErrPct", "pfLiuWest", "pfTemper"]).to_csv(f)
    assert es.project_id(args, dict(nens=8, seed=2, open_loop=False), f) is None


def test_truth_alignment_by_time():
    truth = pd.DataFrame(np.arange(12.0).reshape(4, 3), index=[0.0, 3600.0, 7200.0, 10800.0])
    y = es.truth_on_cycles(truth, [3600.0, 10800.0])
    assert y.tolist() == [[3, 4, 5], [9, 10, 11]]
    assert np.isnan(es.truth_on_cycles(truth, [5000.0])).all()


def test_state_scores_calibrated_vs_collapsed():
    rng = np.random.default_rng(0)
    T, N, M = 40, 32, 50
    c = rng.normal(size=(T, 1, M))
    truth = (c + rng.normal(size=(T, 1, M)))[:, 0, :]                 # truth exchangeable with the members
    calibrated = c + rng.normal(size=(T, N, M))
    centre = calibrated.mean(axis=1, keepdims=True)
    collapsed = centre + 0.05 * (calibrated - centre)
    good = es.state_scores(calibrated, truth, N)
    bad = es.state_scores(collapsed, truth, N)
    assert abs(good["spread_skill"] - good["ss_target"]) < 0.15
    assert bad["spread_skill"] < 0.2 and bad["coverage"] < good["coverage"]


def test_truth_of_and_param_scores():
    sol = {"ZROOT": [0.001, 0.4], "PCREF": [-5.0]}
    assert es.truth_of("ZROOT1", sol) == 0.4 and es.truth_of("ZROOT0", sol) == 0.001
    assert es.truth_of("PCREF0", sol) == -5.0 and es.truth_of("PZ0", sol) is None
    dpp = {"PCREF0": {"ini_perturbation": np.array([-6.0, -4.0]), "update_nb1": [-5.5, -4.5],
                      "update_nb10": [-5.1, -4.9], "update_nb2": [-5.2, -4.8]}}
    ps = es.param_scores(dpp, sol, ["PCREF0", "ZROOT0"]).iloc[0]
    assert ps.post_mean == pytest.approx(-5.0)             # update_nb10 is the last one (numeric order)
    assert ps.abs_z == pytest.approx(0.0)
    assert ps.sd_ratio == pytest.approx(np.std([-5.1, -4.9], ddof=1) / np.std([-6, -4], ddof=1))


def _metrics(levels, seeds=(1, 2, 3), noise=0.002):
    """rmse_sw decreasing with N and flat from N = 32 on."""
    rng = np.random.default_rng(1)
    rows = []
    for n, level in levels.items():
        for s in seeds:
            rows.append(dict(nens=n, seed=s, open_loop=False, rmse_sw=level + noise * rng.normal(),
                             spread_skill_sw=np.sqrt(n / (n + 1)), ss_target=np.sqrt(n / (n + 1))))
    return pd.DataFrame(rows)


def test_choose_optimal_n_paired_seeds():
    m = _metrics({8: 0.05, 16: 0.03, 32: 0.0201, 64: 0.02})
    n_opt, table, rule = es.choose_optimal_n(m)
    assert n_opt == 32 and rule.startswith("paired")
    assert set(table.loc[table.verdict == "worse", "nens"]) == {8, 16}


def test_noisy_seeds_do_not_default_to_the_smallest_n():
    """Seed scatter as large as the N effect: inconclusive, but a mean 25 % above N64 rules N out."""
    m = _metrics({8: 0.0015, 16: 0.0015, 32: 0.00125, 64: 0.0012}, noise=0.0004)
    n_opt, table, _ = es.choose_optimal_n(m, tol=0.10)
    assert n_opt == 32
    row = table[(table.nens == 16) & (table.metric == "rmse_sw")].iloc[0]
    assert row.verdict == "inconclusive, mean beyond tol"


def test_choose_optimal_n_few_seeds_is_indicative():
    m = _metrics({8: 0.05, 16: 0.021, 32: 0.02}, seeds=(1,))
    n_opt, _, rule = es.choose_optimal_n(m, tol=0.10)
    assert n_opt == 16 and rule.startswith("indicative")


def test_open_loops_are_ignored_for_the_choice():
    m = _metrics({8: 0.05, 32: 0.02})
    m = pd.concat([m, pd.DataFrame([dict(nens=8, seed=1, open_loop=True, rmse_sw=0.001)])], ignore_index=True)
    assert es.choose_optimal_n(m)[0] == 32


def test_dry_run(tmp_path, capsys):
    assert es.main(["--dry-run", "--nens", "8", "16", "--seeds", "1", "2", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "6 runs in the grid, 6 to do" in out and "N16_s1_OL" in out


def test_results_exist(tmp_path):
    import ensemble_size_study as ess

    assert not ess.results_exist(None, data_dir=str(tmp_path))
    (tmp_path / "7").mkdir()
    assert not ess.results_exist(7, data_dir=str(tmp_path))      # project folder but no results
    (tmp_path / "7" / "7_run.json").write_text("{}")
    assert ess.results_exist(7, data_dir=str(tmp_path))
    (tmp_path / "8").mkdir()
    (tmp_path / "8" / "8_df.pkl").write_bytes(b"")
    assert ess.results_exist("8", data_dir=str(tmp_path))       # old layout
