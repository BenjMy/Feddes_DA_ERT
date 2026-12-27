"""The checks of smoke_test_da.py on fake results (the run itself needs CATHY)."""
import numpy as np
import pandas as pd

import smoke_test_da as smoke

SCENARIO = {"listUpdateParm": ["St. var.", "ZROOT", "PCREF"], "ref_scenario": "x"}


def _results(nens=2, ncycles=3, moved=True):
    rows = [dict(time=t, Ensemble_nb=m, psi_bef_update=-5.0, sw_bef_update_=0.5, analysis=-5.0,
                 OL=0, rejected=0, idnode=n)
            for t in range(ncycles) for m in range(nens) for n in range(4)]
    ini = np.array([0.4, 0.45])
    last = ini + (0.05 if moved else 0.0)
    dpp = {k: {"ini_perturbation": ini, "update_nb1": ini, "update_nb2": last}
           for k in ("ZROOT0", "PCREF0", "ic")}
    perf = pd.DataFrame({"time": [0, 1], "RMSEERT": [1.0, 0.5], "OL": [False, False]})
    return {"df_DA": pd.DataFrame(rows), "dict_parm_pert": dpp, "df_performance": perf}


def test_good_da_run_passes():
    report = smoke.check_results(_results(), SCENARIO, nens=2, open_loop=False, report=smoke.Report())
    assert report.ok, [i for i in report.items if not i["ok"]]


def test_da_run_with_frozen_parameters_fails():
    report = smoke.check_results(_results(moved=False), SCENARIO, 2, False, smoke.Report())
    failed = [i["check"] for i in report.items if not i["ok"]]
    assert failed == ["ZROOT0 moved by the analysis", "PCREF0 moved by the analysis"]


def test_open_loop_expects_frozen_parameters():
    assert smoke.check_results(_results(moved=False), SCENARIO, 2, True, smoke.Report()).ok
    assert not smoke.check_results(_results(moved=True), SCENARIO, 2, True, smoke.Report()).ok


def test_wrong_ensemble_size_and_missing_performance_fail():
    res = _results()
    del res["df_performance"]
    report = smoke.check_results(res, SCENARIO, nens=4, open_loop=False, report=smoke.Report())
    failed = {i["check"] for i in report.items if not i["ok"]}
    assert failed == {"ensemble size", "df_performance with RMSEERT"}


def test_parm_keys_and_update_order():
    dpp = {"ZROOT0": {}, "ZROOT1": {}, "ZROOTX": {}, "PCREF0": {}}
    assert smoke.parm_keys(dpp, "ZROOT") == ["ZROOT0", "ZROOT1"]
    entry = {"update_nb10": [3], "update_nb2": [2], "ini_perturbation": [0], "update_nb1": [1]}
    assert [u[0] for u in smoke.update_entries(entry)] == [1, 2, 3]


def test_cli_defaults():
    args = smoke.get_cmd([])
    assert (args.study, args.sc, args.nens, args.open_loop) == ("test", 1, 2, False)


def _log(tmp_path):
    log = pd.DataFrame([
        dict(study="test", sc=1, nens=2, freq=6, openLoop=0, DAtype="enkf_dual_analysis", dataErr=100.0,
             parallel=1, damping=1.0, datetime="2026-12-18 20:00", id=48),
        dict(study="test", sc=1, nens=2, freq=6, openLoop=1, DAtype="enkf_dual_analysis", dataErr=100.0,
             parallel=1, damping=1.0, datetime="2026-12-18 20:01", id=49),
    ])
    path = tmp_path / "simuDAlog.csv"
    log.to_csv(path)
    return str(path)


def test_matching_project_id(tmp_path):
    log = _log(tmp_path)
    args = smoke.get_cmd([])
    assert smoke.matching_project_id(args, False, log) == "48"
    assert smoke.matching_project_id(args, True, log) == "49"
    assert smoke.matching_project_id(smoke.get_cmd(["--nens", "4"]), False, log) is None


def test_move_stale_project(tmp_path):
    (tmp_path / "48" / "input").mkdir(parents=True)
    (tmp_path / "48" / "input" / "parm").write_text("old")
    dst = smoke.move_stale_project("48", str(tmp_path), stamp="T")
    assert not (tmp_path / "48").exists()
    assert (tmp_path / "_stale_T" / "48" / "input" / "parm").read_text() == "old"
    assert dst.endswith("48")
    assert smoke.move_stale_project("50", str(tmp_path)) is None
    assert smoke.move_stale_project(None, str(tmp_path)) is None
