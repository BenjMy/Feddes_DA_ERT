"""The DA run script talks to the current pyCATHY API (no CATHY run)."""
import ast
import inspect
import os

import numpy as np
import pytest

pytest.importorskip("pyCATHY")

from pyCATHY.DA.analysis import DAConfig, _LEGACY_DA_KEYS  # noqa: E402
from pyCATHY.DA.cathy_DA import DA  # noqa: E402
from pyCATHY.DA.observations import make_data_cov  # noqa: E402

from conftest import LIB  # noqa: E402

run = pytest.importorskip("run_rhizo_withDA_paper")

# keywords of run_DA_sequential that are CATHY processor parameters (go to update_parm)
CATHY_PROCESSOR_KEYS = {"TRAFLAG", "DTMIN", "DELTAT"}


def _run_da_call():
    tree = ast.parse(open(os.path.join(LIB, "run_rhizo_withDA_paper.py")).read())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "run_DA_sequential"]
    assert len(calls) == 1
    return calls[0]


def test_run_DA_sequential_keywords_are_current():
    call = _run_da_call()
    kws = {k.arg for k in call.keywords}
    impl = set(inspect.signature(DA._run_DA_sequential_impl).parameters) - {"self", "kwargs"}
    assert "config" in kws
    assert not kws & set(_LEGACY_DA_KEYS), "DA options must go through config=DAConfig(...)"
    assert kws - impl <= CATHY_PROCESSOR_KEYS, kws - impl - CATHY_PROCESSOR_KEYS


def test_default_args_parse():
    args = run.get_cmd([])
    assert args.DAtype == "enkf_dual_analysis"


def test_da_config_from_args():
    args = run.get_cmd(["-damping", "1.2"])
    cfg = run.build_da_config(args)
    assert isinstance(cfg, DAConfig)
    assert cfg.inflation == 1.2
    assert cfg.threshold_rejected == 80
    # new pyCATHY defaults are kept
    assert cfg.mask_bad_ert == DAConfig().mask_bad_ert
    assert cfg.use_log_transformed_obs == DAConfig().use_log_transformed_obs


def _ert_obs(data_err, n=4):
    import pandas as pd

    rhoa = pd.DataFrame({"rhoa": np.linspace(10, 40, n)})
    entry = {"data_type": "ERT", "data": rhoa, "data_err": data_err, "data_format": "pygimli"}
    return {0.0: {"ERT": dict(entry)}, 3600.0: {"ERT": dict(entry)}}


class _Stub:
    stacked_data_cov = None


def test_data_err_keeps_variance_meaning():
    """-dataErr 100 gave R = diag(100) with the old pyCATHY: it still does."""
    stub = _Stub()
    _, _, cov = make_data_cov(stub, _ert_obs(run.obs_data_err(100)), diagonal=True)
    assert len(cov) == 2
    np.testing.assert_allclose(cov[0], 100.0)
    assert stub.stacked_data_cov is cov


def test_open_loop_has_huge_error():
    stub = _Stub()
    _, _, cov = make_data_cov(stub, _ert_obs(run.obs_data_err(100, open_loop=True)), diagonal=True)
    assert np.all(np.isfinite(cov[0])) and np.all(cov[0] > 1e100)


def test_times_are_written_as_plain_numbers():
    import rhizo_tools

    t = np.arange(0, 3 * 3600, 3600)
    assert str(rhizo_tools.as_python_numbers(t[-1])) == "7200"
    assert [str(v) for v in rhizo_tools.as_python_numbers(t)] == ["0", "3600", "7200"]
    assert str(rhizo_tools.as_python_numbers(np.float64(0.5))) == "0.5"


def test_expand_update_names():
    import rhizo_tools

    pert = [{"type_parm": k} for k in ("ic", "ZROOT0", "ZROOT1", "PCREF0", "PZ")]
    out = rhizo_tools.expand_update_names(["St. var.", "ZROOT", "PCREF", "PZ"], pert)
    assert out == ["St. var.", "ZROOT0", "ZROOT1", "PCREF0", "PZ"]
    # unknown names are kept, for pyCATHY's check to report them
    assert rhizo_tools.expand_update_names(["Ks"], pert) == ["Ks"]
    # a name with other digits is not a match (ZROOT -> not ZROOTX, PCREF -> not PCREF0b)
    assert rhizo_tools.expand_update_names(["ZROOT"], [{"type_parm": "ZROOTX"}]) == ["ZROOT"]


def test_perturbate_scenario_maps_and_checks(monkeypatch):
    import rhizo_tools
    from pyCATHY.DA import perturbate
    from pyCATHY.DA.scenario import ScenarioError
    from rhizo_scenarii.DA_scenarii_paper import load_scenario

    seen = {}

    def fake_perturbate(simu, scenario, nens, **kw):
        seen["update"] = scenario["listUpdateParm"]
        return [{"type_parm": k} for k in ("ic", "ZROOT0", "PCREF0")]

    monkeypatch.setattr(perturbate, "perturbate", fake_perturbate)
    scenario = load_scenario("test")["uniroot_ic_PCREF_ZROOT_noise5"]
    _, upd = rhizo_tools.perturbate_scenario(None, scenario, 2)
    assert upd == ["St. var.", "ZROOT0", "PCREF0"]
    assert seen["update"] == ["St. var."]
    assert scenario["listUpdateParm"] == ["St. var.", "ZROOT", "PCREF"]  # scenario not modified

    with pytest.raises(ScenarioError):
        rhizo_tools.perturbate_scenario(None, {**scenario, "listUpdateParm": ["St. var.", "Ks"]}, 2)


def test_run_script_uses_mapped_names():
    src = open(os.path.join(LIB, "run_rhizo_withDA_paper.py")).read()
    assert "rhizo_tools.perturbate_scenario(" in src
    call = _run_da_call()
    kw = {k.arg: k.value for k in call.keywords}
    assert isinstance(kw["list_parm2update"], ast.Name) and kw["list_parm2update"].id == "list_parm2update"


def test_feddes_table_is_a_dataframe_updatable_by_position():
    import pandas as pd
    import rhizo_tools
    from pyCATHY.DA.param_tables import _set_feddes_value

    fp = {"PCANA": [0.0], "PCREF": [-4.0], "PCWLT": -80, "ZROOT": [0.4, 0.2], "PZ": [1.0], "OMGC": [1.0]}
    table = rhizo_tools.feddes_table(fp)
    assert isinstance(table, pd.DataFrame)
    assert list(table.index) == [1, 2] and table.index.name == "Veg nb"
    assert table["PCWLT"].tolist() == [-80, -80]
    _set_feddes_value(table, "ZROOT", 1, 0.3)
    assert table["ZROOT"].tolist() == [0.4, 0.3]


def test_next_project_id_skips_folders_missing_from_the_log(tmp_path):
    import rhizo_tools
    for d in ("48", "57", "58", "rhizo_models_paper"):
        (tmp_path / d).mkdir()
    assert rhizo_tools.next_project_id([10, 56], str(tmp_path)) == 59
    assert rhizo_tools.next_project_id([10, 70], str(tmp_path)) == 71
    assert rhizo_tools.next_project_id([], str(tmp_path / "none")) == 0


def test_backup_simulog_DA_retry_of_a_logged_run(tmp_path, monkeypatch):
    """A rerun with the same arguments reuses its line; the datetime column is text."""
    import argparse

    import pandas as pd
    import rhizo_tools

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    pd.DataFrame({"id": [3], "sc": [1], "datetime": ["2026-12-19 09:14:00"]}).to_csv("simuDAlog.csv")
    scenarii = {"s": {"ref_scenario": "model_uni_root_ArchiePert0", "listUpdateParm": ["St. var."]}}
    args = argparse.Namespace(sc=0, seed=3)
    _, first = rhizo_tools.backup_simulog_DA(args, scenarii, 0, path2prj=str(tmp_path / "data"))
    df = pd.read_csv("simuDAlog.csv", index_col=0)
    df["datetime"] = df["datetime"].astype("string")
    df.to_csv("simuDAlog.csv")
    _, again = rhizo_tools.backup_simulog_DA(args, scenarii, 0, path2prj=str(tmp_path / "data"))
    assert first == again == 4


def test_forward_noise_default_follows_the_filter():
    import ensemble_size_study as es
    import run_rhizo_withDA_paper as run

    for da, expected in (("enkf_dual_analysis", 5.0), ("enkf_Evensen2009", 0.0), ("pf", 0.0), ("esmda", 0.0)):
        assert run.default_fwd_noise(da) == expected
        assert run.get_cmd(["-DAtype", da]).fwdNoiseLevel == expected
        assert es.get_cmd(["--DAtype", da]).fwdNoiseLevel == expected
    assert run.get_cmd(["-fwdNoiseLevel", "2"]).fwdNoiseLevel == 2.0
    assert set(run.NO_FWD_NOISE_DA) == set(es.NO_FWD_NOISE_DA)


def test_relative_data_error_is_percent_of_each_datum():
    args = run.get_cmd(["-dataErrPct", "5"])
    err, unit = run.obs_error_setting(args)
    obs = _ert_obs(err)
    for t in obs:
        obs[t]["ERT"]["data_err_unit"] = unit
    _, _, cov = make_data_cov(_Stub(), obs, diagonal=True)
    np.testing.assert_allclose(np.sqrt(cov[0]), 0.05 * np.linspace(10, 40, 4))
    # open loop and the default stay absolute
    assert run.obs_error_setting(args, open_loop=True) == (run.OPEN_LOOP_DATA_ERR, None)
    assert run.obs_error_setting(run.get_cmd([])) == (10.0, None)


def test_ert_file_indices_follow_the_sampled_times():
    # survey t<i> of the reference = time i: with freq 6 the k-th update reads t<6k>
    assert run.ert_file_indices(72, 6) == [0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 71]
    assert run.ert_file_indices(72, 1) == list(range(72))
    assert run.ert_file_indices(13, 6) == [0, 6, 12]


def test_pf_options_reach_the_analysis_config():
    cfg = run.build_da_config(run.get_cmd(["-DAtype", "pf", "-pfLiuWest", "0.98", "-pfTemper", "0.4"]))
    assert cfg.analysis.pf_liu_west_a == 0.98 and cfg.analysis.pf_temper_neff_frac == 0.4
    assert run.build_da_config(run.get_cmd([])).analysis is None


def test_pf_tempering_must_leave_room_for_resampling():
    # tempering to N_eff >= 0.5 N with resampling at N_eff < 0.5 N: the PF never resamples
    with pytest.raises(ValueError):
        run.build_da_config(run.get_cmd(["-DAtype", "pf", "-pfTemper", "0.5"]))
    assert run.build_da_config(run.get_cmd(["-DAtype", "pf", "-pfTemper", "0.4"])).analysis.pf_temper_neff_frac == 0.4


def test_sequential_filters_drop_the_t0_survey():
    # pyCATHY's sequential loop pairs analysis k with list(dict_obs)[k] and never
    # analyses at t = 0: keeping the t = 0 survey lags every update by one survey
    times = [0.0, 3600.0, 7200.0, 10800.0]
    assert run.sequential_survey_indices([0, 2, 3], times) == [2, 3]
    assert run.sequential_survey_indices([1, 2], times) == [1, 2]
