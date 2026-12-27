"""results_io reads the old single-pickle backup and the new per-attribute one."""
import pickle

import numpy as np
import pandas as pd
import pytest

from results_io import (assimilation_times, ert_data_err, load_results,
                        read_legacy_pickle, states_to_df_DA)


def _dict_obs():
    rhoa = pd.DataFrame({"rhoa": [10.0, 20.0]})
    return {t: {"ERT": {"data_type": "ERT", "data": rhoa, "data_err": 10.0, "assimilation_times": t}}
            for t in (0.0, 3600.0)}


class FakeSimu:
    def __init__(self, tmp_path, backup=None):
        self.workdir = str(tmp_path)
        self.project_name = "prj"
        (tmp_path / "prj").mkdir(exist_ok=True)
        self._backup = backup or {}
        self.load_backup_calls = []

    def load_backup(self, filename="", prefer=(".pkl", ".parquet"), **kwargs):
        self.load_backup_calls.append(filename)
        return dict(self._backup)


def _write_legacy(path, df_DA):
    objs = [{"listUpdatedparm": ["St. var."]}, {"ZROOT0": {}}, df_DA, _dict_obs(), pd.DataFrame()]
    with open(path, "wb") as f:
        for o in objs:
            pickle.dump(o, f)


def test_legacy_single_pickle(tmp_path):
    pytest.importorskip("pyCATHY")  # dictObs_2pd
    df_DA = pd.DataFrame({"time": [0, 0], "Ensemble_nb": [0, 1]})
    simu = FakeSimu(tmp_path)
    _write_legacy(tmp_path / "prj" / "prj_df.pkl", df_DA)

    res = load_results(simu)
    assert simu.load_backup_calls == []
    assert res["meta_DA"]["listUpdatedparm"] == ["St. var."]
    pd.testing.assert_frame_equal(res["df_DA"], df_DA)
    assert "df_performance" in res and "ET_DA_xr" not in res
    assert assimilation_times(res) == [0.0, 3600.0]
    assert ert_data_err(res) == 10.0


def test_legacy_explicit_filename(tmp_path):
    path = tmp_path / "sol.pkl"
    _write_legacy(path, pd.DataFrame())
    assert set(read_legacy_pickle(path)) == {"meta_DA", "dict_parm_pert", "df_DA", "dict_obs", "df_performance"}


def _states(ncycle=2, nens=3, nnode=4):
    xr = pytest.importorskip("xarray")
    shape = (ncycle, nens, nnode)
    psi = np.arange(np.prod(shape), dtype=float).reshape(shape)
    ds = xr.Dataset(
        {"psi": (("cycle", "member", "node"), psi),
         "sw": (("cycle", "member", "node"), psi / 100),
         "analysis": (("cycle", "member", "node"), psi + 0.5)},
        coords=dict(cycle=np.arange(ncycle), member=np.arange(nens), node=np.arange(nnode) + 10),
    )
    rej = np.zeros((ncycle, nens), dtype=np.int8)
    rej[1, 2] = 1
    ds["rejected"] = (("cycle", "member"), rej)
    return ds


def test_new_layout_rebuilds_df_DA(tmp_path):
    states = _states()
    df_obs = pd.DataFrame(
        {"data_err": [10.0, 10.0]},
        index=pd.MultiIndex.from_tuples([("ERT", 0.0), ("ERT", 3600.0)],
                                        names=["sensorNameidx", "assimilation time"]),
    )
    simu = FakeSimu(tmp_path, {"states": states, "df_obs": df_obs, "df_Archie": pd.DataFrame()})
    res = load_results(simu)

    assert simu.load_backup_calls == [str(tmp_path / "prj" / "prj")]
    df = res["df_DA"]
    assert len(df) == 2 * 3 * 4
    row = df[(df.time == 1) & (df.Ensemble_nb == 2) & (df.idnode == 13)].iloc[0]
    assert row.psi_bef_update == states["psi"].values[1, 2, 3]
    assert row.analysis == states["analysis"].values[1, 2, 3]
    assert row.rejected == 1
    assert df[(df.time == 0)].rejected.sum() == 0
    assert assimilation_times(res) == [0.0, 3600.0]
    assert ert_data_err(res) == 10.0
    assert "Archie" in res


def test_new_layout_with_old_filename(tmp_path):
    simu = FakeSimu(tmp_path, {"states": _states()})
    load_results(simu, str(tmp_path / "sol" / "sol.pkl"))
    assert simu.load_backup_calls == [str(tmp_path / "sol" / "sol")]


def test_states_to_df_DA_columns():
    df = states_to_df_DA(_states())
    assert list(df.columns[:7]) == ["time", "Ensemble_nb", "psi_bef_update", "sw_bef_update_",
                                    "analysis", "OL", "rejected"]
