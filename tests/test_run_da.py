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
