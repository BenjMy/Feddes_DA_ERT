"""Cap on the analysed pressure heads (lib/state_cap.py)."""
import numpy as np
import pytest

pytest.importorskip("pyCATHY")
import state_cap  # noqa: E402


def test_cap_heads():
    psi = np.array([[-1.0, 0.5], [4.2, -0.02]])
    out, n = state_cap.cap_heads(psi, -0.01)
    assert n == 2 and out.max() == -0.01 and out[0, 0] == -1.0 and out[1, 1] == -0.02
    assert psi[1, 0] == 4.2   # input untouched


def test_install_wraps_the_registry_once():
    from pyCATHY.DA import analysis as A
    from pyCATHY.DA.analysis import AnalysisResult

    saved = dict(A.ANALYSES)
    try:
        A.ANALYSES["_toy"] = lambda *a, **k: AnalysisResult(analysis=np.array([[1.0, -2.0]]),
                                                            analysis_param=np.zeros((2, 0)))
        state_cap.install(-0.01, names=["_toy"])
        state_cap.install(-0.01, names=["_toy"])          # idempotent
        res = A.ANALYSES["_toy"]()
        assert res.analysis.tolist() == [[-0.01, -2.0]]
    finally:
        A.ANALYSES.clear(); A.ANALYSES.update(saved)
