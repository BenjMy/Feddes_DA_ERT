"""Joint stochastic EnKF with correlation-based adaptive localisation (lib/adaptive_localisation.py)."""
import numpy as np
import pytest

pytest.importorskip("pyCATHY")
import adaptive_localisation as al  # noqa: E402


def _toy(N=32, n_obs=200, seed=0):
    rng = np.random.default_rng(seed)
    p_inf = rng.normal(0, 1, N)               # informative parameter: drives every datum
    p_null = rng.normal(0, 1, N)              # parameter with no effect on the data
    state = rng.normal(0, 1, (5, N))
    G = rng.normal(1, 0.1, n_obs)
    pred = np.outer(G, p_inf) + 0.05 * rng.normal(size=(n_obs, N))
    data = G * 1.5                              # truth p_inf = 1.5
    R = np.full(n_obs, 0.05 ** 2)
    return data, R, state, np.vstack([p_inf, p_null]), pred


def test_mask_threshold():
    _, _, _, param, pred = _toy()
    m = al.correlation_mask(param, pred, 1.0)
    assert m[0].mean() > 0.95                  # informative parameter: correlations ~1, all kept
    assert m[1].mean() < 0.5                   # null parameter: only noise-level correlations survive
    assert al.correlation_mask(param, pred, 0).all()


def test_localisation_protects_a_null_parameter():
    data, R, state, param, pred = _toy()
    np.random.seed(1)
    plain = al.enkf_adaptive_loc(data, R, state, param, pred, c=0)[-1]
    np.random.seed(1)
    loc = al.enkf_adaptive_loc(data, R, state, param, pred, c=2)[-1]
    # informative parameter moves to the truth with and without localisation
    assert abs(plain[0].mean() - 1.5) < 0.2 and abs(loc[0].mean() - 1.5) < 0.2
    # the null parameter: plain joint EnKF shifts/collapses it from spurious correlations, localisation much less
    shift_plain = abs(plain[1].mean() - param[1].mean()) + abs(1 - plain[1].std() / param[1].std())
    shift_loc = abs(loc[1].mean() - param[1].mean()) + abs(1 - loc[1].std() / param[1].std())
    assert shift_loc < shift_plain


def test_register_adds_the_filter():
    from pyCATHY.DA import analysis as A

    name = al.register(1.5)
    assert name in A.ANALYSES and name in A._PERTURBS_OBS and al.LOC_C == 1.5
    al.register(1.5)                           # idempotent
    assert list(A._PERTURBS_OBS).count(name) == 1


def test_parameters_only_update_keeps_the_states():
    data, R, state, param, pred = _toy()
    np.random.seed(1)
    out = al.enkf_adaptive_loc(data, R, state, param, pred, c=0, update_states=False)
    np.testing.assert_array_equal(out[-2], state)          # states = forecast
    assert abs(out[-1][0].mean() - 1.5) < 0.2               # parameters still updated
    np.random.seed(1)
    joint = al.enkf_adaptive_loc(data, R, state, param, pred, c=0)
    np.testing.assert_allclose(out[-1], joint[-1])          # same parameter update as the joint filter
    al.register(1.0, update_states=False)
    assert al.UPDATE_STATES is False
    al.register(1.0)
    assert al.UPDATE_STATES is True
