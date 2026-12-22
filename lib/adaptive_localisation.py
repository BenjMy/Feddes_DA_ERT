"""Joint stochastic EnKF with adaptive (correlation-based) localisation of the parameter update.

The parameters are updated directly from the ERT data, together with the states (augmented / joint
EnKF), instead of through pyCATHY's ``enkf_dual_analysis`` second step (which assimilates the updated
states as ~1700 iid "observations").

Adaptive localisation (Luo & Bhakta 2020, "Correlation-based adaptive localization for ensemble-based
history matching"): with N members, a sample correlation is pure noise up to about 1/sqrt(N). For every
parameter i and datum j the cross-covariance C_pd[i, j] is kept only when |rho(p_i, d_j)| >= c / sqrt(N)
(hard threshold, c = ``loc_c``); the states use the plain (untapered) update. c = 0 gives the plain joint
stochastic EnKF (the control).

Registered in pyCATHY's analysis registry as ``enkf_adaptive_loc``; the threshold factor is the
module-level ``LOC_C`` (set by ``register(c)``), so the pyCATHY config classes stay untouched.
"""
import numpy as np

FILTER_NAME = "enkf_adaptive_loc"
LOC_C = 1.0          # threshold factor c (threshold = c / sqrt(N)); set by register()
UPDATE_STATES = True  # False: parameters-only update, the states keep their forecast; set by register()
LAST_MASK_FRACTION = []   # fraction of parameter-datum pairs kept, one entry per analysis (diagnostic)


def correlation_mask(param, predict_obs, c):
    """(n_param, n_obs) boolean mask: |corr(param_i, d_j)| >= c / sqrt(N). c <= 0: everything kept."""
    param = np.asarray(param, float)
    predict_obs = np.asarray(predict_obs, float)
    N = param.shape[1]
    if c <= 0:
        return np.ones((param.shape[0], predict_obs.shape[0]), dtype=bool)
    Ap = param - param.mean(1, keepdims=True)
    B = predict_obs - predict_obs.mean(1, keepdims=True)
    sp = np.sqrt((Ap ** 2).sum(1))[:, None]
    sd = np.sqrt((B ** 2).sum(1))[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = (Ap @ B.T) / (sp * sd)
    rho = np.nan_to_num(rho, nan=0.0)
    return np.abs(rho) >= c / np.sqrt(N)


def enkf_adaptive_loc(data, data_cov, state, param, predict_obs, c=LOC_C, inflate_states=1.0,
                      inflate_params=1.0, perturb_obs=True, perturb_obs_center=False, update_states=True):
    """Joint stochastic EnKF; parameter cross-covariance masked by `correlation_mask`.

    state (n_state, N), param (n_param, N), predict_obs (n_obs, N), data (n_obs,), data_cov (n_obs, n_obs)
    or its diagonal. Returns pyCATHY's enkf list: [*diagnostics, analysis, analysis_param (n_param, N)].
    """
    from pyCATHY.DA.enkf import _sample_obs_noise

    N = state.shape[1]
    R = np.asarray(data_cov, float)
    if R.ndim == 1:
        R = np.diag(R)
    A = state - state.mean(1, keepdims=True)
    Ap = param - param.mean(1, keepdims=True)
    B = predict_obs - predict_obs.mean(1, keepdims=True)
    innov = np.asarray(data, float).reshape(-1, 1) - predict_obs
    if perturb_obs:
        innov = innov + _sample_obs_noise(data_cov, N, perturb_obs_center)
    Poo = B @ B.T / (N - 1)
    w = np.linalg.solve(Poo + R, innov)
    # update_states=False: parameters-only EnKF, the states are not touched (forecast kept)
    analysis = state + (A @ B.T / (N - 1)) @ w if update_states else np.array(state, float, copy=True)
    mask = correlation_mask(param, predict_obs, c)
    LAST_MASK_FRACTION.append(float(mask.mean()) if mask.size else 1.0)
    analysis_param = param + ((Ap @ B.T / (N - 1)) * mask) @ w
    if inflate_states != 1.0 and update_states:
        m = analysis.mean(1, keepdims=True)
        analysis = m + inflate_states * (analysis - m)
    if inflate_params != 1.0:
        m = analysis_param.mean(1, keepdims=True)
        analysis_param = m + inflate_params * (analysis_param - m)
    aug = np.vstack([state, param])
    return [aug, aug.mean(1, keepdims=True), aug - aug.mean(1, keepdims=True), innov,
            predict_obs.mean(1, keepdims=True), B, Poo + R, w, A, analysis, analysis_param]


def _adapter(data, data_cov, param, state, prediction, config):
    from pyCATHY.DA.analysis import _from_enkf

    p = np.asarray(param, float)
    r = enkf_adaptive_loc(data, data_cov, state, p, prediction, c=LOC_C,
                          inflate_states=config.inflation_states, inflate_params=config.inflation_params,
                          perturb_obs=config.perturb_obs, perturb_obs_center=config.perturb_obs_center,
                          update_states=UPDATE_STATES)
    return _from_enkf(r, transpose_param=True)


def register(c=1.0, update_states=True):
    """Add the filter to pyCATHY's analysis registry (idempotent); sets the threshold factor c and
    whether the states are updated (False: parameters only)."""
    global LOC_C, UPDATE_STATES
    LOC_C = float(c)
    UPDATE_STATES = bool(update_states)
    from pyCATHY.DA import analysis as A

    A.ANALYSES[FILTER_NAME] = _adapter
    A.INFLATION_CONVENTION[FILTER_NAME] = "std factor on the analysis (std x a), states and parameters apart"
    for nm in ("_STOCHASTIC_ENKF", "_PERTURBS_OBS"):
        t = getattr(A, nm)
        if FILTER_NAME not in t:
            setattr(A, nm, tuple(t) + (FILTER_NAME,))
    return FILTER_NAME
