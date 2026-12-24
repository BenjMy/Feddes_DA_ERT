"""Localisation of the root-depth update, for the EnKF and for ES-MDA.

- 'covariance': a parameter-datum covariance is kept only where the sample correlation is larger than
  c / sqrt(ensemble size) (Luo and Bhakta, 2020); recomputed at every update.
- 'exclusion': each plant is updated only with the quadrupoles centred over it, as a separate analysis.

The EnKF version is lib/adaptive_localisation.py. pyCATHY's ES-MDA only takes a fixed taper, so its update
function is wrapped here to apply the same two rules.
"""
import os
import sys

import numpy as np

import config as cfg

sys.path.insert(0, os.path.join(os.path.dirname(cfg.HERE), 'lib'))
import adaptive_localisation as adaptive  # noqa: E402

KINDS = ('none', 'covariance', 'exclusion')


def plant_data_mask(centres, names):
    """(n_param, n_quad) mask: ZROOT1 to ZROOT5 see the quadrupoles centred over plants 1 to 5; any other all."""
    centres = np.asarray(centres)
    rows = []
    for name in names:
        if name.startswith('ZROOT') and int(name[5:]) >= 1:
            rows.append(np.abs(centres - cfg.PLANT_X[int(name[5:]) - 1]) <= cfg.PLANT_WIDTH / 2)
        else:
            rows.append(np.ones(centres.size, bool))
    return np.array(rows)


def localised_update(update, c=0.0, mask=None):
    """Wrap pyCATHY's `esmda_update`: correlation threshold c (0 = off) and fixed data mask (None = off)."""
    def wrapped(param, predicted, data, data_cov, alpha, rng=None, localisation=None, inflation=1.0):
        param, data = np.asarray(param, float), np.asarray(data, float)
        taper = adaptive.correlation_mask(param, predicted, c).astype(float)
        if mask is None:
            return update(param, predicted, data, data_cov, alpha, rng=rng, localisation=taper, inflation=inflation)
        if mask.shape != taper.shape:
            raise ValueError(f'data mask {mask.shape} does not match (parameters, data) {taper.shape}')
        out = param.copy()
        for row in np.unique(mask, axis=0):               # one analysis per group of parameters with the same data
            who = np.flatnonzero((mask == row).all(1))
            cov = data_cov[row] if data_cov.ndim == 1 else data_cov[np.ix_(row, row)]
            out[who] = update(param[who], predicted[row], data[row], cov, alpha, rng=rng,
                              localisation=taper[np.ix_(who, row)], inflation=inflation)
        return out
    return wrapped
