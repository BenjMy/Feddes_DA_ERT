"""ERT errors that repeat from one survey to the next, taken into account in the EnKF and in ES-MDA.

A share p of the error variance s2 of a quadrupole is the same in every survey (run_da.py -persist). pyCATHY takes
the errors of all surveys as independent. Here the data and the predictions of a survey (log10 of the apparent
resistivity) are replaced by their departure from a reference made of the earlier surveys, member by member:

- 'difference': the reference is the first survey, which only serves as reference. The repeated part cancels and
  the variance is that of two independent parts, 2 (1 - p) s2.
- 'offset': the reference is the best estimate of the repeated error of each quadrupole, c times the mean misfit of
  the n earlier surveys, with c = n p / (1 + (n - 1) p). The variance is s2 (1 - p c). For Gaussian errors this is
  the same as estimating one offset per quadrupole, or as using the full covariance between surveys.

ES-MDA has all the surveys in one update, so the reference comes from the same model run. In the EnKF the
predictions of the earlier surveys belong to members that have changed since: they are updated with the same gain as
the state, as extra rows of it.
"""
import numpy as np

KINDS = ('ignore', 'difference', 'offset')


def weights(kind, n_before, share):
    """(factor on the reference, variance of the departure / s2) for a survey that follows n_before others."""
    if kind == 'difference':
        return (1.0, 2 * (1 - share)) if n_before else (1.0, 1.0)
    c = n_before * share / (1 + (n_before - 1) * share) if n_before else 0.0
    return c, 1 - share * c


def smoother_update(update, kind, share, n_surveys):
    """Wrap an ES-MDA update whose data are the surveys one after the other, with the same quadrupoles."""
    def wrapped(param, predicted, data, data_cov, alpha, **options):
        cov = np.asarray(data_cov, float)
        cov = (np.diag(cov) if cov.ndim == 2 else cov).reshape(n_surveys, -1).copy()
        d = np.asarray(data, float).reshape(n_surveys, -1, 1)
        g = np.asarray(predicted, float).reshape(n_surveys, d.shape[1], -1)
        new_d, new_g = np.empty_like(d), np.empty_like(g)
        for t in range(n_surveys):
            c, factor = weights(kind, t, share)
            before = slice(0, 1) if kind == 'difference' else slice(0, max(t, 1))
            new_d[t], new_g[t] = d[t] - c * d[before].mean(0), g[t] - c * g[before].mean(0)
            cov[t] *= factor
        return update(param, new_g.reshape(-1, g.shape[2]), new_d.ravel(), cov.ravel(), alpha, **options)
    return wrapped


class FilterUpdate:
    """Wrap an entry of pyCATHY's analysis registry; one object per run, since it remembers the earlier surveys."""

    def __init__(self, analyse, kind, share):
        self.analyse, self.kind, self.share = analyse, kind, share
        self.n = 0                                        # surveys so far
        self.data = self.members = 0.0                    # their reference: data (quad), predictions (quad, member)

    def add(self, reference, new):
        """Reference with one more survey: the first one, or the mean of all."""
        if self.n == 0:
            return new
        return reference if self.kind == 'difference' else reference + (new - reference) / (self.n + 1)

    def __call__(self, data, data_cov, param, state, prediction, config):
        d, g = np.ravel(np.asarray(data, float)), np.asarray(prediction, float)
        c, factor = weights(self.kind, self.n, self.share)
        reference = d if self.n == 0 else self.data
        members = g if self.n == 0 else self.members
        if members.shape != g.shape:
            raise ValueError(f'quadrupoles or members changed between surveys: {members.shape}, then {g.shape}')
        # without an earlier survey the difference is 0 for the data and the members: nothing is updated
        out = self.analyse(d - c * reference, factor * np.asarray(data_cov, float), param,
                           np.vstack([state, members, g]), g - c * members, config)
        n_state, n_quad = len(state), len(g)
        updated = out.analysis[n_state:]
        self.data = self.add(self.data, d)
        self.members = self.add(updated[:n_quad], updated[n_quad:])
        self.n += 1
        out.analysis = out.analysis[:n_state]
        added = np.arange(n_state, n_state + 2 * n_quad)
        for key in ('A', 'Amean', 'dA', 'dAS'):           # diagnostics of pyCATHY, back to their usual size
            if out.diagnostics and key in out.diagnostics:
                out.diagnostics[key] = np.delete(out.diagnostics[key], added, axis=0)
        return out
