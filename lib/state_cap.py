"""Cap the analysed pressure heads before CATHY restarts (Ben, 23 Dec 2026).

With the 14-day forcing F2, the sequential EnKF state update put pressure heads of up to +4.2 m into the
0.5 m rhizotron column, and CATHY could not restart from them (all members rejected). ``install(cap)``
wraps pyCATHY's analysis adapters so that every analysed head above ``cap`` (m) is set to ``cap``.
Off unless installed (run script -capHead).
"""
import numpy as np

CAP = None
LAST_N_CAPPED = []   # number of capped node values, one entry per analysis (diagnostic)


def cap_heads(psi, cap):
    """psi (n_nodes, N) with every value above cap set to cap; returns (capped copy, number capped)."""
    psi = np.asarray(psi, float)
    over = psi > cap
    return np.where(over, cap, psi), int(over.sum())


def install(cap=-0.01, names=None):
    """Wrap the pyCATHY analysis adapters `names` (default: all) so the analysed state is capped."""
    global CAP
    from pyCATHY.DA import analysis as A

    CAP = float(cap)
    for name in list(A.ANALYSES if names is None else names):
        fn = A.ANALYSES[name]
        if getattr(fn, "_state_cap", False):
            continue

        def wrapped(*args, _fn=fn, **kw):
            res = _fn(*args, **kw)
            res.analysis, n = cap_heads(res.analysis, CAP)
            LAST_N_CAPPED.append(n)
            if n:
                print(f"state_cap: {n} analysed pressure heads above {CAP} m set to {CAP} m")
            return res

        wrapped._state_cap = True
        A.ANALYSES[name] = wrapped
    return CAP
