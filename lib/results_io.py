"""
Read the results of a DA run (pyCATHY backups) in the layout used by the plot scripts.

pyCATHY used to write every result of a DA run in ONE pickle file
(``<project>_df.pkl``, read by ``CATHY.load_pickle_backup``, removed since). It now
writes one file per attribute (``<project>_<name>.pkl|.parquet``, read by
``CATHY.load_backup``), keeps the ensemble states in ``<project>_states.nc`` instead
of the long ``df_DA`` table, and stores the observations as a frame (``df_obs``)
instead of the ``dict_obs`` dictionnary.

``load_results`` reads both layouts (so that the 2023 runs still plot) and always
returns:

- ``df_DA``: long table (time, Ensemble_nb, psi_bef_update, sw_bef_update_,
  analysis, OL, rejected[, idnode]), rebuilt from the states when needed;
- ``df_obs``: observations frame (index: sensorNameidx, assimilation time);
- the other attributes found (``dict_parm_pert``, ``df_performance``, ``meta_DA``,
  ``df_Archie``, ``dict_obs`` for old runs, ``states`` for new runs ...).
"""

import os
import pickle

import numpy as np
import pandas as pd

# order in which the old pyCATHY pickled the results in <project>_df.pkl
LEGACY_NAMES = [
    "meta_DA",
    "dict_parm_pert",
    "df_DA",
    "dict_obs",
    "df_performance",
    "ET_DA_xr",
    "df_Archie",
]


def _default_base(simu):
    return os.path.join(simu.workdir, simu.project_name, simu.project_name)


def read_legacy_pickle(filename):
    """Results of an old pyCATHY run: objects pickled one after the other in one file."""
    out = {}
    with open(filename, "rb") as f:
        for name in LEGACY_NAMES:
            try:
                out[name] = pickle.load(f)
            except EOFError:
                break
    return out


def states_to_df_DA(states):
    """Long ``df_DA`` table from the states Dataset [cycle, member, node] of a new run."""
    cycles = np.asarray(states["cycle"].values)
    members = np.asarray(states["member"].values)
    nodes = np.asarray(states["node"].values)
    nc, nm, nn = len(cycles), len(members), len(nodes)
    rejected = np.asarray(states["rejected"].values) if "rejected" in states else np.zeros((nc, nm))
    return pd.DataFrame({
        "time": np.repeat(cycles, nm * nn),
        "Ensemble_nb": np.tile(np.repeat(members, nn), nc),
        "psi_bef_update": np.asarray(states["psi"].values).reshape(-1),
        "sw_bef_update_": np.asarray(states["sw"].values).reshape(-1),
        "analysis": np.asarray(states["analysis"].values).reshape(-1),
        "OL": np.zeros(nc * nm * nn, dtype=np.int8),
        "rejected": np.repeat(rejected.reshape(-1), nn),
        "idnode": np.tile(nodes, nc * nm),
    })


def obs_frame(results):
    """Observations frame of a run (``df_obs``), whatever the layout of the backup."""
    if "df_obs" in results:
        return results["df_obs"]
    from pyCATHY.cathy_utils import dictObs_2pd

    return dictObs_2pd(results["dict_obs"])


def assimilation_times(results):
    """Assimilation times of a run (one per observation entry)."""
    return obs_frame(results).index.get_level_values("assimilation time").to_list()


def ert_data_err(results):
    """``data_err`` of the first ERT observation of a run."""
    df_obs = obs_frame(results)
    return df_obs.xs("ERT", level="sensorNameidx")["data_err"].iloc[0]


def load_results(simu, filename=None, prefer=(".pkl", ".parquet")):
    """Results of the DA run of ``simu`` (new or old pyCATHY backup layout).

    Parameters
    ----------
    simu : CATHY or DA
        The project (``workdir`` and ``project_name`` locate the files).
    filename : str, optional
        An old single pickle (``.../<project>.pkl`` or ``.../<project>_df.pkl``), or the
        base name of a new backup (``.../<project>/<project>``). Default: the project's.
    prefer : tuple
        Extension order for ``load_backup`` (new layout).
    """
    if filename and os.path.isfile(filename):
        out = read_legacy_pickle(filename)
    else:
        base = filename or _default_base(simu)
        if base.endswith(".pkl"):  # old file name given, but the run has the new layout
            base = base[: -len(".pkl")]
        if os.path.isfile(base + "_df.pkl"):
            out = read_legacy_pickle(base + "_df.pkl")
        else:
            out = dict(simu.load_backup(filename=base, prefer=prefer))

    if "df_DA" not in out and "states" in out:
        out["df_DA"] = states_to_df_DA(out["states"])
    if "df_obs" not in out and "dict_obs" in out:
        out["df_obs"] = obs_frame(out)
    if "df_Archie" in out and "Archie" not in out:
        out["Archie"] = out["df_Archie"]  # name used by rhizo_plot_paper
    return out
