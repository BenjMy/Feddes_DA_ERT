"""
Ensemble-size study: which N is enough for the rhizotron ERT-DA?

Runs ``run_rhizo_withDA_paper.py`` over a grid of ensemble sizes x seeds (plus open
loops), scores every run against the reference (twin truth) and picks the smallest N
that is not worse than the largest N on any score (``da_diagnostics.compare.decide``,
paired seeds).

    cd lib
    python ensemble_size_study.py --nens 8 16 32 --seeds 1 2 --dry-run     # grid + estimated time
    python ensemble_size_study.py --nens 8 16 32 --seeds 1 2               # run (resumable) + analyse
    python ensemble_size_study.py --nens 8 16 32 64 --seeds 1 2 3 --analyze-only

Scores (per run)
    states vs truth (psi and sw, every node, every cycle after the first update):
        rmse of the ensemble mean, spread/skill (target sqrt(N/(N+1))), coverage of the
        5-95 % band (target 0.9 (N-1)/(N+1)), CRPS            [da_diagnostics.scores]
    parameters: |posterior mean - truth| / prior sd, posterior sd / prior sd
    ERT: final and mean RMSE (df_performance), % rejected members, wall time

Outputs in ``--out`` (default ../data/ensemble_size/<study>_sc<sc>/): runs.csv (registry),
metrics.csv, summary.md, ensemble_size.png, logs/.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PATH2PRJ = os.path.join(HERE, "..", "data")
PATH2REF = os.path.join(PATH2PRJ, "rhizo_models_paper")
LOG = os.path.join(HERE, "simuDAlog.csv")

# score -> (kind, target column or None) for the choice of N (lower is better after lower_better)
CHOICE_METRICS = {
    "rmse_sw": ("lower", None),
    "crps_sw": ("lower", None),
    "rmse_psi": ("lower", None),
    "spread_skill_sw": ("closer", "ss_target"),
    "coverage_sw": ("closer", "cov_target"),
    "param_abs_z": ("lower", None),
    "ert_rmse_mean": ("lower", None),
}


def get_cmd(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--study", default="test")
    p.add_argument("--sc", type=int, default=1)
    p.add_argument("--nens", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    p.add_argument("--fwdNoiseLevel", type=float, default=None,
                   help="noise (%%) on the predicted ERT data of the members (run script -fwdNoiseLevel); "
                        "default: 5 for the filters that never perturb the observations, 0 otherwise")
    p.add_argument("--open-loop", choices=["none", "per-N", "all"], default="per-N",
                   help="open loops: none, one per N (first seed) or one per (N, seed)")
    p.add_argument("--freq", type=int, default=6)
    p.add_argument("--DAtype", default="enkf_dual_analysis")
    p.add_argument("--dataErr", type=float, default=100)
    p.add_argument("--damping", type=float, default=1.0)
    p.add_argument("--dataErrPct", type=float, default=0,
                   help="relative ERT data error in %% (run script -dataErrPct); 0 = absolute -dataErr")
    p.add_argument("--pfLiuWest", type=float, default=0, help="PF Liu-West a (run script -pfLiuWest)")
    p.add_argument("--pfTemper", type=float, default=0, help="PF tempering N_eff fraction (-pfTemper)")
    p.add_argument("--noStateUpdate", type=int, default=0,
                   help="enkf_adaptive_loc: 1 = parameters-only update (run script -noStateUpdate)")
    p.add_argument("--esmdaIter", type=int, default=4,
                   help="ES-MDA iterations (run script -esmdaIter); more = smaller steps (alpha = n_iter)")
    p.add_argument("--capHead", type=float, default=1e9,
                   help="cap (m) on the analysed pressure heads (run script -capHead); 1e9 = no cap")
    p.add_argument("--dtmin", type=float, default=1e2,
                   help="smallest CATHY time step of the DA runs (run script -dtmin), s; 0.01 for forcings F1/F2")
    p.add_argument("--locType", choices=["corr", "data"], default="corr",
                   help="enkf_adaptive_loc: corr = covariance localisation (--locC), data = each root class "
                        "parameter sees only the quadrupoles over its class (run script -locType)")
    p.add_argument("--locC", type=float, default=0,
                   help="enkf_adaptive_loc threshold factor (run script -locC); 0 = no localisation")
    p.add_argument("--out", default=None)
    p.add_argument("--timeout", type=float, default=48 * 3600, help="seconds per run")
    p.add_argument("--minutes-per-member", type=float, default=7.5,
                   help="for --dry-run: CATHY minutes per member per run / parallel workers")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="for --dry-run only")
    p.add_argument("--tol", type=float, default=0.10,
                   help="with < 3 seeds: relative tolerance to the largest N (indicative choice)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--analyze-only", action="store_true")
    args = p.parse_args(argv)
    if args.fwdNoiseLevel is None:  # same rule as run_rhizo_withDA_paper.default_fwd_noise
        args.fwdNoiseLevel = 0.0 if args.DAtype in NO_FWD_NOISE_DA else 5.0
    return args


# --------------------------------------------------------------------------- #
# Grid and registry
# --------------------------------------------------------------------------- #
# DA types that perturb the observations themselves, and the PF (run_rhizo_withDA_paper.NO_FWD_NOISE_DA)
NO_FWD_NOISE_DA = ("enkf_Evensen2009", "enkf_Evensen2009_Sakov", "enkf_analysis_localized_with_inflation",
                   "esmda", "pf", "enkf_adaptive_loc")


def build_grid(nens, seeds, open_loop="per-N"):
    """List of dict(nens, seed, open_loop) in run order (small N first: early results)."""
    grid = []
    for n in sorted(set(nens)):
        for s in seeds:
            grid.append(dict(nens=n, seed=s, open_loop=False))
        if open_loop == "per-N":
            grid.append(dict(nens=n, seed=seeds[0], open_loop=True))
        elif open_loop == "all":
            grid += [dict(nens=n, seed=s, open_loop=True) for s in seeds]
    return grid


def run_key(r):
    return f"N{r['nens']}_s{r['seed']}_{'OL' if r['open_loop'] else 'DA'}"


def load_registry(path):
    if os.path.isfile(path):
        reg = pd.read_csv(path, dtype={"id": str})
        reg["open_loop"] = reg["open_loop"].map(lambda v: str(v).strip().lower() in ("true", "1"))
        return reg
    return pd.DataFrame(columns=["key", "nens", "seed", "open_loop", "id", "status", "wall_s", "finished"])


def todo(grid, registry):
    done = set(registry.loc[registry["status"] == "ok", "key"])
    return [r for r in grid if run_key(r) not in done]


def estimate_hours(grid, minutes_per_member, workers):
    """Rough wall time: members run `workers` at a time."""
    return sum(np.ceil(r["nens"] / max(workers, 1)) * minutes_per_member for r in grid) / 60.0


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #
def run_args(args, r):
    return ["-study", args.study, "-sc", str(args.sc), "-nens", str(r["nens"]), "-freq", str(args.freq),
            "-openLoop", str(int(r["open_loop"])), "-DAtype", args.DAtype, "-dataErr", str(args.dataErr),
            "-damping", str(args.damping), "-parallel", "1", "-seed", str(r["seed"]),
            "-fwdNoiseLevel", str(args.fwdNoiseLevel), "-dataErrPct", str(args.dataErrPct),
            "-pfLiuWest", str(args.pfLiuWest), "-pfTemper", str(args.pfTemper), "-locC", str(args.locC),
            "-noStateUpdate", str(args.noStateUpdate), "-locType", args.locType, "-dtmin", str(args.dtmin), "-capHead", str(args.capHead), "-esmdaIter", str(args.esmdaIter), "-obsAlign", "1"]


def project_id(args, r, log_file=LOG):
    """Id that run_rhizo_withDA_paper.py gives to these arguments (rhizo_tools.backup_simulog_DA)."""
    if not os.path.isfile(log_file):
        return None
    log = pd.read_csv(log_file, index_col=0)
    want = dict(study=args.study, sc=args.sc, nens=r["nens"], freq=args.freq, openLoop=int(r["open_loop"]),
                DAtype=args.DAtype, dataErr=args.dataErr, damping=args.damping, parallel=1, seed=r["seed"],
                fwdNoiseLevel=args.fwdNoiseLevel, dataErrPct=args.dataErrPct, pfLiuWest=args.pfLiuWest,
                pfTemper=args.pfTemper, locC=args.locC, noStateUpdate=args.noStateUpdate,
                locType=args.locType, dtmin=args.dtmin, capHead=args.capHead, esmdaIter=args.esmdaIter, obsAlign=1)
    # lines written before these options existed (and before the ERT survey index fix of
    # Dec 2026) have no value: they never match
    # lines written before -fwdNoiseLevel existed ran with pyCATHY's default 5 %
    log["fwdNoiseLevel"] = log.get("fwdNoiseLevel", pd.Series(np.nan, index=log.index)).fillna(5.0)
    log["locC"] = log.get("locC", pd.Series(np.nan, index=log.index)).fillna(0.0)  # before -locC: none
    log["noStateUpdate"] = log.get("noStateUpdate", pd.Series(np.nan, index=log.index)).fillna(0)
    log["locType"] = log.get("locType", pd.Series(np.nan, index=log.index)).fillna("corr")
    log["dtmin"] = log.get("dtmin", pd.Series(np.nan, index=log.index)).fillna(1e2)
    log["capHead"] = log.get("capHead", pd.Series(np.nan, index=log.index)).fillna(1e9)
    log["esmdaIter"] = log.get("esmdaIter", pd.Series(np.nan, index=log.index)).fillna(4)
    # lines before -obsAlign (be34525): sequential filters lagged one survey -> never reused
    log["obsAlign"] = log.get("obsAlign", pd.Series(np.nan, index=log.index)).fillna(0)
    sel = log
    for k, v in want.items():
        if k not in log.columns:
            return None
        sel = sel[sel[k] == v]
    if sel.empty:
        return None
    return str(sel.sort_values("datetime")["id"].iloc[-1])


def results_exist(pid, data_dir=os.path.join(HERE, "..", "data")):
    """True when project `pid` has written its DA results (new <id>_run.json or old <id>_df.pkl)."""
    if pid is None:
        return False
    d = os.path.join(data_dir, str(pid))
    return any(os.path.isfile(os.path.join(d, f"{pid}{suffix}")) for suffix in ("_run.json", "_df.pkl"))


def run_one(args, r, out):
    from smoke_test_da import move_stale_project

    move_stale_project(project_id(args, r))
    cmd = [sys.executable, "run_rhizo_withDA_paper.py"] + run_args(args, r)
    log_path = os.path.join(out, "logs", run_key(r) + ".log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    print(f"=== {run_key(r)}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with open(log_path, "w") as f:
        try:
            rc = subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT, timeout=args.timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    pid = project_id(args, r)
    status = "ok" if rc == 0 else f"failed ({rc})"
    if status == "ok" and not results_exist(pid):
        # the run script exits 0 also when it stops early (e.g. CATHY's source could not be
        # downloaded): without result files the run is not done
        status = "failed (no results)"
    return dict(key=run_key(r), **r, id=pid, status=status,
                wall_s=round(time.time() - t0), finished=time.strftime("%Y-%m-%d %H:%M"))


# --------------------------------------------------------------------------- #
# Scores (pure functions: tested in tests/test_ensemble_size.py)
# --------------------------------------------------------------------------- #
def truth_on_cycles(truth_df, t_cycles, tol=1.0):
    """Truth rows (time x node) at the times of the DA cycles (nearest within tol seconds)."""
    t = truth_df.sort_index()
    out = t.reindex(pd.Index(np.asarray(t_cycles, float)), method="nearest", tolerance=tol)
    return out.to_numpy(float)


def state_scores(ens, truth, nens):
    """da_diagnostics scores of one state variable: ens (cycle, member, node), truth (cycle, node)."""
    from da_diagnostics.compare import coverage_nominal
    from da_diagnostics.scores import ensemble_scores, spread_skill_target

    ok = np.isfinite(truth).all(axis=1)
    sc = ensemble_scores(ens[ok], truth[ok])
    return dict(rmse=float(sc["rmse"].mean()), crps=float(sc["crps"].mean()),
                spread_skill=float(sc["spread_skill"].mean()), coverage=float(sc["coverage"].mean()),
                ss_target=float(spread_skill_target(nens)), cov_target=float(coverage_nominal(nens)))


def truth_of(key, solution):
    """True value of a perturbed parameter key ('ZROOT1' -> solution['ZROOT'][1]), None if unknown."""
    m = re.fullmatch(r"(.*?)(\d*)", key)
    root, idx = m.group(1), int(m.group(2) or 0)
    if root not in solution:
        return None
    v = np.atleast_1d(np.asarray(solution[root], dtype=float).ravel())
    return float(v[idx]) if idx < len(v) else None


def param_scores(dict_parm_pert, solution, keys):
    """Per updated key: prior/posterior mean and sd, |z| = |post mean - truth| / prior sd, sd ratio."""
    rows = []
    for k in keys:
        entry = dict_parm_pert.get(k)
        truth = truth_of(k, solution)
        if entry is None or truth is None:
            continue
        ini = np.asarray(entry["ini_perturbation"], float).ravel()
        ups = sorted((u for u in entry if str(u).startswith("update_nb")), key=lambda u: int(str(u)[9:]))
        post = np.asarray(entry[ups[-1]], float).ravel() if ups else ini
        sd0 = np.std(ini, ddof=1)
        rows.append(dict(parm=k, truth=truth, prior_mean=ini.mean(), prior_sd=sd0, post_mean=post.mean(),
                         post_sd=np.std(post, ddof=1), abs_z=abs(post.mean() - truth) / sd0 if sd0 > 0 else np.nan,
                         sd_ratio=np.std(post, ddof=1) / sd0 if sd0 > 0 else np.nan))
    return pd.DataFrame(rows)


def choose_optimal_n(metrics, choice=CHOICE_METRICS, min_seeds=3, tol=0.10):
    """Smallest N not worse than the largest N on any score.

    >= min_seeds paired seeds: da_diagnostics.compare.decide on the per-seed difference
    (N - Nmax); an inconclusive difference whose mean exceeds `tol` (relative) also
    disqualifies N, so a noisy comparison does not default to the smallest N. Fewer seeds: mean difference within `tol` (relative) of Nmax: indicative only.
    Returns (n_opt, table of verdicts, rule used).
    """
    from da_diagnostics.compare import decide, lower_better

    da = metrics[~metrics["open_loop"].astype(bool)].copy()
    n_max = int(da["nens"].max())
    nseeds = da.groupby("nens")["seed"].nunique().min()
    rule = "paired seeds (decide)" if nseeds >= min_seeds else f"indicative: < {min_seeds} seeds, tol {tol:.0%}"
    verdicts = []
    for col, (kind, target) in choice.items():
        if col not in da.columns or da[col].isna().all():
            continue
        lb = lower_better(da[col], kind, da[target] if target else None)
        base = lb[da["nens"] == n_max].set_axis(da.loc[da["nens"] == n_max, "seed"])
        for n in sorted(da["nens"].unique()):
            if n == n_max:
                continue
            cur = lb[da["nens"] == n].set_axis(da.loc[da["nens"] == n, "seed"])
            diff = (cur - base).dropna()
            scale = max(abs(base.mean()), 1e-12)
            beyond_tol = bool(len(diff)) and diff.mean() > tol * scale
            if nseeds >= min_seeds:
                verdict = decide(diff)[0]
                # not significant is not "as good": a mean beyond tol still disqualifies N
                if verdict == "inconclusive" and beyond_tol:
                    verdict = "inconclusive, mean beyond tol"
            else:
                verdict = "worse" if beyond_tol else "ok"
            verdicts.append(dict(nens=int(n), metric=col, diff_mean=float(diff.mean()) if len(diff) else np.nan,
                                 verdict=verdict))
    table = pd.DataFrame(verdicts, columns=["nens", "metric", "diff_mean", "verdict"])
    n_opt = n_max
    for n in sorted(da["nens"].unique()):
        bad = table[(table["nens"] == n)]["verdict"].isin(["worse", "inconclusive, mean beyond tol"])
        if n == n_max or not bad.any():
            n_opt = int(n)
            break
    return n_opt, table, rule


# --------------------------------------------------------------------------- #
# Analysis of the finished runs (workstation)
# --------------------------------------------------------------------------- #
def load_reference(scenario):
    import pickle

    from pyCATHY.importers import cathy_outputs as out_CT

    ref = scenario["ref_scenario"]
    with open(os.path.join(PATH2REF, ref, ref + ".pkl"), "rb") as f:
        solution = pickle.load(f)
    out = os.path.join(PATH2REF, ref, "output")
    psi = out_CT.read_psi(os.path.join(out, "psi"))
    sw, _ = out_CT.read_sw(os.path.join(out, "sw"))
    return solution, psi, sw


def score_run(row, scenario, ref, list_update, shift=0):
    from pyCATHY.DA.cathy_DA import DA

    from results_io import load_results

    solution, psi_t, sw_t = ref
    simu = DA(dirName=PATH2PRJ, prj_name=str(row["id"]), notebook=False)
    res = load_results(simu)
    st = res["states"]
    if not hasattr(simu, "atmbc"):  # DA() + load_results do not read the inputs
        simu.read_inputs("atmbc")
    atm = np.asarray(simu.atmbc["time"], float)
    cyc = np.asarray(st["cycle"].values, int)
    t_cyc = atm[np.clip(cyc + shift, 0, len(atm) - 1)]
    nodes = np.asarray(st["node"].values, int)
    first = 1 if row["open_loop"] else int(np.argmax(np.asarray(st["is_analysis"].values))) + 1
    out = dict(row)
    for var, truth_df in (("sw", sw_t), ("psi", psi_t)):
        # CATHY writes outputs a few seconds after the requested time (plus a 0.1 s row):
        # match the nearest output within half an atmbc step
        y = truth_on_cycles(truth_df, t_cyc, tol=0.5 * float(np.median(np.diff(atm))))[:, nodes]
        s = state_scores(np.asarray(st[var].values)[first:], y[first:], int(row["nens"]))
        out.update({f"{k}_{var}": v for k, v in s.items() if "target" not in k})
        out.update({k: v for k, v in s.items() if "target" in k})
    ps = param_scores(res.get("dict_parm_pert", {}), solution, [p for p in list_update if "St. var." not in p])
    out["param_abs_z"] = float(ps["abs_z"].mean()) if len(ps) else np.nan
    out["param_sd_ratio"] = float(ps["sd_ratio"].mean()) if len(ps) else np.nan
    for _, p in ps.iterrows():
        out[f"{p['parm']}_post_mean"], out[f"{p['parm']}_sd_ratio"] = p["post_mean"], p["sd_ratio"]
    perf = res.get("df_performance")
    if isinstance(perf, pd.DataFrame) and "RMSEERT" in perf:
        out["ert_rmse_final"] = float(perf["RMSEERT"].iloc[-1])
        out["ert_rmse_mean"] = float(perf["RMSEERT"].iloc[1:].mean())
    out["rejected_pct"] = 100 * float(np.asarray(st["rejected"].values).mean())
    return out


def plot(metrics, n_opt, path):
    import matplotlib.pyplot as plt

    cols = [("rmse_sw", "RMSE sw", None), ("crps_sw", "CRPS sw", None),
            ("spread_skill_sw", "spread / skill sw", "ss_target"), ("coverage_sw", "coverage 5-95 % sw", "cov_target"),
            ("param_abs_z", "|post mean - truth| / prior sd", None), ("param_sd_ratio", "post sd / prior sd", None),
            ("ert_rmse_mean", "mean ERT RMSE", None), ("wall_s", "wall time (h)", None)]
    cols = [c for c in cols if c[0] in metrics]
    fig, axs = plt.subplots(2, (len(cols) + 1) // 2, figsize=(3.6 * ((len(cols) + 1) // 2), 6.5), squeeze=False)
    for ax, (col, label, target) in zip(axs.flat, cols):
        for ol, color, name in ((False, "#1f6fb4", "DA"), (True, "#9a9a9a", "open loop")):
            d = metrics[metrics["open_loop"].astype(bool) == ol]
            if d.empty:
                continue
            y = d[col] / 3600 if col == "wall_s" else d[col]
            ax.scatter(d["nens"], y, color=color, s=14, alpha=0.6)
            m = y.groupby(d["nens"]).mean()
            ax.plot(m.index, m.values, color=color, label=name, marker="o")
        if target and target in metrics:
            t = metrics.groupby("nens")[target].first()
            ax.plot(t.index, t.values, "k--", lw=1, label="calibrated")
        ax.axvline(n_opt, color="#c0392b", lw=1.2)
        ax.set_xscale("log", base=2)
        ax.set(xlabel="N", title=label)
    axs.flat[0].legend(frameon=False, fontsize=8)
    for ax in list(axs.flat)[len(cols):]:
        ax.axis("off")
    fig.suptitle(f"Ensemble size (red line: chosen N = {n_opt})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def analyse(args, out, registry):
    sys.path.insert(0, HERE)
    from rhizo_scenarii.DA_scenarii_paper import load_scenario

    import rhizo_tools

    scenario = load_scenario(args.study)[list(load_scenario(args.study))[args.sc]]
    ref = load_reference(scenario)
    names = [p for p in scenario["listUpdateParm"]]
    ok = registry[registry["status"] == "ok"]
    if ok.empty:
        print("no finished run to analyse")
        return None
    # time alignment of the states and the truth: checked on the largest-N DA run
    da_rows = ok[~ok["open_loop"].astype(bool)].sort_values("nens")
    probe = (da_rows if len(da_rows) else ok).iloc[-1].to_dict()
    best = min((score_run(probe, scenario, ref, names, shift=s)["rmse_sw"], s) for s in (-1, 0, 1))
    shift = best[1]
    print(f"time alignment: cycle shift {shift} (rmse_sw {best[0]:.4g})")
    rows = []
    for _, r in ok.iterrows():
        try:
            pert_keys = rhizo_tools.expand_update_names(names, [{"type_parm": k} for k in _pert_keys(r)])
            rows.append(score_run(r.to_dict(), scenario, ref, pert_keys, shift=shift))
        except Exception as e:  # noqa: BLE001
            print(f"cannot score {r['key']}: {type(e).__name__}: {e}")
    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(out, "metrics.csv"), index=False)
    n_opt, verdicts, rule = choose_optimal_n(metrics, tol=args.tol)
    verdicts.to_csv(os.path.join(out, "verdicts.csv"), index=False)
    plot(metrics, n_opt, os.path.join(out, "ensemble_size.png"))
    cols = [c for c in ["nens", "seed", "open_loop", "rmse_sw", "spread_skill_sw", "ss_target", "coverage_sw",
                        "cov_target", "crps_sw", "param_abs_z", "param_sd_ratio", "ert_rmse_mean", "rejected_pct",
                        "wall_s"] if c in metrics]
    summary = metrics[cols].groupby(["open_loop", "nens"]).mean(numeric_only=True).round(4)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(f"# Ensemble size, {args.study} sc {args.sc}\n\nChosen N = **{n_opt}** ({rule}); "
                f"time alignment shift {shift}.\n\n")
        f.write(summary.to_markdown() if hasattr(summary, "to_markdown") else summary.to_string())
        f.write("\n\n## Verdicts against the largest N\n\n" + verdicts.to_string(index=False) + "\n")
    print(f"\nchosen N = {n_opt} ({rule}). Outputs in {out}")
    return n_opt


def _pert_keys(row):
    """Keys of dict_parm_pert of a run (to map ZROOT -> ZROOT0 ...)."""
    from pyCATHY.DA.cathy_DA import DA

    from results_io import load_results

    res = load_results(DA(dirName=PATH2PRJ, prj_name=str(row["id"]), notebook=False))
    return list(res.get("dict_parm_pert", {}))


def main(argv=None):
    args = get_cmd(argv)
    os.chdir(HERE)
    out = os.path.abspath(args.out or os.path.join(PATH2PRJ, "ensemble_size", f"{args.study}_sc{args.sc}"))
    os.makedirs(out, exist_ok=True)
    reg_path = os.path.join(out, "runs.csv")
    registry = load_registry(reg_path)
    grid = build_grid(args.nens, args.seeds, args.open_loop)
    remaining = todo(grid, registry)
    print(f"{len(grid)} runs in the grid, {len(remaining)} to do, "
          f"~{estimate_hours(remaining, args.minutes_per_member, args.workers):.1f} h "
          f"({args.workers} workers, {args.minutes_per_member} min per member)")
    for r in remaining:
        print("  ", run_key(r))
    if args.dry_run:
        return 0
    if not args.analyze_only:
        with open(os.path.join(out, "args.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
        for r in remaining:
            row = run_one(args, r, out)
            registry = pd.concat([registry[registry["key"] != row["key"]], pd.DataFrame([row])], ignore_index=True)
            registry.to_csv(reg_path, index=False)
            print(f"   -> {row['status']} in {row['wall_s']} s (project {row['id']})", flush=True)
    analyse(args, out, registry)
    return 0


if __name__ == "__main__":
    sys.exit(main())
