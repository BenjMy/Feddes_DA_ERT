"""
Smoke test of the DA pipeline with the current pyCATHY (run it on the workstation).

Runs ``run_rhizo_withDA_paper.py`` with a tiny ensemble (CATHY + the ERT mapping), then
reads the results back with ``results_io.load_results`` and checks them.

    cd lib
    python smoke_test_da.py                 # DA run, 2 members, study 'test', scenario 1
    python smoke_test_da.py --open-loop     # + the same run in open loop (parameters must not move)
    python smoke_test_da.py --check-only 12 # only check the results of an existing project id

A project folder left by a previous run with the same arguments is moved to
``../data/_stale_<time>/`` first (nothing is deleted). ``simuDAlog.csv`` is restored after the run (``--keep-log`` keeps the new line). The DA
project is written in ``../data/<id>/`` as for any run. A report is written to
``smoke_test_report.json`` and the script exits with 1 if a check fails.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PATH2PRJ = os.path.join(HERE, "..", "data")
PATH2REF = os.path.join(PATH2PRJ, "rhizo_models_paper")
PATH_ERT = os.path.join(PATH2REF, "ERT_fwd_sol_rhizo")
LOG = os.path.join(HERE, "simuDAlog.csv")


def get_cmd(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--study", default="test")
    p.add_argument("--sc", type=int, default=1, help="scenario nb (1 = ic + ZROOT + PCREF, updated)")
    p.add_argument("--nens", type=int, default=2)
    p.add_argument("--freq", type=int, default=6, help="use one ERT survey out of freq")
    p.add_argument("--DAtype", default="enkf_dual_analysis")
    p.add_argument("--dataErr", type=float, default=100)
    p.add_argument("--parallel", type=int, default=1, help="pyCATHY maps ERT only with parallel=True")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--open-loop", action="store_true", help="also run (and check) the open loop")
    p.add_argument("--keep-log", action="store_true", help="keep the new lines of simuDAlog.csv")
    p.add_argument("--timeout", type=float, default=6 * 3600, help="seconds per run")
    p.add_argument("--check-only", type=str, default=None, help="project id to check, no run")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# Checks (pure functions of the results dict: also used by tests/)
# --------------------------------------------------------------------------- #
class Report:
    def __init__(self):
        self.items = []

    def check(self, name, ok, detail=""):
        self.items.append({"check": name, "ok": bool(ok), "detail": str(detail)})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
        return ok

    @property
    def ok(self):
        return all(i["ok"] for i in self.items)


def updated_parameters(scenario):
    return [p for p in scenario["listUpdateParm"] if "St. var." not in p]


def parm_keys(dict_parm_pert, parm):
    """Keys of dict_parm_pert for a scenario parameter (ZROOT -> ZROOT0, ZROOT1 ...)."""
    return [k for k in dict_parm_pert if k == parm or (k.startswith(parm) and k[len(parm):].isdigit())]


def update_entries(entry):
    """update_nb* arrays of one perturbed parameter, in update order."""
    keys = sorted((k for k in entry if str(k).startswith("update_nb")), key=lambda k: int(str(k)[9:]))
    return [np.asarray(entry[k], dtype=float).ravel() for k in keys]


def check_results(res, scenario, nens, open_loop, report, label=""):
    tag = f"{label}: " if label else ""
    df_DA = res.get("df_DA")
    if not report.check(tag + "states (df_DA) loaded", df_DA is not None and len(df_DA) > 0):
        return report
    members = sorted(pd.unique(df_DA["Ensemble_nb"]))
    report.check(tag + "ensemble size", len(members) == nens, f"{len(members)} members, expected {nens}")
    ncycles = len(pd.unique(df_DA["time"]))
    report.check(tag + "several DA cycles", ncycles > 1, f"{ncycles} cycles")
    for col in ("psi_bef_update", "sw_bef_update_", "analysis"):
        vals = pd.to_numeric(df_DA[col], errors="coerce")
        report.check(tag + f"{col} finite", np.isfinite(vals).mean() > 0.5,
                     f"{100 * np.isfinite(vals).mean():.0f}% finite")
    sw = pd.to_numeric(df_DA["sw_bef_update_"], errors="coerce")
    report.check(tag + "saturation in [0, 1]", ((sw >= -1e-6) & (sw <= 1 + 1e-6)).all(),
                 f"min {np.nanmin(sw):.3g}, max {np.nanmax(sw):.3g}")
    rej = df_DA.groupby(["time", "Ensemble_nb"])["rejected"].first()
    report.check(tag + "not all members rejected", rej.mean() < 1, f"{100 * rej.mean():.0f}% rejected")

    perf = res.get("df_performance")
    report.check(tag + "df_performance with RMSEERT",
                 isinstance(perf, pd.DataFrame) and any("RMSEERT" in str(c) for c in perf.columns),
                 "" if isinstance(perf, pd.DataFrame) else "missing")

    dpp = res.get("dict_parm_pert") or {}
    for parm in updated_parameters(scenario):
        keys = parm_keys(dpp, parm)
        if not report.check(tag + f"{parm} in dict_parm_pert", len(keys) > 0, str(keys)):
            continue
        for k in keys:
            ini = np.asarray(dpp[k]["ini_perturbation"], dtype=float).ravel()
            ups = update_entries(dpp[k])
            if not report.check(tag + f"{k} updated", len(ups) > 0, f"{len(ups)} updates"):
                continue
            last = ups[-1]
            report.check(tag + f"{k} finite after update", np.isfinite(last).all())
            moved = not np.allclose(last, ini[: len(last)], rtol=1e-6, atol=1e-12)
            if open_loop:
                report.check(tag + f"{k} unchanged in open loop", not moved,
                             f"prior mean {ini.mean():.4g}, last {last.mean():.4g}")
            else:
                report.check(tag + f"{k} moved by the analysis", moved,
                             f"prior mean {ini.mean():.4g}, last {last.mean():.4g}")
    return report


# --------------------------------------------------------------------------- #
# Workstation part
# --------------------------------------------------------------------------- #
def preflight(scenario, report):
    import importlib

    for mod in ("pyCATHY", "pygimli"):
        try:
            m = importlib.import_module(mod)
            report.check(f"import {mod}", True, getattr(m, "__file__", ""))
        except Exception as e:  # noqa: BLE001
            report.check(f"import {mod}", False, f"{type(e).__name__}: {e}")
    try:
        import pyCATHY

        root = os.path.dirname(os.path.dirname(pyCATHY.__file__))
        sha = subprocess.run(["git", "-C", root, "log", "-1", "--format=%h %ad %s", "--date=short"],
                             capture_output=True, text=True).stdout.strip()
        report.check("pyCATHY version", True, sha or "not a git checkout")
    except Exception:  # noqa: BLE001
        pass
    ref = scenario["ref_scenario"]
    report.check("reference solution", os.path.isfile(os.path.join(PATH2REF, ref, ref + ".pkl")),
                 os.path.join(PATH2REF, ref, ref + ".pkl"))
    report.check("ERT data", os.path.isfile(os.path.join(PATH_ERT, ref, "ER_predicted_sol_t0.data")),
                 os.path.join(PATH_ERT, ref))
    report.check("ERT mesh", os.path.isfile(os.path.join(HERE, "..", "inputs_rhizo", "mesh", "BaseRhizo_light.vtk")))
    return report.ok


def matching_project_id(args, open_loop, log_file=LOG):
    """Project id that run_rhizo_withDA_paper.py uses for these arguments (None if new).

    It reuses the id of the simuDAlog.csv line with the same arguments
    (rhizo_tools.backup_simulog_DA), so its project folder can hold a previous run.
    """
    log = pd.read_csv(log_file, index_col=0)
    sel = log[(log["study"] == args.study) & (log["sc"] == args.sc) & (log["nens"] == args.nens)
              & (log["freq"] == args.freq) & (log["openLoop"] == int(open_loop))
              & (log["DAtype"] == args.DAtype) & (log["dataErr"] == args.dataErr)
              & (log["parallel"] == args.parallel) & (log["damping"] == 1.0)]
    if "seed" in log.columns:
        sel = sel[sel["seed"] == getattr(args, "seed", 1)]
    if sel.empty:
        return None
    return str(sel.sort_values("datetime")["id"].iloc[-1])


def move_stale_project(idproject, path2prj=PATH2PRJ, stamp=None):
    """Move ../data/<id> of a previous run aside (files written by an older pyCATHY or
    numpy break the rerun). Nothing is deleted. Returns the new path or None."""
    src = os.path.join(path2prj, str(idproject))
    if idproject is None or not os.path.isdir(src):
        return None
    stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
    dst_dir = os.path.join(path2prj, f"_stale_{stamp}")
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, str(idproject))
    shutil.move(src, dst)
    print(f"previous project {src} moved to {dst}")
    return dst


def run_da(args, open_loop, report):
    """Run run_rhizo_withDA_paper.py; return the project id (from simuDAlog.csv)."""
    cmd = [sys.executable, "run_rhizo_withDA_paper.py",
           "-study", args.study, "-sc", str(args.sc), "-nens", str(args.nens),
           "-freq", str(args.freq), "-openLoop", str(int(open_loop)), "-DAtype", args.DAtype,
           "-dataErr", str(args.dataErr), "-parallel", str(args.parallel), "-seed", str(args.seed)]
    label = "open loop" if open_loop else "DA"
    moved = move_stale_project(matching_project_id(args, open_loop))
    if moved:
        report.check(f"{label}: previous project moved aside", True, moved)
    print(f"\n=== {label}: {' '.join(cmd)}")
    t0 = time.time()
    log_file = os.path.join(HERE, f"smoke_test_{'OL' if open_loop else 'DA'}.log")
    with open(log_file, "w") as f:
        proc = subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT, timeout=args.timeout)
    report.check(f"{label}: run finished", proc.returncode == 0,
                 f"exit {proc.returncode} after {time.time() - t0:.0f} s, log {log_file}")
    idproject = matching_project_id(args, open_loop)
    if idproject is None:
        report.check(f"{label}: project id in simuDAlog.csv", False)
    return idproject


def load_project(idproject):
    from pyCATHY.DA.cathy_DA import DA
    from results_io import load_results

    simu = DA(dirName=PATH2PRJ, prj_name=idproject, notebook=False)
    return load_results(simu)


def main(argv=None):
    args = get_cmd(argv)
    os.chdir(HERE)
    sys.path.insert(0, HERE)
    from rhizo_scenarii.DA_scenarii_paper import load_scenario

    scenarii = load_scenario(study=args.study)
    scenario = scenarii[list(scenarii)[args.sc]]
    report = Report()
    print(f"scenario {list(scenarii)[args.sc]}: update {scenario['listUpdateParm']}")

    runs = []
    if args.check_only:
        runs.append(("DA", args.check_only, False))
    else:
        if not preflight(scenario, report):
            print("\nPreflight failed: no run.")
        else:
            log_backup = LOG + ".smoke_backup"
            shutil.copy(LOG, log_backup)
            try:
                for ol in ([False, True] if args.open_loop else [False]):
                    idp = run_da(args, ol, report)
                    if idp is not None:
                        runs.append(("open loop" if ol else "DA", idp, ol))
            finally:
                if not args.keep_log:
                    shutil.move(log_backup, LOG)
                else:
                    os.remove(log_backup)

    for label, idp, ol in runs:
        try:
            res = load_project(idp)
        except Exception as e:  # noqa: BLE001
            report.check(f"{label}: load results of project {idp}", False, f"{type(e).__name__}: {e}")
            continue
        report.check(f"{label}: load results of project {idp}", True, ", ".join(sorted(res)))
        check_results(res, scenario, args.nens, ol, report, label=label)

    with open(os.path.join(HERE, "smoke_test_report.json"), "w") as f:
        json.dump({"args": vars(args), "runs": runs, "ok": report.ok, "checks": report.items}, f, indent=2)
    n_fail = sum(not i["ok"] for i in report.items)
    print(f"\n{'ALL CHECKS PASSED' if report.ok else f'{n_fail} CHECK(S) FAILED'} "
          f"({len(report.items)} checks, report: smoke_test_report.json)")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
