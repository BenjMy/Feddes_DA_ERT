"""
Prior study: ZROOT biased or not x PCREF biased or not, uniform and heterogeneous roots,
for the EnKF, the particle filter and ES-MDA of pyCATHY.

Each (scenario, method) is one ``ensemble_size_study.py`` run at a single N (resumable,
scored against the twin truth); this script loops over them and collates the metrics.
Scenarios: ``rhizo_scenarii.DA_scenarii_paper.prior_2x2_scenarii`` (study ``prior_2x2``).
Open loops are run once per scenario, with the EnKF (the prior forecast does not depend
on the filter).

    cd lib
    python prior_2x2_study.py --dry-run                         # plan + estimated time
    python prior_2x2_study.py --methods enkf --seeds 1 2 3      # run (resumable) + collate
    python prior_2x2_study.py --methods pf esmda --seeds 1
    python prior_2x2_study.py --analyze-only                    # collate only

Outputs: ../data/prior_2x2/<scenario>_<method>/ (one ensemble_size_study folder each) and
../data/prior_2x2/prior_2x2_metrics.csv, prior_2x2_summary.md.
"""

import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "prior_2x2")
METHODS = {"enkf": "enkf_dual_analysis", "pf": "pf", "esmda": "esmda"}
# ES-MDA reruns the whole period once per iteration (4 by default) + the posterior run
COST_FACTOR = {"enkf": 1.0, "pf": 1.0, "esmda": 5.0}
SUMMARY_COLS = ["rmse_sw", "spread_skill_sw", "coverage_sw", "rmse_psi", "param_abs_z", "param_sd_ratio",
                "ert_rmse_mean", "rejected_pct"]


def get_cmd(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenarios", nargs="+", default=None, help="names (default: all 8)")
    p.add_argument("--methods", nargs="+", choices=list(METHODS), default=["enkf", "pf", "esmda"])
    p.add_argument("--nens", type=int, default=32)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--freq", type=int, default=6)
    p.add_argument("--dataErrPct", type=float, default=5.0,
                   help="relative ERT data error (%%), = the 5 %% noise of the reference data")
    p.add_argument("--pfLiuWest", type=float, default=0.98, help="PF only: Liu-West a")
    p.add_argument("--pfTemper", type=float, default=0.4,
                   help="PF only: tempering N_eff fraction (< pyCATHY's resampling threshold 0.5)")
    p.add_argument("--minutes-per-member", type=float, default=7.5)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--out", default=OUT)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--analyze-only", action="store_true")
    return p.parse_args(argv)


def scenario_names():
    sys.path.insert(0, HERE)
    from rhizo_scenarii.DA_scenarii_paper import load_scenario

    return list(load_scenario("prior_2x2"))


def jobs(args):
    """(scenario, sc index, method, ensemble_size_study argv) in run order: EnKF first."""
    names = scenario_names()
    chosen = args.scenarios or names
    unknown = [s for s in chosen if s not in names]
    if unknown:
        raise ValueError(f"unknown scenarios {unknown}; known: {names}")
    out = []
    for method in sorted(args.methods, key=list(METHODS).index):
        for name in chosen:
            argv = ["--study", "prior_2x2", "--sc", str(names.index(name)), "--nens", str(args.nens),
                    "--seeds", *map(str, args.seeds), "--freq", str(args.freq), "--DAtype", METHODS[method],
                    "--open-loop", "per-N" if method == "enkf" else "none",
                    "--minutes-per-member", str(args.minutes_per_member * COST_FACTOR[method]),
                    "--workers", str(args.workers),
                    "--dataErrPct", str(args.dataErrPct),
                    *(["--pfLiuWest", str(args.pfLiuWest), "--pfTemper", str(args.pfTemper)]
                      if method == "pf" else []),
                    "--out", os.path.abspath(os.path.join(args.out, f"{name}_{method}"))]
            out.append((name, names.index(name), method, argv))
    return out


def collate(args, job_list):
    frames = []
    for name, _, method, argv in job_list:
        f = os.path.join(argv[argv.index("--out") + 1], "metrics.csv")
        if os.path.isfile(f):
            m = pd.read_csv(f)
            m.insert(0, "method", method)
            m.insert(0, "scenario", name)
            frames.append(m)
    if not frames:
        print("no metrics yet")
        return None
    allm = pd.concat(frames, ignore_index=True)
    allm.to_csv(os.path.join(args.out, "prior_2x2_metrics.csv"), index=False)
    cols = [c for c in SUMMARY_COLS if c in allm.columns]
    allm["run"] = allm["open_loop"].map({True: "OL", False: "DA"}) if "open_loop" in allm else "DA"
    table = allm.groupby(["scenario", "method", "run"])[cols].mean().round(4)
    with open(os.path.join(args.out, "prior_2x2_summary.md"), "w") as f:
        f.write("# Prior 2x2 study (mean over seeds)\n\n" + table.to_markdown() + "\n")
    print(table.to_string())
    return table


def main(argv=None):
    args = get_cmd(argv)
    os.chdir(HERE)
    import ensemble_size_study as es

    os.makedirs(args.out, exist_ok=True)
    job_list = jobs(args)
    for name, sc, method, argv in job_list:
        print(f"== {name} ({method}, sc {sc})", flush=True)
        if args.analyze_only:
            continue
        try:  # one failing (scenario, method) must not stop the others
            es.main(argv + (["--dry-run"] if args.dry_run else []))
        except Exception as e:  # noqa: BLE001
            print(f"!! {name} ({method}) failed: {type(e).__name__}: {e}", flush=True)
    if not args.dry_run:
        collate(args, job_list)
    return 0


if __name__ == "__main__":
    sys.exit(main())
