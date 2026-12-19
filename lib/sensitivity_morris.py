"""
Morris sensitivity of the rhizotron model to the Feddes parameters (and the initial condition).

Replaces run_rhizo_paper_sensitivity.py. One CATHY run per Morris sample (no DA), around a
reference model; the response is a noise-weighted misfit to the reference:

    --target sw    saturation at every node and output time (cheap)
    --target psi   pressure head
    --target ert   apparent resistivity of the ERT sequence (Archie + pyGIMLi forward of every
                   sample, as for the reference data: slow, workstation only)

    cd lib
    python sensitivity_morris.py --dry-run                      # problem, bounds, number of runs
    python sensitivity_morris.py --trajectories 24 --levels 6   # run (resumable) + analyse
    python sensitivity_morris.py --analyze-only --target ert

Bounds: nominal +/- k sd of the scenario (``per_nom``, ``per_sigma``; k = --k-sd, default 2),
clipped to the scenario's ``per_bounds``. ``ic`` (initial pressure head) is applied this time.

Outputs in ``--out`` (default ../data/sensitivity/morris_<ref>_T<trajectories>/):
problem.json, morris_samples.csv, misfit_<target>.csv, morris_Si_<target>.csv (mu, mu_star,
sigma, mu_star_conf), morris_<target>.png (mu* - sigma plane + ranked mu* with CI).
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PATH2PRJ = os.path.join(HERE, "..", "data")
PATH2REF = os.path.join(PATH2PRJ, "rhizo_models_paper")
FEDDES = ("PCANA", "PCREF", "PCWLT", "ZROOT", "PZ", "OMGC")


def get_cmd(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", default="model_uni_root_ArchiePert0_f1_noise5")
    p.add_argument("--study", default="sensitivity")
    p.add_argument("--scenario", default="uniroot_ic_ALL_FEDDES_noise5",
                   help="scenario giving the parameters, nominal values, sd and bounds")
    p.add_argument("--params", nargs="+", default=None, help="subset of the scenario's per_name")
    p.add_argument("--k-sd", type=float, default=2.0)
    p.add_argument("--zroot-max", type=float, default=0.45,
                   help="upper ZROOT bound (m): CATHY stops ('DECREASE ZROOT, TOO CLOSE TO THE "
                        "BOTTOM') when the roots reach the bottom of the 0.5 m rhizotron column")
    p.add_argument("--trajectories", type=int, default=24)
    p.add_argument("--levels", type=int, default=6)
    p.add_argument("--target", choices=["sw", "psi", "ert"], default="sw")
    p.add_argument("--noise", type=float, default=0.025, help="relative noise of the misfit (sw / psi)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--out", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--analyze-only", action="store_true")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# Problem and samples (pure: tested in tests/test_sensitivity_morris.py)
# --------------------------------------------------------------------------- #
def build_problem(scenario, params=None, k_sd=2.0, zroot_max=None):
    """SALib problem from a scenario: bounds = nominal +/- k_sd * sd, clipped to per_bounds
    (and ZROOT to zroot_max, which must stay above the bottom of the column)."""
    names = list(scenario["per_name"])
    params = params or names
    unknown = [p for p in params if p not in names]
    if unknown:
        raise ValueError(f"{unknown} not in the scenario's per_name {names}")
    bounds = []
    for p in params:
        i = names.index(p)
        nom, sd = float(scenario["per_nom"][i]), float(scenario["per_sigma"][i])
        lo, hi = nom - k_sd * sd, nom + k_sd * sd
        b = (scenario.get("per_bounds") or [None] * len(names))[i]
        if isinstance(b, dict):
            lo = max(lo, b.get("min", lo)) if b.get("min") is not None else lo
            hi = min(hi, b.get("max", hi)) if b.get("max") is not None else hi
        if p == "ZROOT" and zroot_max is not None and hi > zroot_max:
            print(f"warning: ZROOT upper bound {hi:g} clipped to {zroot_max:g} m")
            hi = zroot_max
        if not lo < hi:
            raise ValueError(f"empty range for {p}: [{lo}, {hi}]")
        bounds.append([lo, hi])
    return {"num_vars": len(params), "names": list(params), "bounds": bounds, "groups": None}


def check_same_design(out, samples, names):
    """Refuse to reuse a folder whose finished runs belong to another Morris design
    (other bounds, levels or seed): their outputs would be read as this design's."""
    f = os.path.join(out, "morris_samples.csv")
    if not os.path.isfile(f):
        return
    old = pd.read_csv(f, index_col=0)
    if list(old.columns) != list(names) or old.shape != samples.shape or not np.allclose(old.values, samples):
        raise ValueError(f"{out} holds runs of another Morris design: move it aside or pass --out")


def sample(problem, trajectories, levels, seed=1):
    from SALib.sample import morris as ms

    return ms.sample(problem, trajectories, num_levels=levels, seed=seed)


def sample_inputs(names, values, solution):
    """Feddes table (dict of lists) and initial pressure head of one sample."""
    feddes = {k: list(np.atleast_1d(solution[k])) for k in FEDDES if k in solution}
    ic = None
    for n, v in zip(names, values):
        if n == "ic":
            ic = float(v)
        elif n in FEDDES:
            feddes[n] = [float(v)] * max(1, len(feddes.get(n, [v])))
        else:
            raise ValueError(f"parameter {n} is not applied by this script (Feddes or ic only)")
    return feddes, ic


def weighted_misfit(sim, obs, noise):
    """sqrt(sum(((sim - obs) / (noise |obs|))^2)) over the finite values (shapes cut to the common length)."""
    sim, obs = np.asarray(sim, float).ravel(), np.asarray(obs, float).ravel()
    n = min(sim.size, obs.size)
    sim, obs = sim[:n], obs[:n]
    w = noise * np.abs(obs)
    ok = np.isfinite(sim) & np.isfinite(obs) & (w > 0)
    if not ok.any():
        return np.nan
    return float(np.sqrt(np.sum(((sim[ok] - obs[ok]) / w[ok]) ** 2)))


def analyze(problem, samples, y, levels):
    """Morris indices as a DataFrame (names as index), ranked by mu_star. Failed samples (NaN)
    make whole trajectories unusable: they are reported, not silently filled."""
    from SALib.analyze import morris as ma

    y = np.asarray(y, float)
    if np.isnan(y).any():
        raise ValueError(f"{int(np.isnan(y).sum())} samples have no response: rerun them before the analysis")
    si = ma.analyze(problem, np.asarray(samples), y, num_levels=levels, print_to_console=False)
    df = pd.DataFrame({k: si[k] for k in ("mu", "mu_star", "sigma", "mu_star_conf")}, index=problem["names"])
    df.index.name = "parameter"
    return df.sort_values("mu_star", ascending=False)


def plot(si, path, title=""):
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.scatter(si["mu_star"], si["sigma"], color="#1f6fb4")
    for n, r in si.iterrows():
        a1.annotate(n, (r["mu_star"], r["sigma"]), textcoords="offset points", xytext=(4, 4))
    m = max(si["mu_star"].max(), si["sigma"].max()) * 1.1
    a1.plot([0, m], [0, m], "k--", lw=0.8, alpha=0.5)
    a1.set(xlabel=r"$\mu^*$ (mean |EE|)", ylabel=r"$\sigma$ (EE)", title="importance vs interaction / nonlinearity")
    s = si.sort_values("mu_star")
    a2.barh(s.index, s["mu_star"], xerr=s["mu_star_conf"], color="#1f6fb4", alpha=0.8)
    a2.set(xlabel=r"$\mu^*$ (95 % CI)", title="ranking")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


# --------------------------------------------------------------------------- #
# Running (workstation)
# --------------------------------------------------------------------------- #
def sample_dir(out, i):
    return os.path.join(out, "samples", f"sample{i + 1}")


def is_done(path):
    return os.path.isfile(os.path.join(path, "output", "sw")) and os.path.isfile(os.path.join(path, "DONE"))


def prepare_samples(args, problem, samples, solution, out):
    """One copy of the reference project per sample, with its soil (Feddes) and ic files."""
    from pyCATHY.cathy_tools import CATHY

    import rhizo_tools

    ref_dir = os.path.join(PATH2REF, args.ref)
    base = CATHY(dirName=os.path.join(out, "base"), prj_name=args.ref, notebook=False)
    shutil.copytree(ref_dir, os.path.join(out, "base", args.ref), dirs_exist_ok=True)
    base.dem_parameters, base.parm, base.soil = solution["dem_parameters"], solution["parm"], solution["soil"]
    base.update_veg_map()
    paths = []
    for i, values in enumerate(samples):
        path = sample_dir(out, i)
        paths.append(path)
        if is_done(path):
            continue
        shutil.copytree(ref_dir, path, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.vtk"))
        for sub in ("output",):
            shutil.rmtree(os.path.join(path, sub), ignore_errors=True)
            os.makedirs(os.path.join(path, sub))
        feddes, ic = sample_inputs(problem["names"], values, solution)
        base.update_soil(PMIN=solution.get("pmin", -1e35), SPP_map=solution["SoilPhysProp"],
                         FP_map=rhizo_tools.feddes_table(feddes), filename=os.path.join(path, "input", "soil"),
                         verbose=False)
        if ic is not None:
            base.update_ic(INDP=solution["INDP"], IPOND=solution["IPOND"], WTPOSITION=solution["WTPOSITION"],
                           pressure_head_ini=ic, filename=os.path.join(path, "input", "ic"))
    return paths


def run_samples(paths, workers):
    import multiprocessing

    from pyCATHY.cathy_tools import subprocess_run_multi

    todo = [p for p in paths if not is_done(p)]
    print(f"{len(todo)} CATHY runs to do ({len(paths) - len(todo)} already done), {workers} workers", flush=True)
    cwd = os.getcwd()
    with multiprocessing.Pool(processes=workers) as pool:
        pool.map(subprocess_run_multi, todo)
    os.chdir(cwd)
    for p in todo:
        if os.path.isfile(os.path.join(p, "output", "sw")):
            open(os.path.join(p, "DONE"), "w").close()


def responses(args, paths, solution):
    """Misfit of every sample to the reference for args.target (NaN when the run failed)."""
    from pyCATHY.importers import cathy_outputs as out_CT

    ref_out = os.path.join(PATH2REF, args.ref, "output")
    if args.target == "ert":
        return ert_responses(args, paths, solution)
    if args.target == "sw":
        obs = out_CT.read_sw(os.path.join(ref_out, "sw"))[0].to_numpy()
        read = lambda p: out_CT.read_sw(os.path.join(p, "output", "sw"))[0].to_numpy()  # noqa: E731
    else:
        obs = out_CT.read_psi(os.path.join(ref_out, "psi")).to_numpy()
        read = lambda p: out_CT.read_psi(os.path.join(p, "output", "psi")).to_numpy()  # noqa: E731
    y = []
    for p in paths:
        try:
            sim = read(p)
            y.append(weighted_misfit(sim, obs, args.noise) if sim.shape == obs.shape else np.nan)
        except Exception:  # noqa: BLE001
            y.append(np.nan)
    return np.array(y)


def link_mesh_vtk(sample_path, ref_path):
    """A sample is a copy of the reference project under another name: give it the CATHY
    mesh file vtk/<sample>.vtk (the ERT mapping reads vtk/<project>.vtk; same mesh for all)."""
    dst = os.path.join(sample_path, "vtk", os.path.basename(sample_path) + ".vtk")
    if not os.path.isfile(dst):
        src = os.path.join(ref_path, "vtk", os.path.basename(ref_path) + ".vtk")
        shutil.copyfile(src, dst)
    return dst


# noise-free forwards (fwdNoiseLevel=0); "ERT" holds the earlier forwards with pyCATHY's
# default 5 % noise (noise_level was ignored), which must not be reused
ERT_DIR = "ERT_noise0"


def read_rhoa(path, pg):
    """rhoa of a pyGIMLi data file, copied while the DataContainer is alive
    (np.asarray(pg.load(f)["rhoa"]) returns an empty array: the container is freed first)."""
    data = pg.load(path)
    rhoa = np.array(data["rhoa"], dtype=float)
    if rhoa.size == 0:
        raise ValueError(f"no rhoa in {path}")
    return rhoa


def ert_responses(args, paths, solution):
    """ERT target: noise-free Archie + pyGIMLi forward of every sample, misfit to the noise-free
    forward of the reference (a copy in samples/reference), weighted by the reference noise level. Workstation only (needs the vtk outputs of the samples)."""
    import pygimli as pg

    from prepare_ref_scenario_paper import ERT_fwd_modelling_ref
    from pyCATHY.cathy_tools import CATHY

    import rhizo_tools

    path_inputs = os.path.join(HERE, "..", "inputs_rhizo")
    seq_pg = os.path.join(path_inputs, "sequences", "SequenceERT_Rhizo_71Elecs.shm")
    mesh_pg = os.path.join(path_inputs, "mesh", "BaseRhizo_light.msh")   # as rhizo_ref_scenario_paper.py
    mesh_vtk = os.path.join(path_inputs, "mesh", "BaseRhizo_light.vtk")
    ref_data = os.path.join(PATH2REF, "ERT_fwd_sol_rhizo", args.ref)
    n_times = len([f for f in os.listdir(ref_data) if f.startswith("ER_predicted_sol_t") and f.endswith(".data")])
    times = list(range(n_times))
    noise = float(solution.get("noise_level_ERT", 5)) / 100
    meta = {"data_type": "$ERT$", "forward_mesh_vtk_file": mesh_vtk, "data_format": "pygimli",
            "sequenceERT": os.path.join(path_inputs, "sequences", "ERT72.csv"), "instrument": "Syscal"}
    sc = {**solution, **meta, "pert_sigma_Archie": [0], "noise_level_ERT": 0}
    files = [f"ER_predicted_sol_t{i}.data" for i in times]
    nodes_modif = None

    def forward(project_path, out_ert):
        """Noise-free ERT forward of one project (skipped when every time is already there)."""
        nonlocal nodes_modif
        simu = CATHY(dirName=os.path.dirname(project_path), prj_name=os.path.basename(project_path),
                     notebook=False)
        link_mesh_vtk(project_path, os.path.join(PATH2REF, args.ref))
        if nodes_modif is None:  # same mesh for every sample: once
            _, nodes_modif = rhizo_tools.adjust_mesh_positionning(simu, mesh_OUT=mesh_vtk)
        sc["mesh_nodes_modif"] = nodes_modif
        folder = os.path.join(out_ert, simu.project_name)
        if not all(os.path.isfile(os.path.join(folder, f)) for f in files):
            ERT_fwd_modelling_ref(simu, sc, times, path_inputs, out_ert, seq_pg, mesh_pg, None, metaERT=meta)
        return [read_rhoa(os.path.join(folder, f), pg) for f in files]

    # reference without noise too: the reference data carry one noise realisation that would
    # add the same random term to every misfit. Forward a copy (the mapping writes into vtk/).
    ref_copy = os.path.join(os.path.dirname(paths[0]), "reference")
    if not os.path.isdir(ref_copy):
        shutil.copytree(os.path.join(PATH2REF, args.ref), ref_copy)
    obs = np.hstack(forward(ref_copy, os.path.join(ref_copy, ERT_DIR)))
    y = []
    for p in paths:
        try:
            sim = np.hstack(forward(p, os.path.join(p, ERT_DIR)))
            y.append(weighted_misfit(sim, obs, noise))
        except Exception as e:  # noqa: BLE001
            print(f"ERT forward failed for {p}: {type(e).__name__}: {e}")
            y.append(np.nan)
    return np.array(y)


def main(argv=None):
    args = get_cmd(argv)
    os.chdir(HERE)
    sys.path.insert(0, HERE)
    from rhizo_scenarii.DA_scenarii_paper import load_scenario

    scenario = load_scenario(args.study)[args.scenario]
    problem = build_problem(scenario, args.params, args.k_sd, args.zroot_max)
    # absolute: pyCATHY subprocess_run_multi chdirs inside the pool workers
    out = os.path.abspath(args.out or os.path.join(PATH2PRJ, "sensitivity", f"morris_{args.ref}_T{args.trajectories}"))
    os.makedirs(out, exist_ok=True)
    samples = sample(problem, args.trajectories, args.levels, args.seed)
    print(json.dumps(problem, indent=1))
    print(f"{len(samples)} samples = {args.trajectories} trajectories x ({problem['num_vars']} + 1) CATHY runs")
    if args.dry_run:
        return 0
    check_same_design(out, samples, problem["names"])
    with open(os.path.join(out, "problem.json"), "w") as f:
        json.dump({**problem, "args": vars(args)}, f, indent=2)
    pd.DataFrame(samples, columns=problem["names"]).rename_axis("sample").to_csv(
        os.path.join(out, "morris_samples.csv"))

    import pickle

    with open(os.path.join(PATH2REF, args.ref, args.ref + ".pkl"), "rb") as f:
        solution = pickle.load(f)
    paths = [sample_dir(out, i) for i in range(len(samples))]
    if not args.analyze_only:
        paths = prepare_samples(args, problem, samples, solution, out)
        run_samples(paths, args.workers)
    y = responses(args, paths, solution)
    pd.DataFrame({"misfit": y}).rename_axis("sample").to_csv(os.path.join(out, f"misfit_{args.target}.csv"))
    si = analyze(problem, samples, y, args.levels)
    si.to_csv(os.path.join(out, f"morris_Si_{args.target}.csv"))
    plot(si, os.path.join(out, f"morris_{args.target}.png"),
         f"Morris, {args.ref}, target {args.target}, {args.trajectories} trajectories")
    print(si.round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
