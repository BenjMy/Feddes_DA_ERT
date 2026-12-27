# Feddes DA ERT

## Python package for ERT Data Assimilation within CATHY

### Dependencies

- pyCATHY
- resipy
- pygimli

### Installation and testing

* Create the conda env (python 3.10; installs pyCATHY from the `main` branch of
  [pycathy_wrapper](https://github.com/BenjMy/pycathy_wrapper), which includes the DA
  branch `feature/eta-assimilation-improvements`)

```{shell}
conda env update --file environment.yml --prune
```

* Or, in an existing env: `pip install -e ".[test]"`

* Run the scripts from `lib/` (e.g. `python run_rhizo_withDA_paper.py -study Archie_Pert_scenarii -sc 3 -nens 32`)

* Tests (no CATHY / pyGIMLi run, pyCATHY must be installed): `pytest`

* Smoke test on the workstation (CATHY + pyGIMLi, 2 members, study `test`): from `lib/`,
  `python smoke_test_da.py --open-loop`. It runs the DA and the open loop, reads the results
  back with `load_results`, checks them (ensemble size, finite states, parameters updated by
  the DA and frozen in open loop, RMSE table) and writes `smoke_test_report.json`.
  `simuDAlog.csv` is restored afterwards (`--keep-log` to keep the lines).

### Studies (`pip install -e ".[study]"`: da_diagnostics, SALib)

* **Ensemble size** (`lib/ensemble_size_study.py`): grid of N x seeds (+ open loops) of
  `run_rhizo_withDA_paper.py`, resumable; scores against the reference (rmse, spread/skill,
  coverage and CRPS of psi and sw from `da_diagnostics.scores`, parameter error in prior sd,
  posterior/prior sd, ERT RMSE, rejections, wall time) and the smallest N not worse than the
  largest N on any score (`da_diagnostics.compare.decide`, >= 3 paired seeds; fewer seeds:
  indicative, within `--tol`). Start with `--dry-run` for the grid and an estimated time.
  Outputs in `../data/ensemble_size/<study>_sc<sc>/` (metrics.csv, summary.md, ensemble_size.png).
* **Morris sensitivity** (`lib/sensitivity_morris.py`, replaces `run_rhizo_paper_sensitivity.py`):
  Feddes parameters + ic, bounds nominal +/- 2 sd of the scenario clipped to `per_bounds`, one
  CATHY run per sample (resumable), misfit on `--target sw|psi|ert` (ert = Archie + pyGIMLi
  forward of every sample). Outputs in `../data/sensitivity/morris_<ref>_T<n>/`.
* `run_rhizo_withDA_paper.py -seed n` seeds the prior sampling (once, before all parameters:
  it was re-seeded per parameter, which gave every parameter the same normal draws) and the DA.

### Changes for the current pyCATHY (DA branch)

* DA options go through `pyCATHY.DA.analysis.DAConfig` (`config=` of `run_DA_sequential`):
  `-damping` is `DAConfig.inflation`, `threshold_rejected` is a `DAConfig` field. pyCATHY
  defaults apply otherwise (e.g. `mask_bad_ert=True`: unusable ERT quadrupoles are dropped).
* Open loop (`-openLoop 1`): no flag in pyCATHY any more; the run uses a huge data error (1e99).
* `-dataErr` keeps its meaning (variance on the diagonal of R); pyCATHY now takes a standard
  deviation, so the script passes `sqrt(dataErr)`.
* Results: `results_io.load_results(simu)` reads the new backup (one file per attribute,
  states in `<project>_states.nc`) and the old single pickle of the 2023 runs.

---

### Licence

This is free software: you can redistribute it and/or modify it under the terms of the BSD 3-clause License. A copy of this license is provided in LICENSE.md.

### References