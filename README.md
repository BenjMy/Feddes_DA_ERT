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