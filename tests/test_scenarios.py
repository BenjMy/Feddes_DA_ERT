"""All DA scenarios of the paper pass pyCATHY's scenario validation."""
import pytest

pytest.importorskip("pyCATHY")

from pyCATHY.DA.scenario import validate_scenario  # noqa: E402
from rhizo_scenarii.DA_scenarii_paper import load_scenario  # noqa: E402

STUDIES = ["test", "sensitivity", "Feddes_UniRoots_scenarii", "Feddes_HetRoots_scenarii", "prior_2x2", "prior_z04", "forcing", "zroot_only",
           "Archie_Pert_scenarii", "noise", "freq", "damping"]
CASES = [(study, name) for study in STUDIES for name in load_scenario(study)]


@pytest.mark.parametrize("study,name", CASES, ids=[f"{s}-{n}" for s, n in CASES])
def test_scenario_is_valid(study, name):
    errors, _ = validate_scenario(load_scenario(study)[name], raise_on_error=False)
    assert not errors, errors


def n_feddes_rows(scenario):
    """Vegetation classes of the reference model: 2 in the het-root reference, 1 otherwise."""
    return 2 if "het_root" in scenario.get("ref_scenario", "") else 1


@pytest.mark.parametrize("study,name", CASES, ids=[f"{s}-{n}" for s, n in CASES])
def test_feddes_lists_match_vegetation_classes(study, name):
    sc = load_scenario(study)[name]
    errors, _ = validate_scenario(sc, raise_on_error=False, n_feddes_rows=n_feddes_rows(sc))
    assert not errors, errors
