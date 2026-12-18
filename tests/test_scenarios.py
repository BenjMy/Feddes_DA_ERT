"""All DA scenarios of the paper pass pyCATHY's scenario validation."""
import pytest

pytest.importorskip("pyCATHY")

from pyCATHY.DA.scenario import validate_scenario  # noqa: E402
from rhizo_scenarii.DA_scenarii_paper import load_scenario  # noqa: E402

STUDIES = ["test", "sensitivity", "Feddes_UniRoots_scenarii", "Feddes_HetRoots_scenarii",
           "Archie_Pert_scenarii", "noise", "freq", "damping"]
CASES = [(study, name) for study in STUDIES for name in load_scenario(study)]


@pytest.mark.parametrize("study,name", CASES, ids=[f"{s}-{n}" for s, n in CASES])
def test_scenario_is_valid(study, name):
    errors, _ = validate_scenario(load_scenario(study)[name], raise_on_error=False)
    assert not errors, errors
