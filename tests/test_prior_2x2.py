"""prior_2x2_study: scenarios and job plan (no CATHY run)."""
import pytest

pytest.importorskip("pyCATHY")

import prior_2x2_study as p2  # noqa: E402
from rhizo_scenarii.DA_scenarii_paper import PRIOR_BIAS_SD, load_scenario  # noqa: E402


def test_eight_scenarios_same_width_biased_by_1p5_sd():
    sc = load_scenario("prior_2x2")
    assert len(sc) == 8
    for case in ("uni", "het"):
        uu, bb = sc[f"{case}root_Zu_Pu"], sc[f"{case}root_Zb_Pb"]
        assert uu["per_sigma"] == bb["per_sigma"]
        z_u, z_b = uu["per_mean"][1], bb["per_mean"][1]
        z_u, z_b, z_s = ([z] if not isinstance(z, list) else z for z in (z_u, z_b, uu["per_sigma"][1]))
        for u, b, s in zip(z_u, z_b, z_s):
            assert abs(b - u) == pytest.approx(PRIOR_BIAS_SD * s)
        assert uu["transf_type"] == [None, "log-ratio", "log-ratio"]


def test_jobs_enkf_first_and_open_loops_only_with_enkf():
    args = p2.get_cmd(["--methods", "esmda", "enkf", "--seeds", "1"])
    jl = p2.jobs(args)
    assert len(jl) == 16 and jl[0][2] == "enkf" and jl[-1][2] == "esmda"
    for _, _, method, argv in jl:
        assert argv[argv.index("--open-loop") + 1] == ("per-N" if method == "enkf" else "none")
        assert argv[argv.index("--out") + 1].endswith(method)


def test_dry_run(tmp_path):
    assert p2.main(["--dry-run", "--methods", "enkf", "--scenarios", "uniroot_Zu_Pu", "--out", str(tmp_path)]) == 0


def test_prior_z04_starts_both_classes_at_040():
    from rhizo_scenarii.DA_scenarii_paper import load_scenario, PRIOR_TRUTH

    sc = load_scenario("prior_z04")
    assert sorted(sc) == ["hetroot_Z04_Pb", "hetroot_Z04_Pu"]
    for s in sc.values():
        assert s["per_mean"][1] == [0.40, 0.40] and s["ref_scenario"] == PRIOR_TRUTH["het"]["ref"]
        assert all(b["max"] <= 0.45 for b in s["per_bounds"][1])
