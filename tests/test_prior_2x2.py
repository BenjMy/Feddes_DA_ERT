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


def test_forcing_study_reuses_the_biased_prior_with_new_references():
    from rhizo_scenarii.DA_scenarii_paper import load_scenario, PRIOR_TRUTH

    base = load_scenario("prior_2x2")["hetroot_Zb_Pb"]
    sc = load_scenario("forcing")
    assert sorted(sc) == ["hetroot_Zb_Pb_F1", "hetroot_Zb_Pb_F2"]
    for k, s in sc.items():
        assert s["per_mean"] == base["per_mean"] and s["per_sigma"] == base["per_sigma"]
        assert s["ref_scenario"] == PRIOR_TRUTH["het"]["ref"] + "_" + k[-2:]


def test_realistic_forcing_budget():
    import numpy as np
    from prepare_ref_scenario_paper import build_atmbc_realistic, FORCINGS

    for key, f in FORCINGS.items():
        t, v = build_atmbc_realistic(f["nb_of_days"], 3600, f["et_mm_day"], f["dose_mm"], f["dose_every_days"])
        v = np.asarray(v)
        assert len(t) == f["nb_of_days"] * 24
        n_doses = len(range(0, f["nb_of_days"], f["dose_every_days"]))
        assert np.isclose((v[v > 0] * 3600e3).sum(), n_doses * f["dose_mm"])
        # ET: f mm/day on the days without a dose hour in daylight (one dose hour removes a bit)
        assert abs(-(v[v < 0] * 3600e3).sum() / f["nb_of_days"] - f["et_mm_day"]) < 0.1 * f["et_mm_day"]
        night = (np.asarray(t) % 86400) / 3600 < 5
        assert (v[night] == 0).all()


def test_zroot_only_keeps_pcref_at_truth():
    from rhizo_scenarii.DA_scenarii_paper import load_scenario, PRIOR_TRUTH

    sc = load_scenario("zroot_only")
    assert len(sc) == 8 and list(sc)[0] == "hetroot_Zb_zonly_paper" and list(sc)[7] == "hetroot_Z04_zonly_F1L"
    for name, s in sc.items():
        assert s["listUpdateParm"] == ["St. var.", "ZROOT"]
        assert s["per_mean"][2] == [-5.0, -5.0] and s["per_sigma"][2] == [0.0, 0.0]
        forcing = name.rsplit("_", 1)[1]
        assert s["ref_scenario"] == PRIOR_TRUTH["het"]["ref"] + ("" if forcing == "paper" else "_" + forcing)
