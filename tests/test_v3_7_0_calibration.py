"""v3.7.0: calibration of the three-state verdict (false-verified rate and its bound, verified recall, estimate
coverage, reliability, risk-coverage) and the verdict's time window, said out loud."""

import math

import numpy as np
import pytest

from pde_agent.verdict_calibration import (
    calibrate,
    confidence_order,
    reliability,
    risk_coverage,
    safe_threshold,
    upper_bound,
    verdict_window,
)

V, C, U = "verified", "candidate", "unverified"


def row(state, error, predicted, tol=0.1):
    return {"state": state, "error": error, "predicted": predicted, "tol": tol}


ROWS = [
    row(V, 0.02, 0.04),
    row(V, 0.12, 0.045),  # a false VERIFIED
    row(V, 0.03, 0.02),
    row(C, 0.05, 0.08),
    row(C, 0.15, 0.09),
    row(U, 0.30, 0.25),
    row(U, 0.04, 0.30),  # refused, but would have been fine
    row(U, None, None),  # no answer at all (a failed run)
]


def test_upper_bound_is_the_rule_of_three_for_zero_failures():
    assert upper_bound(0, 0) is None
    assert upper_bound(0, 9) == pytest.approx(1 - 0.05 ** (1 / 9), rel=1e-9)  # about 28%: 0/9 says little
    assert upper_bound(0, 133) < 0.023
    assert upper_bound(3, 3) == 1.0
    assert upper_bound(1, 100) > upper_bound(0, 100)


def test_calibrate_counts_rates_recall_and_estimate_coverage():
    c = calibrate(ROWS)
    assert c["cases"] == 8 and c["states"] == {V: 3, C: 2, U: 3}
    assert c["verified"] == 3 and c["false_verified"] == 1
    assert c["false_verified_rate"] == pytest.approx(1 / 3)
    assert c["false_verified_share"] == pytest.approx(1 / 8)
    assert c["false_verified_upper"] == pytest.approx(upper_bound(1, 3))
    good = [r for r in ROWS if r["error"] is not None and r["error"] <= 0.1]  # 4 cases within the tolerance
    assert c["good"] == len(good) == 4
    assert c["verified_recall"] == pytest.approx(2 / 4)
    assert c["candidate_good"] == 1 and c["refused_good"] == 1
    assert c["base_risk"] == pytest.approx(4 / 8)  # the failed run counts as missed
    # true / predicted: 0.5, 2.67, 1.5, 0.625, 1.67, 1.2, 0.133 -> <= 1: 3 of 7, <= 2: 6 of 7
    assert c["estimates"] == 7
    assert c["estimate_coverage"] == pytest.approx(3 / 7)
    assert c["estimate_coverage_safety"] == pytest.approx(6 / 7)
    op = c["operating_points"]
    assert op["verified"]["coverage"] == pytest.approx(3 / 8) and op["verified"]["risk"] == pytest.approx(1 / 3)
    assert op["verified_or_candidate"]["coverage"] == pytest.approx(5 / 8)
    assert op["verified_or_candidate"]["risk"] == pytest.approx(2 / 5)


def test_risk_coverage_answers_the_most_confident_first_and_the_oracle_is_a_floor():
    order = confidence_order(ROWS)
    states = [ROWS[k]["state"] for k in order]
    assert states == [V, V, V, C, C, U, U, U]
    assert [ROWS[k]["predicted"] for k in order[:3]] == [0.02, 0.04, 0.045]  # by predicted / tol inside a state
    assert ROWS[order[-1]]["predicted"] is None  # no estimate: last
    curve = risk_coverage(ROWS)
    assert curve["coverage"][-1] == 1.0 and curve["risk"][-1] == pytest.approx(4 / 8)
    assert curve["risk"][2] == pytest.approx(1 / 3)  # the "only VERIFIED" operating point is on the curve
    c = calibrate(ROWS)
    assert c["aurc_oracle"] <= c["aurc"] <= 1.0
    assert risk_coverage([])["aurc"] is None


def test_reliability_bins_and_the_safe_threshold():
    bins = reliability(ROWS)
    first = bins[0]  # predicted / tol in [0, 0.25): the 0.02 case
    assert first["cases"] == 1 and first["missed"] == 0
    mid = next(b for b in bins if b["from"] == 0.25)  # 0.4 and 0.45
    assert mid["cases"] == 2 and mid["missed"] == 1
    assert bins[-1].get("no_estimate") and bins[-1]["cases"] == 1
    assert sum(b["cases"] for b in bins) == len(ROWS)
    # sorted by predicted / tol: 0.2 ok, 0.4 ok, 0.45 missed -> 0.4
    assert safe_threshold(ROWS) == pytest.approx(0.4)
    assert safe_threshold([row(V, 0.5, 0.01)]) is None


def test_the_verdict_window_is_said_for_every_family():
    heat = verdict_window("heat", t_final=0.5)
    assert heat["from"] == 0.0 and heat["to"] == 0.5 and "整个时空场" in heat["text"]
    kol = verdict_window("kolmogorov", t0=1.0, t1=2.0, frames=11)
    assert "最后一个 4D-Var 窗口" in kol["text"] and "[1, 2]" in kol["text"]
    conv = verdict_window("convection", t0=27.75, t1=30.0, frames=10, total=40, share=0.25)
    assert "最后 25%" in conv["text"] and "10/40" in conv["text"]
    assert "全部读数帧" in verdict_window("convection", share=1.0)["text"]
    with pytest.raises(ValueError):
        verdict_window("wave")


def test_heat_calibration_set_is_reproducible_apart_from_the_exam_and_split_in_halves():
    from pde_agent.da_eval import SEEDS, heat_calibration_specs

    a, b = heat_calibration_specs(40), heat_calibration_specs(40)
    assert a == b
    assert {s["seed"] for s in a}.isdisjoint(set(SEEDS))
    assert {s["split"] for s in a} == {"tune", "test"}
    assert sum(s["split"] == "tune" for s in a) == 20
    assert len({(s["kind"], s["sensors"], s["noise"]) for s in a}) > 10  # really drawn, not one case repeated
    assert all(2 <= s["sensors"] <= 10 for s in a)


def test_run_calibration_on_a_few_heat_cases():
    from pde_agent.da_eval import run_calibration

    report = run_calibration(["heat"], {"heat": 6}, workers=1)
    part = report["families"]["heat"]
    assert len(part["cases"]) == 6
    r = part["cases"][0]
    assert r["state"] in (V, C, U) and r["error"] >= 0 and r["predicted"] > 0
    assert "整个时空场" in r["window"]["text"]
    s = part["summary"]
    assert s["all"]["cases"] == 6 and set(s["splits"]) == {"tune", "test"}
    assert s["all"]["false_verified"] == 0


def test_cli_calibration_prints_the_numbers(capsys):
    from pde_agent.cli import main

    assert main(["eval", "--da", "--calibration", "--family", "heat", "--cases", "4"]) == 0
    out = capsys.readouterr().out
    for text in ("假可信率", "95% 上界", "可信召回率", "误差估计覆盖率", "风险–覆盖曲线", "AURC", "判定时间窗"):
        assert text in out


def test_the_exams_report_regression_calibration():
    from pde_agent.da_eval import regression_calibration

    rows = [{"state": V, "error": 0.02, "predicted": 0.03}, {"state": C, "error": 0.2, "predicted": 0.08}]
    c = regression_calibration(rows, "error", 0.1)
    assert c["set"] == "regression" and c["false_verified"] == 0 and c["cases"] == 2


def test_the_agent_report_says_its_window():
    from pde_agent.da_agent import assimilate_with_agent
    from pde_agent.da_exam import heat_case

    case = heat_case(seed=0)
    report = assimilate_with_agent(case.problem, case.obs, 0.1, 3, case.lf_coefficients)
    assert report.window and report.window["to"] == pytest.approx(case.problem.t_final)
    assert "判定时间窗：整个时空场" in report.text()
    assert report.to_dict()["window"]["text"] == report.window["text"]


def test_kolmogorov_verdict_names_the_last_window():
    from pde_agent.kolmogorov_da import kolmogorov_verdict

    class R:
        obs_misfit = 1.0
        info = {"predicted": 0.1, "per_window": [{"misfit": 1.0}], "coverage": 0.2, "coverage_needed": 0.5,
                "last_window": {"t0": 1.0, "t1": 2.0, "frames": 11}}

    v = kolmogorov_verdict(R(), 0.5)
    assert v["state"] == V and v["window"]["from"] == 1.0 and v["window"]["frames"] == 11


h5py = pytest.importorskip("h5py")
SMALL = {"nx": 32, "ny": 17, "members": 12, "folds": 2}


@pytest.fixture(scope="module")
def conv_case(tmp_path_factory):
    from pde_agent.da_exam import convection_case
    from pde_agent.the_well import write_synthetic

    path = tmp_path_factory.mktemp("well") / "rayleigh_benard_Rayleigh_1e5_Prandtl_1.hdf5"
    write_synthetic(path, Ra=1e5, frames=97, nx=64, ny=33, out_ny=32, seed=3)
    return convection_case(str(path), 0, 18.0, 24.0, sensors=24)


def test_convection_windows_come_from_the_same_refits_and_leave_the_default_unchanged(conv_case):
    from pde_agent.convection_da import assimilate_convection, verdicts_by_window

    plain = assimilate_convection(conv_case.problem, conv_case.obs, "mf_enkf", SMALL, verify=True)
    multi = assimilate_convection(conv_case.problem, conv_case.obs, "mf_enkf",
                                  {**SMALL, "judge_shares": (0.5, 1.0)}, verify=True)
    vp, vm = plain.info["verdict"], multi.info["verdict"]
    # measuring more windows changes nothing about the default verdict
    assert vm["state"] == vp["state"]
    for key in ("predicted", "held_out_b", "consistency", "coverage"):
        assert (vm[key] is None and vp[key] is None) or vm[key] == pytest.approx(vp[key], rel=1e-12)
    assert "最后 25%" in vp["window"]["text"]
    windows = multi.info["windows"]
    assert set(windows) == {"0.25", "0.5", "1"}
    frames = [windows[k]["judged_frames"] for k in ("0.25", "0.5", "1")]
    assert frames[0] < frames[1] < frames[2] == windows["1"]["frames_total"]
    assert windows["1"]["judged_from"] == pytest.approx(float(multi.times[0]))
    by = verdicts_by_window(multi)
    assert set(by) == set(windows)
    assert by["0.25"]["state"] == vm["state"]
    assert "全部读数帧" in by["1"]["window"]["text"]
    assert all(v["state"] in (V, C, U) for v in by.values())
    assert verdicts_by_window(plain).keys() == {"0.25"}


def test_convection_rejects_a_window_outside_zero_one(conv_case):
    from pde_agent.convection_da import assimilate_convection

    with pytest.raises(ValueError):
        assimilate_convection(conv_case.problem, conv_case.obs, "mf_enkf", {**SMALL, "judge_shares": (1.5,)},
                              verify=True)
    assert math.isfinite(np.max(conv_case.obs.values))
