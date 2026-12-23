"""v3.8.0: compute and sensors on one budget: refine the LF model or add a sensor, whichever buys more."""

import math

import numpy as np
import pytest

from pde_agent.assimilate import DEFAULTS
from pde_agent.da_budget import (
    CONVECTION_PRIORS,
    MIN_GAIN,
    Budget,
    Option,
    Spent,
    assimilate_on_budget,
    choose,
    learned_ratio,
    price,
    reachable,
    refine_lookahead,
)
from pde_agent.da_eval import with_sensor
from pde_agent.da_exam import heat_case
from pde_agent.identifiability import VERIFIED, assess


def _measure(case):
    count = [0]

    def measure(obs, x):
        count[0] += 1
        return with_sensor(case, obs, float(x), added=count[0] - 1)

    return measure


def test_budget_shares_and_checks():
    b = Budget(10.0, 2)
    assert b.share(5.0, 0) == pytest.approx(0.5)
    assert b.share(1.0, 1) == pytest.approx(0.6)
    assert Budget(None, 2).share(100.0, 0) == pytest.approx(0.1)  # unlimited compute: nearly free
    for bad in (dict(seconds=0), dict(seconds=-1), dict(sensors=-1), dict(goal="fast")):
        with pytest.raises(ValueError):
            Budget(**{"seconds": None, "sensors": 0, **bad})


def test_price_and_choose_take_the_most_gain_per_budget_share():
    b, spent = Budget(10.0, 2), Spent(seconds=8.0)
    opts = price([Option("refine", 0.05, 1.0, 0, 32), Option("sensor", 0.04, 1.0, 1, 0.3),
                  Option("refine", 0.01, 5.0, 0, 64)], 0.1, b, spent)
    assert opts[0].gain == pytest.approx(math.log(2)) and opts[0].share == pytest.approx(0.1)
    assert not opts[2].affordable  # 5 s, only 2 left
    assert choose(opts) is opts[0]  # log 2 / 0.1 beats log 2.5 / 0.6
    assert choose(opts, "sensors") is opts[1]
    assert choose(opts, "rules", refine_needed=True) is opts[0]
    assert choose(opts, "rules", refine_needed=False) is opts[1]
    flat = price([Option("sensor", 0.0999, 1.0, 1, 0.3)], 0.1, b, Spent())
    assert flat[0].gain < MIN_GAIN and choose(flat) is None
    out = price([Option("sensor", 0.05, 1.0, 1, 0.3)], 0.1, b, Spent(sensors=2))
    assert not out[0].affordable and choose(out) is None
    with pytest.raises(ValueError):
        choose(opts, "random")


def test_refine_lookahead_tracks_the_refined_verdict():
    case = heat_case(seed=2, kind="eccentric", sensors=4)
    opts = {**DEFAULTS, "lf_n": 4}
    result, verdict, _ = assess(case.problem, case.obs, 0.1, case.lf_coefficients, opts)
    ahead = refine_lookahead(case.problem, case.obs, result, 8, case.lf_coefficients, opts, 0.1)
    _, refined, _ = assess(case.problem, case.obs, 0.1, case.lf_coefficients, {**DEFAULTS, "lf_n": 8})
    assert ahead < verdict.evidence.predicted  # a coarse LF background inflates the prior the verdict uses
    assert ahead == pytest.approx(refined.evidence.predicted, rel=0.2)


def test_reachable_falls_with_more_sensors():
    case = heat_case(seed=1, kind="eccentric", sensors=6)
    result, verdict, judged = assess(case.problem, case.obs, 0.1, case.lf_coefficients)
    now = verdict.evidence.predicted
    one, three = reachable(judged, result.u, case.obs, 1), reachable(judged, result.u, case.obs, 3)
    assert three <= one < now
    assert reachable(judged, result.u, case.obs, 0) == pytest.approx(now)


def test_the_agent_refines_then_adds_a_sensor_and_ends_verified():
    case = heat_case(seed=1, kind="eccentric", sensors=6)
    report = assimilate_on_budget(case.problem, case.obs, 0.1, Budget(None, 3), _measure(case), case.lf_coefficients,
                                  start_lf_n=4)
    assert report.state == VERIFIED and report.action == "done"
    assert 1 <= report.spent.sensors <= 3 and len(report.added) == report.spent.sensors
    assert report.lf_n > 4  # the coarse LF was worth refining first
    kinds = [o.kind for r in report.rounds for o in r.options]
    assert "refine" in kinds and "sensor" in kinds
    assert case.score(report.result)["space_time"] <= 0.1
    text = report.text()
    assert "预算" in text and "每份预算的收益" in text
    d = report.to_dict()
    assert d["spent"]["sensors"] == report.spent.sensors and d["rounds"][0]["options"]


def test_without_a_way_to_read_sensors_it_recommends_one():
    case = heat_case(seed=0, kind="uniform", sensors=2)
    report = assimilate_on_budget(case.problem, case.obs, 0.1, Budget(None, 3), None, case.lf_coefficients)
    assert report.action == "request_sensor" and report.spent.sensors == 0
    assert report.next_step is not None and report.next_step.kind == "sensor"
    assert report.next_step.expected < report.predicted


def test_goal_verified_keeps_sensors_that_cannot_make_it_verified():
    case = heat_case(seed=0, kind="uniform", sensors=6)  # stays CANDIDATE (predicted ~0.07 > 0.05) whatever is done
    keep = assimilate_on_budget(case.problem, case.obs, 0.1, Budget(None, 3, "verified"), _measure(case),
                                case.lf_coefficients, start_lf_n=4)
    spend = assimilate_on_budget(case.problem, case.obs, 0.1, Budget(None, 3, "error"), _measure(case),
                                 case.lf_coefficients, start_lf_n=4)
    assert keep.state != VERIFIED and keep.spent.sensors == 0
    assert any(r.reach is not None and r.reach > 0.05 for r in keep.rounds)
    assert spend.spent.sensors > 0 and spend.predicted < keep.predicted


def test_learned_ratio_moves_from_the_prior_toward_what_was_seen():
    class Mem:
        episodes = [{"signature": "s", "budget_actions": [{"kind": "refine", "before": 0.4, "after": 0.04}] * 6}]

    assert learned_ratio(None, "refine") == CONVECTION_PRIORS["refine"]
    r = learned_ratio(Mem(), "refine", "s")
    assert 0.1 < r < CONVECTION_PRIORS["refine"]
    assert learned_ratio(Mem(), "refine_holes", "s") == CONVECTION_PRIORS["refine_holes"]
    assert learned_ratio(Mem(), "refine", "other") == CONVECTION_PRIORS["refine"]
    assert learned_ratio(Mem(), "sensor", "s") == CONVECTION_PRIORS["sensor"]


def test_memory_keeps_what_each_action_bought(tmp_path):
    from pde_agent.da_agent import AssimilationMemory

    memory = AssimilationMemory(tmp_path / "a.jsonl")
    case = heat_case(seed=1, kind="eccentric", sensors=6)
    assimilate_on_budget(case.problem, case.obs, 0.1, Budget(None, 2), _measure(case), case.lf_coefficients,
                         start_lf_n=4, memory=memory)
    again = AssimilationMemory(tmp_path / "a.jsonl")
    actions = again.episodes[-1]["budget_actions"]
    assert actions and {a["kind"] for a in actions} <= {"refine", "sensor"}
    assert all(a["before"] > 0 and a["after"] > 0 for a in actions)


def test_budget_eval_row_and_policies():
    from pde_agent.da_eval import budget_heat_row, budget_summary

    spec = {"group": "under", "kind": "eccentric", "sensors": 6, "seed": 1}
    rows = [budget_heat_row(spec, p) for p in ("schedule", "rules", "sensors")]
    assert all(not r["false_verified"] for r in rows)
    assert rows[2]["refined"] == 0  # sensors only never refines
    s = budget_summary(rows, ("schedule", "rules", "sensors"))
    assert set(s) == {"schedule", "rules", "sensors"} and s["schedule"]["cases"] == 1


def test_cli_demo_on_a_budget(tmp_path, capsys):
    from pde_agent.cli import main

    code = main(["--home", str(tmp_path / "home"), "assimilate", "--demo", str(tmp_path / "d"), "--layout",
                 "eccentric", "--seed", "1", "--agent", "--sensor-budget", "2"])
    assert code == 0
    out = capsys.readouterr().out
    assert "预算：计算 不限，传感器 2 个" in out and "隐藏真值打分" in out


def test_an_answer_without_an_error_estimate_spends_no_sensors():
    """v4.0.0: every equation can be given a budget; Burgers has no verdict, so nothing says what a sensor would buy."""
    from pde_agent.da_exam import burgers_case

    case = burgers_case(seed=0)
    done = assimilate_on_budget(case.problem, case.obs, 0.1, Budget(None, 1), lambda obs, where: pytest.fail("no sensor was due"))
    assert done.state == "candidate" and done.spent.sensors == 0 and "误差估计" in "".join(done.reasons)
    with pytest.raises(ValueError):
        assimilate_on_budget(case.problem, case.obs, 0.1, Budget(None, 1), policy="sensors")


h5py = pytest.importorskip("h5py")


@pytest.fixture(scope="module")
def conv_case(tmp_path_factory):
    from pde_agent.da_exam import convection_case
    from pde_agent.the_well import write_synthetic

    path = tmp_path_factory.mktemp("well") / "rayleigh_benard_Rayleigh_1e5_Prandtl_1.hdf5"
    write_synthetic(path, Ra=1e5, frames=97, nx=64, ny=33, out_ny=32, seed=3)
    return convection_case(str(path), 0, 18.0, 24.0, sensors=12)


def test_convection_on_a_budget_prices_refining_and_a_hole_sensor(conv_case, monkeypatch):
    import pde_agent.da_budget as db

    monkeypatch.setattr(db, "CONVECTION_MAX_N", 64)  # keep the test to 32 -> 64
    count = [0]

    def measure(obs, p):
        count[0] += 1
        return conv_case.with_sensor(obs, p, seed=count[0])

    report = assimilate_on_budget(conv_case.problem, conv_case.obs, None, Budget(None, 1), measure,
                                  options={"members": 12, "folds": 2}, start_lf_n=32)
    assert report.rounds and report.rounds[0].lf_n == 32
    first = report.rounds[0]
    if first.state != VERIFIED:
        by = {o.kind: o for o in first.options}
        assert "sensor" in by and "refine" in by  # holes: both on offer, refining at the smaller measured ratio
        ratio = CONVECTION_PRIORS["refine" if first.covered else "refine_holes"]
        assert by["refine"].expected == pytest.approx(first.predicted * ratio)
        assert by["refine"].seconds == pytest.approx(first.seconds * db.REFINE_GROWTH["rayleigh_benard"])
        assert report.spent.sensors <= 1
    assert all(r.lf_n <= 64 for r in report.rounds)
    assert np.isfinite(report.result.b).all()
