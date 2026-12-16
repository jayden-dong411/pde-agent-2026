"""v3.0.0: the honest assimilation agent (PDEAgent.assimilate), its memory, and the 稀疏同化 web tab."""

import json

import numpy as np
import pytest

from pde_agent import cli
from pde_agent.agent import PDEAgent
from pde_agent.app import AppState, RequestError
from pde_agent.da_agent import (
    BUDGET,
    DONE,
    MODEL_MISMATCH,
    NO_VERDICT,
    OUT_OF_BUDGET,
    REQUEST_SENSOR,
    AssimilationMemory,
    assimilate_with_agent,
    lf_change,
)
from pde_agent.da_exam import burgers_case, heat_case
from pde_agent.identifiability import VERIFIED
from pde_agent.problem import PDEProblem


def test_coarse_lf_is_refined_until_verified():
    case = heat_case(seed=1)
    report = assimilate_with_agent(case.problem, case.obs, 0.1, 3, case.lf_coefficients, start_lf_n=4)
    assert report.state == VERIFIED and report.action == DONE
    assert [r.lf_n for r in report.rounds] == [4, 8]
    assert report.rounds[0].lf_change > 0.01
    assert case.score(report.result)["space_time"] < 0.1


def test_information_shortage_asks_for_a_sensor():
    case = heat_case(seed=1, kind="eccentric")
    report = assimilate_with_agent(case.problem, case.obs, 0.1, 3, case.lf_coefficients)
    assert report.state != VERIFIED and report.action == REQUEST_SENSOR
    assert report.recommendation is not None and report.recommendation.x > 0.3
    assert report.rounds[-1].lf_change <= 0.01  # the LF model had converged: refining would not help
    assert "信息不够" in report.text() or "信息" in report.text()


def test_budget_stops_the_refinement():
    case = heat_case(seed=0, kind="eccentric")
    report = assimilate_with_agent(case.problem, case.obs, 0.1, 1, case.lf_coefficients, start_lf_n=4)
    assert len(report.rounds) == 1 and report.action == OUT_OF_BUDGET
    assert report.recommendation is not None


def test_model_mismatch_is_named():
    case = heat_case(seed=0)
    data = case.problem.to_dict()
    data["coefficients"] = {"alpha": 0.15}  # the told diffusivity is three times the truth
    report = assimilate_with_agent(PDEProblem.from_dict(data), case.obs, 0.1, 3, {"alpha": 0.15})
    assert report.state != VERIFIED and report.action == MODEL_MISMATCH
    assert report.recommendation is None


def test_lf_change_shrinks_with_the_grid():
    case = heat_case(seed=2)
    opts = {"n": 64, "nt": 64}
    changes = [lf_change(case.problem, n, case.lf_coefficients, opts) for n in (4, 8, 16)]
    assert changes[0] > changes[1] > changes[2]


def test_memory_suggests_the_lf_grid(tmp_path):
    memory = AssimilationMemory(tmp_path / "a.jsonl")
    assert memory.suggest_lf_n("heat/1d/dirichlet", 6) is None
    case = heat_case(seed=1)
    assimilate_with_agent(case.problem, case.obs, 0.1, 3, case.lf_coefficients, memory=memory, start_lf_n=4)
    again = AssimilationMemory(tmp_path / "a.jsonl")  # read back from the file
    assert again.suggest_lf_n("heat/1d/dirichlet", 6) == 8
    assert again.suggest_lf_n("heat/1d/dirichlet", 30) is None  # far sparser or denser: no hint
    report = assimilate_with_agent(case.problem, case.obs, 0.1, 3, case.lf_coefficients, memory=again)
    assert report.memory_hint == 8 and report.rounds[0].lf_n == 8
    assert again.summary()["episodes"] == 2


def test_pdeagent_assimilate_keeps_its_own_memory(tmp_path):
    agent = PDEAgent(home=tmp_path)
    events = []
    agent.progress = events.append
    case = heat_case(seed=0)
    report = agent.assimilate(case.problem, case.obs, lf_coefficients=case.lf_coefficients, loso=False)
    assert (tmp_path / "assimilation.jsonl").exists()
    assert not (tmp_path / "experience.jsonl").exists()  # never mixed into the solve experience
    assert events and events[0]["stage"] in ("assimilate", "memory")
    assert report.result.u.shape == (65, 65)


def test_agent_never_sees_the_exact_solution():
    case = heat_case(seed=0)
    data = case.problem.to_dict()
    data["exact"] = "0*x"  # a wrong 'exact' must change nothing
    with_exact = assimilate_with_agent(PDEProblem.from_dict(data), case.obs, 0.1, 1, case.lf_coefficients, loso=False)
    plain = assimilate_with_agent(case.problem, case.obs, 0.1, 1, case.lf_coefficients, loso=False)
    assert np.allclose(with_exact.result.u, plain.result.u)


def test_burgers_switches_to_rolling_when_the_model_is_off():
    case = burgers_case(seed=0, model_error=0.3)
    report = assimilate_with_agent(case.problem, case.obs, 0.1, BUDGET, case.lf_coefficients)
    assert report.action == NO_VERDICT and report.state == "candidate"
    assert report.result.method == "burgers_rolling" and len(report.rounds) == 2
    exact = burgers_case(seed=1)
    report = assimilate_with_agent(exact.problem, exact.obs, 0.1, BUDGET, exact.lf_coefficients)
    assert report.result.method == "burgers_mfvar" and len(report.rounds) == 1


def test_report_json_round_trip():
    case = heat_case(seed=1, kind="eccentric")
    report = assimilate_with_agent(case.problem, case.obs, 0.1, 3, case.lf_coefficients)
    data = json.loads(json.dumps(report.to_dict(), default=float))
    assert data["action"] == REQUEST_SENSOR and data["recommendation"]["x"] > 0.3
    assert report.std().shape == report.result.u.shape


# --- web ------------------------------------------------------------------------------------------------


def _state(tmp_path):
    return AppState(PDEAgent(home=tmp_path), "deepseek", isolate=False)


def test_web_demo_and_simulated_sensor(tmp_path):
    state = _state(tmp_path)
    first = state.assimilate({"demo": {"layout": "eccentric", "seed": 1}})
    assert first["report"]["action"] == REQUEST_SENSOR and first["demo"]
    assert len(first["frames"]) >= 2 and len(first["x"]) == 65
    frame = first["frames"][-1]
    assert {"u", "lf", "std", "truth", "readings"} <= set(frame) and frame["readings"]
    x = first["report"]["recommendation"]["x"]
    second = state.assimilate({"demo": {"layout": "eccentric", "seed": 1}, "added": [x]})
    assert second["report"]["state"] == VERIFIED and len(second["sensors"]) == 7
    assert second["true_error"] < first["true_error"]


def test_web_user_data_has_no_truth(tmp_path):
    case = heat_case(seed=0)
    state = _state(tmp_path)
    out = state.assimilate({"source": "data", "csv": case.obs.to_csv(),
                            "problem": json.dumps({"problem": case.problem.to_dict(),
                                                   "lf": {"coefficients": case.lf_coefficients}})})
    assert not out["demo"] and "true_error" not in out and "truth" not in out["frames"][0]


def test_web_burgers_demo(tmp_path):
    out = _state(tmp_path).assimilate({"demo": {"equation": "burgers", "model_error": 0.3}})
    assert out["method"] == "burgers_rolling" and out["frames"][0]["std"] is None


@pytest.mark.parametrize("payload", [
    {"demo": {"layout": "nowhere"}},
    {"demo": {"sensors": 0}},
    {"demo": {}, "added": [1.5]},
    {"demo": {}, "tol": 5},
    {"demo": {}, "budget": 99},
    {"source": "data", "problem": "{", "csv": "x,t,value\n0.5,0.1,1"},
    {"source": "data", "problem": {"kind": "heat"}, "csv": ""},
])
def test_web_rejects_bad_requests(tmp_path, payload):
    with pytest.raises(RequestError):
        _state(tmp_path).assimilate(payload)


def test_page_has_the_tab():
    from importlib.resources import files

    html = files("pde_agent").joinpath("templates/app.html").read_text(encoding="utf-8")
    assert 'id="assim"' in html and "/api/assimilate" in html and 'href="#assim"' in html


# --- command line ---------------------------------------------------------------------------------------


def test_cli_assimilate_agent_demo(tmp_path, capsys):
    out = tmp_path / "rows.json"
    code = cli.main(["--home", str(tmp_path / "home"), "assimilate", "--demo", str(tmp_path / "d"), "--layout",
                     "eccentric", "--seed", "1", "--agent", "--add", "1", "--json", str(out)])
    assert code == 0
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert rows[0]["action"] == REQUEST_SENSOR and rows[1]["state"] == VERIFIED
    assert "请按建议补测" in capsys.readouterr().out


def test_agent_eval_has_no_false_verified_and_stays_in_budget():
    from pde_agent.da_eval import run_agent_eval

    s = run_agent_eval(seeds=range(1))["summary"]
    assert s["cases"] == 6 and s["false_verified"] == 0
    assert s["max_rounds"] <= s["budget"] and s["refined"] >= 1
    assert s["under_flagged"] == s["under"]
