"""v4.0.0: from a description and a CSV file to a report. No language model here: ``ReferenceBrain`` answers with the form an
attentive reader would write, and ``Scripted`` with whatever a test needs."""

import copy
import json
import math

import numpy as np
import pytest

from pde_agent import cli
from pde_agent.agent import PDEAgent
from pde_agent.llm import LLMError
from pde_agent.report import payload, render
from pde_agent.study import FormError, Table, build, check_dimensions, plan_study, run_study
from pde_agent.study_fixtures import ReferenceBrain, fixtures, grade, run_study_eval, run_whole, simulate, summary

BY_NAME = {f.name: f for f in fixtures()}


class Scripted:
    provider = "scripted"

    def __init__(self, *forms):
        self.forms, self.seen = list(forms), []

    def complete_json(self, system, messages, schema, effort=None, example=None):
        self.seen.append([m["content"] for m in messages])
        return copy.deepcopy(self.forms.pop(0)), "{}"


def _plan(name, **changes):
    f = BY_NAME[name]
    return build({**copy.deepcopy(f.reference), **changes}, Table.read(f.csv), f.text)


def test_the_reference_forms_pass_their_own_exam():
    assert len(BY_NAME) == 20
    s = summary(run_study_eval(ReferenceBrain()))
    assert (s["right"], s["asked"], s["wrong"], s["failed"]) == (15, 5, 0, 0)


def test_units_are_converted_and_said():
    plan = _plan("copper-rod")
    assert plan.ready and plan.route == "lines"
    assert plan.problem.domain[0] == (0.0, 20.0) or list(plan.problem.domain[0]) == [0, 20]  # centimetres
    assert plan.obs.coords.max() == pytest.approx(15.0)  # the table is in millimetres
    assert any("mm" in line for line in plan.conversions)
    assert plan.problem.coefficients["alpha"] == pytest.approx(1.17)


def test_a_term_with_the_wrong_dimensions_is_sent_back():
    check_dimensions("u_t = a*u_xx + q", {"u": "K"}, {"a": "m^2/s", "q": "K/s"}, "m", "s")
    with pytest.raises(FormError, match="dimensions"):
        check_dimensions("u_t = a*u_xx + q", {"u": "K"}, {"a": "m/s", "q": "K/s"}, "m", "s")


def test_a_bad_form_goes_back_to_the_model_with_the_reason():
    f = BY_NAME["copper-rod"]
    bad = copy.deepcopy(f.reference)
    bad["coefficients"][0]["unit"] = "cm/s"
    brain = Scripted(bad, f.reference)
    plan = plan_study(brain, f.text, Table.read(f.csv))
    assert plan.ready and "dimensions" in brain.seen[1][-1]
    with pytest.raises(LLMError, match="3 次"):
        plan_study(Scripted(bad, bad, bad), f.text, Table.read(f.csv))


def test_what_was_not_said_is_asked_not_guessed():
    for name in ("no-boundary", "no-time", "unit-unclear", "two-speeds", "sensor-outside"):
        f = BY_NAME[name]
        plan = build(copy.deepcopy(f.reference), Table.read(f.csv), f.text)
        assert plan.questions and not plan.ready, name
        with pytest.raises(ValueError):
            run_study(plan, None)


def test_a_wrong_reading_is_not_graded_right():
    f = BY_NAME["copper-rod"]
    for change in ({"boundary": "neumann"}, {"domain": [{"lower": 0, "upper": 15}]}):
        assert not grade(f, _plan("copper-rod", **change))["ok"], change
    wrong = copy.deepcopy(f.reference)
    wrong["coefficients"][0]["value"] = 11.7
    assert not grade(f, build(wrong, Table.read(f.csv), f.text))["ok"]


@pytest.mark.parametrize("text,why", [("", "空"), ("1,2,3\n4,5,6", "表头"), ("x,t,v\n1,2", "格"), ("x,x,v\n1,2,3", "重名"), ("x,t,v\n", "表头")])
def test_a_broken_table_says_what_is_wrong(text, why):
    with pytest.raises(ValueError, match=why):
        Table.read(text)


def test_the_whole_way_and_its_report(tmp_path):
    row = run_whole(BY_NAME["heated-wire"], PDEAgent(home=tmp_path), 0)
    assert row["state"] == "verified" and row["error"] <= row["tol"]
    plan, _ = simulate(BY_NAME["heated-wire"], 0)
    report = run_study(plan, PDEAgent(home=tmp_path))
    data = payload(plan, report)
    assert data["state"] == "verified" and data["predicted"] <= data["tol"]
    page = render(plan, report)
    assert "可信" in page and "http" not in page.split("<body")[1].split("<script")[0]  # stands alone
    assert json.dumps(data, allow_nan=False)


def test_the_report_says_that_simulated_data_are_no_measurement(tmp_path):
    plan, _ = simulate(BY_NAME["heated-wire"], 0)
    plan.form["data_origin"] = "simulated"
    assert "不是实测" in render(plan, run_study(plan, PDEAgent(home=tmp_path)))


def test_text_from_outside_cannot_become_markup(tmp_path):
    plan, _ = simulate(BY_NAME["heated-wire"], 0)
    plan.title, plan.description = "</script><script>alert(1)</script>", "<img src=x onerror=alert(2)>"
    page = render(plan, run_study(plan, PDEAgent(home=tmp_path)))
    assert "<script>alert(1)" not in page and "<img src=x" not in page


# --- the ways in -------------------------------------------------------------------------------------------------------


@pytest.fixture
def with_brain(monkeypatch):
    real = cli._agent

    def agent(args):
        made = real(argparse_without_learning(args))
        made.brain = ReferenceBrain()
        return made

    def argparse_without_learning(args):
        args.learn = False
        return args

    monkeypatch.setattr(cli, "_agent", agent)


def test_command_line(tmp_path, capsys, with_brain):
    f = BY_NAME["heated-wire"]
    csv = tmp_path / "readings.csv"
    csv.write_text(simulate_csv(f), encoding="utf-8")
    out = tmp_path / "out"
    assert cli.main(["--home", str(tmp_path / "home"), "study", str(csv), f.text, "--report", str(out)]) == 0
    assert "判定：VERIFIED" in capsys.readouterr().out
    assert sorted(p.suffix for p in out.iterdir()) == [".html", ".json", ".npz"]
    f = BY_NAME["unit-unclear"]
    csv.write_text(f.csv, encoding="utf-8")
    assert cli.main(["--home", str(tmp_path / "home"), "study", str(csv), f.text, "--no-ask"]) == 3
    assert "秒还是分钟" in capsys.readouterr().out


def simulate_csv(fixture) -> str:
    """The fixture's table with values that obey its equation (one value column)."""
    plan, _ = simulate(fixture, 0)
    lines = fixture.csv.splitlines()
    return "\n".join([lines[0], *(",".join([*row.split(",")[:-1], f"{v:.6g}"]) for row, v in zip(lines[1:], plan.obs.values))])


def test_help_of_every_command_can_be_printed(capsys):
    """v2.9.0 to v3.13.0: a bare % in one help text made ``pde-agent --help`` crash."""
    for command in ([], ["study"], ["assimilate"], ["invert"], ["eval"], ["app"]):
        with pytest.raises(SystemExit) as stop:
            cli.main([*command, "--help"])
        assert stop.value.code == 0, command
    capsys.readouterr()


def test_web_api(tmp_path):
    from pde_agent.app import AppState, RequestError

    state = AppState(PDEAgent(home=tmp_path), "claude")
    state._brain_or_error = ReferenceBrain
    f = BY_NAME["heated-wire"]

    def finished(payload):
        job = state.jobs.get(state.study(payload)["job"]["id"])
        assert job.done_event.wait(60)
        return job

    done = finished({"description": f.text, "csv": simulate_csv(f)})
    assert done.state == "done" and done.result["state"] == "verified" and "<html" in done.result["report"]
    assert done.result["field"]
    q = BY_NAME["unit-unclear"]
    asked = finished({"description": q.text, "csv": q.csv}).result
    assert asked["questions"] and "report" not in asked
    for bad in ({}, {"description": "x"}, {"description": "x", "csv": "a,b\n1,2", "answers": "no"},
                {"description": "x", "csv": "a,b\n1,2", "seconds": 1}):
        with pytest.raises(RequestError):
            state.study(bad)


# --- budgets for every equation ----------------------------------------------------------------------------------------


def test_a_sensor_from_the_budget_makes_the_wave_verified(tmp_path):
    from pde_agent.da_budget import Budget, assimilate_on_budget, demo_measure
    from pde_agent.generic_exam import demo_case, shared_registry
    from pde_agent.da_agent import assimilate_with_agent

    case = demo_case("wave", 1, 4, "uniform")
    registry, equations = shared_registry()

    def run(obs, options):
        return assimilate_with_agent(case.problem, obs, 0.1, options=options, registry=registry, time_order=case.time_order,
                                     equations=equations)

    done = assimilate_on_budget(case.problem, case.obs, 0.1, Budget(None, 2), demo_measure(case), runner=run)
    assert done.state == "verified" and done.spent.sensors == len(done.added) == 1 and len(done.rounds) == 2
    report = done.as_report(case.problem, 0.1)
    assert report.state == "verified" and "预算：" in report.text() and len(report.rounds) == 2
    assert report.to_dict()["budget"]["added"] == done.added
    # nothing to measure with: it says where it would go, and stops
    alone = assimilate_on_budget(case.problem, case.obs, 0.1, Budget(None, 2), None, runner=run)
    assert alone.action == "request_sensor" and alone.next_step is not None and not alone.added
    assert alone.as_report(case.problem, 0.1).recommendation.x == pytest.approx(float(alone.next_step.where))


def test_web_budget(tmp_path):
    from pde_agent.app import AppState, RequestError

    state = AppState(PDEAgent(home=tmp_path), None)
    demo = {"source": "demo", "demo": {"equation": "heat", "layout": "eccentric", "sensors": 3, "seed": 1}, "tol": 0.1}
    got = state.assimilate({**demo, "sensor_budget": 2})
    budget = got["report"]["budget"]
    assert budget["spent"]["sensors"] == len(budget["added"]) == len(got["sensors"]) - 3 > 0
    # the same sensors, added by hand, give the same answer
    again = state.assimilate({**demo, "added": budget["added"]})
    assert again["true_error"] == pytest.approx(got["true_error"], rel=0.3) and again["sensors"] == got["sensors"]
    assert state.assimilate({**demo, "seconds": 60})["report"]["budget"]["budget"]["seconds"] == 60
    for bad in ({"seconds": "soon"}, {"seconds": -1}, {"sensor_budget": 99}):
        with pytest.raises(RequestError):
            state.assimilate({**demo, **bad})
    with pytest.raises(RequestError, match="自己的数据"):
        state.assimilate({"source": "data", "sensor_budget": 1, "csv": "x,t,value\n0.5,0.1,1", "problem": {
            "kind": "heat", "domain": [[0, 1]], "t_final": 0.5, "coefficients": {"alpha": 0.05}, "initial": "sin(pi*x)", "boundary_value": "0"}})


# --- mistakes of earlier versions --------------------------------------------------------------------------------------


@pytest.mark.parametrize("equation,coefficients,exact", [
    ("u_t = a*u_xx + q", {"a": 0.1, "q": 0.5}, lambda x: 0.5 / 0.2 * x * (1 - x)),
    ("u_t = a*u_xx - h*(u - c)", {"a": 0.1, "h": 0.4, "c": 2.0},
     lambda x: 2 - 2 * np.cosh(2 * (x - 0.5)) / math.cosh(1.0)),
])
def test_a_term_without_the_unknown_is_not_dropped(equation, coefficients, exact, tmp_path):
    """v3.10.0 to v3.13.0 left such a term out of the 1-D equation without a word."""
    from pde_agent.observation import ObservationSet
    from pde_agent.problem import PDEProblem

    p = PDEProblem(kind="study", domain=[(0, 1)], t_final=60.0, coefficients=coefficients, equation=equation, boundary_value="0", initial="0")
    xs, ts = np.linspace(0.15, 0.85, 5), np.linspace(10.0, 60.0, 6)
    X, T = np.meshgrid(xs, ts)
    noise = np.random.default_rng(0).normal(0, 0.005, X.size)
    # at these times the field has settled to the steady state, which the term alone keeps up
    late = T.ravel() >= 40
    obs = ObservationSet(X.ravel()[late][:, None], exact(X.ravel()[late]) + noise[late], T.ravel()[late], 0.005)
    r = PDEAgent(home=tmp_path).assimilate(p, obs, 0.1).result
    assert np.max(np.abs(r.u[-1] - exact(r.x))) < 0.03


def test_right_2d_equations_are_not_called_wrong():
    """v3.13.0 called 7 of 40 such cases wrong: the readings' own noise counted as evidence for more diffusion."""
    from pde_agent.plane_da import assimilate_plane

    for seed in (3, 4):
        plan, _ = simulate(BY_NAME["tracer-2d"], seed)
        assert assimilate_plane(plan.problem, plan.obs, 0.1).info["equation"].state != "wrong"
