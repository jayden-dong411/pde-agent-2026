"""v2.5.0: the agent looks for harder problems on its own and remembers the methods that worked."""

import json

import pytest
import sympy as sp
from test_jobs import call, server, wait  # noqa: F401  (server is a fixture)
from test_llm import GOOD, ScriptedClient

from pde_agent.agent import PDEAgent
from pde_agent.cli import main
from pde_agent.equations import operator_from_text
from pde_agent.explore import (
    MAX_TRIES, Notebook, _make, explore, problem_from_proposal, summary, text_problem, topic_state, topics,
)
from pde_agent.llm import PROPOSE_SCHEMA, ClaudeBrain, schema_errors
from pde_agent.problem import X, Y, T, parse_expr

TOPICS = {t.key: t for t in topics()}


@pytest.mark.parametrize("topic", topics(), ids=lambda t: t.key)
def test_every_rung_is_a_consistent_manufactured_problem(topic):
    for level in range(topic.max_levels):
        problem = _make(topic, level, 0)
        assert problem.has_exact() and problem.name == f"explore:{topic.key}:L{level + 1}"
        if problem.equation:  # an equation stated as text: the source is L(exact) for that text
            op = operator_from_text(problem.equation, problem.coefficients)
            residual = op.apply(problem.expr("exact"), problem.coefficients) - problem.expr("source")
            f = sp.lambdify((X, Y, T), residual, "numpy")
            assert abs(f(0.3, 0.0, 0.2)) < 1e-9
    # the knob turns one way: each rung differs from the one below
    labels = [topic.rung(i).label for i in range(topic.max_levels)]
    assert len(set(labels)) == len(labels)


def test_variants_differ_between_visits_but_not_between_runs():
    topic = TOPICS["poisson-frequency"]
    assert _make(topic, 2, 0).exact == _make(topic, 2, 0).exact
    assert _make(topic, 2, 0).exact != _make(topic, 2, 1).exact


def test_climbing_gallops_and_is_remembered(tmp_path):
    agent = PDEAgent(home=tmp_path)
    steps = list(explore(agent, 3, only=["poisson-frequency"]))
    assert [s.status for s in steps] == ["verified"] * 3
    assert all(s.method == "poisson.fd2" or s.method.startswith("poisson.") for s in steps)
    # an easy level doubles the jump: levels 1, 3, 7 instead of 1, 2, 3
    assert [s.level for s in steps] == [1, 3, 7]
    assert all(s.climbed for s in steps)

    book = json.loads((tmp_path / "explore.json").read_text(encoding="utf-8"))
    entry = book["topics"]["poisson-frequency"]
    assert entry["mastered"] == 6
    assert entry["levels"]["0"]["solved"]["method"] == "poisson.fd2" and entry["levels"]["0"]["solved"]["n"]
    # the episodes are in the experience memory, under the exploration's names
    names = [e["name"] for e in agent.memory.episodes]
    assert names == ["explore:poisson-frequency:L1", "explore:poisson-frequency:L3", "explore:poisson-frequency:L7"]

    # a new agent (a restart) carries on from the notebook
    again = PDEAgent(home=tmp_path)
    data = summary(again)
    row = next(r for r in data["topics"] if r["key"] == "poisson-frequency")
    assert row["mastered"] == 7 and row["levels_detail"][0]["method"] == "poisson.fd2"


def test_a_level_out_of_reach_becomes_stuck_until_the_methods_change(tmp_path):
    agent = PDEAgent(home=tmp_path)
    book = Notebook(tmp_path / "explore.json")
    book.topic("poisson-frequency")["mastered"] = 6  # k = 128 done; k = 256 needs more than n = 4096
    book.save()
    steps = list(explore(agent, 4, only=["poisson-frequency"]))
    assert [s.level for s in steps] == [8] * MAX_TRIES and all(s.status == "failed" for s in steps)
    state = topic_state(agent, Notebook(tmp_path / "explore.json"), TOPICS["poisson-frequency"], False)
    assert state["status"] == "stuck" and "第 8 级" in state["reason"]
    # a new method for the class (here: the methods seen at the failure no longer match) reopens it
    book = Notebook(tmp_path / "explore.json")
    book.level("poisson-frequency", 7)["methods"] = ["poisson.fd2"]
    book.save()
    assert topic_state(agent, Notebook(tmp_path / "explore.json"), TOPICS["poisson-frequency"], False)["status"] == "open"


def test_new_equations_wait_for_a_language_model(tmp_path):
    agent = PDEAgent(home=tmp_path)
    data = summary(agent)
    states = {r["key"]: r["status"] for r in data["topics"]}
    for key in ("reaction-diffusion", "convection-diffusion", "fisher-kpp", "viscous-burgers", "heat-2d"):
        assert states[key] == "needs_llm"
    assert list(explore(agent, 2, only=["reaction-diffusion"])) == []


def test_spreads_over_topics_least_visited_first(tmp_path):
    steps = list(explore(PDEAgent(home=tmp_path), 3))
    assert len({s.topic for s in steps}) == 3 and all(s.level == 1 for s in steps)


def test_learns_a_method_for_a_new_equation_and_then_reuses_it(tmp_path):
    client = ScriptedClient([{"code": GOOD, "test_solutions": [], "summary": "Crank-Nicolson 反应扩散"}])
    agent = PDEAgent(home=tmp_path, brain=ClaudeBrain(client=client))
    steps = list(explore(agent, 2, propose_new=0, only=["reaction-diffusion"]))
    assert steps[0].status == "verified", steps[0].message
    assert steps[0].learned == ["reaction_diffusion.crank_nicolson"]
    assert steps[1].status == "verified" and steps[1].level == 2 and not steps[1].learned  # remembered, not relearned
    assert len(client.calls) == 1
    row = next(r for r in summary(agent)["topics"] if r["key"] == "reaction-diffusion")
    assert row["levels_detail"][0]["learned"] == ["reaction_diffusion.crank_nicolson"]
    # without the model, a restarted agent still has the skill and goes on climbing
    later = list(explore(PDEAgent(home=tmp_path), 1, only=["reaction-diffusion"]))
    assert later[0].status == "verified" and later[0].method == "reaction_diffusion.crank_nicolson"


def proposal(**problem):
    base = {"kind": "heat", "equation": "", "domain": [{"lower": 0, "upper": 1}], "t_final": 0.5,
            "coefficients": [{"name": "alpha", "value": 0.3}], "source": "", "boundary": "dirichlet",
            "boundary_value": "", "initial": "", "initial_velocity": "", "exact": "cos(3*x)*exp(-t)", "notes": ""}
    return {"title": "热方程，新解", "why": "换一个解", "tol": 1e-4, "problem": {**base, **problem}}


def test_a_proposal_becomes_a_verifiable_problem(tmp_path):
    agent = PDEAgent(home=tmp_path)
    assert schema_errors(proposal(), PROPOSE_SCHEMA) == []
    problem, tol = problem_from_proposal(proposal(source="999"), agent.equations)
    # the source is computed from the exact solution, whatever the model wrote
    u = parse_expr("cos(3*x)*exp(-t)")
    expected = sp.diff(u, T) - 0.3 * sp.diff(u, X, 2)
    gap = sp.lambdify((X, T), problem.expr("source") - expected)
    assert abs(gap(0.3, 0.2)) < 1e-12 and tol == 1e-4

    new, _ = problem_from_proposal(proposal(kind="Allen-Cahn", equation="u_t = eps**2*u_xx + u - u**3 + f",
                                            coefficients=[{"name": "eps", "value": 0.1}],
                                            exact="0.5*sin(pi*x)*exp(-t)"), agent.equations)
    assert new.kind == "allen_cahn" and new.equation and new.has_exact()

    for bad, why in [(proposal(exact=""), "exact"), (proposal(kind="ode"), "PDE"),
                     (proposal(exact="1/(x - 0.5)"), "finite"),
                     (proposal(kind="mystery", equation="u_t = u_xxxx +"), "")]:
        with pytest.raises(ValueError, match=why or None):
            problem_from_proposal(bad, agent.equations)


def test_the_model_proposes_a_problem_after_the_ladders(tmp_path):
    client = ScriptedClient([proposal(exact=""), proposal()])  # the first is rejected and asked for again
    agent = PDEAgent(home=tmp_path, brain=ClaudeBrain(client=client))
    steps = list(explore(agent, 2, propose_new=1))
    assert [s.origin for s in steps] == ["ladder", "proposal"]
    assert steps[1].status == "verified" and steps[1].title == "热方程，新解"
    assert "exact" in client.calls[1]["messages"][0]["content"]  # told why the first one was rejected
    assert "Topics explored so far" in client.calls[0]["messages"][0]["content"]
    found = summary(agent)["found"]
    assert found[0]["status"] == "verified" and found[0]["method"].startswith("heat.")


def test_a_failed_proposal_is_a_step_not_a_crash(tmp_path):
    client = ScriptedClient([proposal(exact=""), proposal(exact="")])
    agent = PDEAgent(home=tmp_path, brain=ClaudeBrain(client=client))
    steps = list(explore(agent, 1, propose_new=1))
    assert steps[0].status == "failed" and "没法用" in steps[0].message


def test_text_problem_rejects_a_time_mismatch():
    with pytest.raises(ValueError):
        text_problem("foo", "u_t = u_xx + f", "sin(x)", [(0, 1)], None, {})


def test_cli_explore_and_show(tmp_path, capsys):
    assert main(["--home", str(tmp_path), "explore", "--steps", "2", "--only", "wave-frequency"]) == 0
    out = capsys.readouterr().out
    assert "✓ 波动方程" in out and "方法笔记：已掌握" in out
    assert main(["--home", str(tmp_path), "explore", "--show"]) == 0
    out = capsys.readouterr().out
    assert "需要大模型" in out and "wave.leapfrog" in out
    assert main(["--home", str(tmp_path), "explore", "--only", "nope"]) == 1


def test_web_explore_runs_as_a_job_and_updates_the_notebook(server):
    base, state = server()
    status, data = call(base + "/api/explore")
    assert status == 200 and data["mastered"] == 0 and len(data["topics"]) == len(TOPICS)
    status, data = call(base + "/api/explore", {"steps": 2})
    assert status == 200 and data["job"]["action"] == "explore"
    job = wait(base, data["job"]["id"])
    assert job["state"] == "done", job
    steps = job["result"]["steps"]
    assert [s["status"] for s in steps] == ["verified", "verified"]
    assert any(e["stage"] == "explore" for e in job["events"])
    assert job["result"]["summary"]["mastered"] == 2
    status, data = call(base + "/api/explore")
    assert data["mastered"] == 2
    status, stats = call(base + "/api/stats")
    assert stats["episodes"] == 2  # the server re-read the experience the job wrote
    assert call(base + "/api/explore", {"steps": 0})[0] == 400

def test_web_explore_with_learning_needs_a_key(server, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    base, _ = server()
    status, data = call(base + "/api/explore", {"steps": 1, "learn": True})
    assert status == 502 and "API key" in data["error"]
