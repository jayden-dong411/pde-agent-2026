"""v3.13.0: any smooth 2-D equation or small system on a periodic box: solver, assimilation, verdict, page and commands."""

import json
import math

import numpy as np
import pytest

from pde_agent import PDEAgent
from pde_agent.observation import ObservationSet, relative_l2
from pde_agent.plane_da import Posterior, assimilate_plane, equation_of, solve, wavevectors
from pde_agent.plane_exam import EQUATIONS, WRONG, _that_matter, demo_plane, plane_case, random_specs, wrong_plane_case
from pde_agent.planes import PlaneModel, converged_plane, interpolation, read_plane
from pde_agent.problem import PDEProblem

BOX = [(0.0, 1.0), (0.0, 1.0)]


def problem(equation, initial, coefficients, t_final=0.5, **more):
    return PDEProblem(kind=more.pop("kind", "mine"), domain=more.pop("domain", BOX), t_final=t_final, initial=initial,
                      coefficients=coefficients, boundary="periodic", equation=equation, **more)


def run(p, size=32, substeps=8, levels=9):
    model = PlaneModel(p, equation_of(p), size)
    at = np.linspace(0.0, p.t_final, levels)
    out = model.run(model.initial()[None, :, None], model.theta()[None], at, None, substeps)[:, 0, :, 0]
    return model, at, out.reshape(levels, model.fields, size, size)


# --- reading the equation ---------------------------------------------------------------------------------


def test_reads_one_equation_and_a_system():
    one = read_plane("u_t = D*(u_xx + u_yy) - c*u_x + r*u*(1 - u)", ("D", "c", "r"))
    assert one.components == ("u",) and set(one.names) == {"D", "c", "r"}
    two = read_plane(EQUATIONS["gray_scott"], ("A", "B", "F", "k"), ("u", "v"))
    assert len(two.rhs) == 2 and set(two.names) == {"A", "B", "F", "k"}


@pytest.mark.parametrize("text, names, components, says", [
    ("u_t = D*u_xx; v_t = v_xx", ("D",), None, "1 个未知量"),
    ("D*u_xx = u_t", ("D",), None, "形式"),
    ("u_t = D*u_xxx", ("D",), None, "u_xxx"),
    ("u_t = u; u_t = v", (), ("u", "v"), "两次"),
    ("u_t = v_xx + f; v_t = u", (), ("u", "v"), "源项"),
    ("u_t = u_x*u_xx", ("u_x",), None, "不能叫"),
])
def test_says_what_is_wrong_with_the_text(text, names, components, says):
    with pytest.raises(ValueError, match=says):
        read_plane(text, names, components)


def test_the_text_is_never_evaluated_as_code():
    with pytest.raises(ValueError):
        read_plane("u_t = __import__('os').system('true')", ())


# --- the solver --------------------------------------------------------------------------------------------


def test_linear_equation_is_exact():
    p = problem("u_t = D*(u_xx + u_yy) - c*u_x - d*u_y", "sin(2*pi*(x + 2*y))", {"D": 0.01, "c": 0.7, "d": -0.4})
    model, at, out = run(p, 16, 1)
    for t, u in zip(at, out[:, 0]):
        true = math.exp(-0.01 * 5 * 4 * math.pi**2 * t) * np.sin(2 * math.pi * (model.X + 2 * model.Y - (0.7 - 0.8) * t))
        assert np.max(np.abs(u - true)) < 1e-12


def test_box_that_is_no_unit_square():
    p = problem("u_t = D*(u_xx + u_yy)", "cos(pi*(x - 1)/2)*sin(2*pi*(y + 1)/3)", {"D": 0.1}, domain=[(1.0, 5.0), (-1.0, 2.0)])
    model, at, out = run(p, 16, 1)
    decay = math.exp(-0.1 * ((math.pi / 2) ** 2 + (2 * math.pi / 3) ** 2) * 0.5)
    assert np.max(np.abs(out[-1, 0] - decay * out[0, 0])) < 1e-12


def laplacian(u, h):
    return (sum(np.roll(u, s, a) for a in (0, 1) for s in (-1, 1)) - 4 * u) / h**2


@pytest.mark.parametrize("family", ["fisher_kpp_2d", "gray_scott"])
def test_agrees_with_finite_differences_and_another_time_stepper(family):
    """A reference that shares no code with the solver: second-order differences and scipy's Runge-Kutta, extrapolated."""
    from scipy.integrate import solve_ivp

    if family == "gray_scott":
        c, t = {"A": 0.004, "B": 0.002, "F": 0.04, "k": 0.06}, 2.0
        start = "0.6 + 0.1*sin(2*pi*x)*cos(2*pi*y); 0.3 + 0.1*cos(2*pi*(x + y))"

        def rhs(u, v, h):
            react = u * v**2
            return (c["A"] * laplacian(u, h) - react + c["F"] * (1 - u),
                    c["B"] * laplacian(v, h) + react - (c["F"] + c["k"]) * v)
    else:
        c, t = {"D": 0.01, "r": 3.0}, 0.4
        start = "0.4 + 0.2*sin(2*pi*x)*cos(2*pi*y)"

        def rhs(u, h):
            return (c["D"] * laplacian(u, h) + c["r"] * u * (1 - u),)

    p = problem(EQUATIONS[family], start, c, t, components=("u", "v") if family == "gray_scott" else None)
    ours = run(p, 32, 8, 2)[2][-1]
    q, coarse = ours.shape[0], []
    for n in (32, 64):
        x = np.arange(n) / n
        X, Y = np.meshgrid(x, x)
        u0 = np.concatenate([fn(X, Y, 0.0).ravel() for fn in p.initial_fields()])

        def f(_, z, n=n):
            return np.concatenate([a.ravel() for a in rhs(*z.reshape(q, n, n), 1 / n)])

        z = solve_ivp(f, (0, t), u0, method="DOP853", rtol=1e-9, atol=1e-11).y[:, -1].reshape(q, n, n)
        coarse.append(z[:, :: n // 32, :: n // 32])
    reference = (4 * coarse[1] - coarse[0]) / 3
    assert np.max(np.abs(ours - reference)) < 2e-5


def test_halving_the_step_gains_four_orders():
    p = problem("u_t = D*(u_xx + u_yy) + r*(u - u^3)", "0.5*sin(2*pi*x)*cos(2*pi*y)", {"D": 0.01, "r": 20.0}, 0.5)
    fine = run(p, 24, 256, 2)[2][-1]
    errors = [np.max(np.abs(run(p, 24, k, 2)[2][-1] - fine)) for k in (32, 64)]
    assert 10 < errors[0] / errors[1] < 25


def test_grid_and_step_are_chosen_by_measuring():
    p = problem("u_t = D*(u_xx + u_yy) + r*u*(1 - u)", "0.5 + 0.3*sin(2*pi*x)", {"D": 0.005, "r": 3.0})
    model, substeps, change = converged_plane(p, equation_of(p), np.linspace(0, 0.5, 9), 1e-4)
    assert model.size <= 32 and change <= 1e-4
    with pytest.raises(ValueError, match="没有收敛|没收敛"):
        q = problem("u_t = D*(u_xx + u_yy) - u*u_x", "sin(2*pi*x)", {"D": 1e-5}, 1.0)
        converged_plane(q, equation_of(q), np.linspace(0, 1, 9), 1e-4, sizes=(16, 24, 32))


def test_interpolation_is_exact_for_resolved_waves():
    at = np.array([0.013, 0.5, 0.987])
    u = np.cos(2 * math.pi * 3 * np.arange(16) / 16)
    assert np.allclose(interpolation(16, at) @ u, np.cos(2 * math.pi * 3 * at))


def test_only_periodic_boxes():
    p = PDEProblem(kind="mine", domain=BOX, t_final=0.1, initial="x*(1-x)*y*(1-y)", coefficients={"D": 1.0}, boundary_value="0",
                   equation="u_t = D*(u_xx + u_yy)")
    obs = ObservationSet(np.array([[0.2, 0.3], [0.6, 0.7]]), np.array([0.1, 0.2]), np.array([0.1, 0.1]), 0.01)
    with pytest.raises(ValueError, match="周期"):
        assimilate_plane(p, obs)


# --- initial data as an array ------------------------------------------------------------------------------


def test_array_initial_data_equals_the_formula():
    s = np.linspace(0, 1, 33)  # both ends of the box are in the array
    X, Y = np.meshgrid(s, s)
    text = "0.5 + 0.2*sin(2*pi*x)*cos(4*pi*y)"
    array = 0.5 + 0.2 * np.sin(2 * np.pi * X) * np.cos(4 * np.pi * Y)
    c, eq = {"D": 0.01, "r": 2.0}, EQUATIONS["fisher_kpp_2d"]
    a, b = run(problem(eq, text, c))[2], run(problem(eq, array, c))[2]
    assert relative_l2(b, a) < 1e-3
    again = PDEProblem.from_dict(json.loads(json.dumps(problem(eq, array, c).to_dict())))
    assert np.allclose(run(again)[2], b)


def test_array_initial_data_of_a_system():
    s = np.linspace(0, 1, 17)
    X, Y = np.meshgrid(s, s)
    both = np.stack([0.5 + 0.1 * np.sin(2 * np.pi * X), 0.3 + 0.1 * np.cos(2 * np.pi * Y)])
    p = problem(EQUATIONS["gray_scott"], both, {"A": 0.002, "B": 0.001, "F": 0.04, "k": 0.06}, 1.0, components=("u", "v"))
    model = PlaneModel(p, equation_of(p), 16)
    u, v = model.initial().reshape(2, 16, 16)
    assert np.allclose(u, 0.5 + 0.1 * np.sin(2 * np.pi * model.X), atol=2e-3)
    assert np.allclose(v, 0.3 + 0.1 * np.cos(2 * np.pi * model.Y), atol=2e-3)


# --- the fit -------------------------------------------------------------------------------------------------


def test_posterior_is_the_textbook_one():
    rng = np.random.default_rng(1)
    J, d, k = rng.normal(size=(12, 20)), rng.normal(size=12) * 3, np.arange(1.0, 21.0)
    post = solve(J, d, k, (1.5,))[0]
    assert isinstance(post, Posterior)
    prior = np.diag((post.s * k**-1.5) ** 2)
    S = J @ prior @ J.T + np.eye(12)
    assert np.allclose(post.w, prior @ J.T @ np.linalg.solve(S, d))
    assert np.allclose(post.root @ post.root.T, prior - prior @ J.T @ np.linalg.solve(S, J @ prior))
    assert post.score == pytest.approx(float(d @ np.linalg.solve(S, d) + np.linalg.slogdet(S)[1]))


def test_one_wavevector_of_each_pair():
    k = {tuple(v) for v in wavevectors(8)}
    assert len(k) == 98 and all((-a, -b) not in k for a, b in k)


@pytest.fixture(scope="module")
def transport():
    case = demo_plane("convection_diffusion_2d", seed=1)
    return case, assimilate_plane(case.problem, case.obs, lf_coefficients=case.lf_coefficients)


def test_beats_low_fidelity_and_interpolation(transport):
    case, result = transport
    error = case.score(result)["space_time"]
    interp = assimilate_plane(case.problem, case.obs, method="interp")
    lf = assimilate_plane(case.problem, case.obs, method="lf", lf_coefficients=case.lf_coefficients)
    assert error < 0.1 and error < 0.5 * case.score(interp)["observed"] and error < 0.5 * case.score(lf)["space_time"]


def test_the_evidence_is_complete_and_the_std_is_honest(transport):
    case, result = transport
    info = result.info
    assert info["equation"].ok and 0.5 < info["held_out"]["ratio"] < 1.5 and info["numerics"]["total"] < 1e-3
    inside = np.abs(result.u - case.truth) <= 3 * result.std
    assert np.mean(inside) > 0.95


def test_the_advised_sensor_helps(transport):
    case, result = transport
    advice = result.info["advice"]
    assert advice["spread_after"] < result.info["spread"]
    obs = case.with_sensor(case.obs, (advice["x"], advice["y"]))
    assert len(obs.sensors()) == len(case.obs.sensors()) + 1
    more = assimilate_plane(case.problem, obs, lf_coefficients=case.lf_coefficients, options={"question": False})
    assert more.info["spread"] < result.info["spread"]


def test_the_truth_never_reaches_the_answer(transport):
    case, result = transport
    data = case.problem.to_dict()
    data["exact"] = "1000*sin(2*pi*x)"
    again = assimilate_plane(PDEProblem.from_dict(data), case.obs, lf_coefficients=case.lf_coefficients, options={"question": False})
    assert np.allclose(again.u, result.u)


def test_a_component_that_is_never_read(tmp_path):
    case = plane_case({"family": "gray_scott", "seed": 21000, "kind": "grid", "sensors": 25, "noise": 0.01, "decay": 2.4,
                       "coefficients": {"A": 0.0035, "B": 0.00175, "F": 0.032, "k": 0.06}, "t_final": 4.0,
                       "background_error": 0.4, "bias": 0.6, "reach": 2})
    report = PDEAgent(home=tmp_path).assimilate(case.problem, case.obs, lf_coefficients=case.lf_coefficients)
    assert report.state == "verified", report.text()
    assert case.score(report.result)["components"][0] < 0.1  # u was inferred from v
    assert "u 没有读数" in report.text()
    json.dumps(report.to_dict(), allow_nan=False)


# --- wrong equations --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["no_transport_2d", "no_reaction_2d"])
def test_a_missing_term_is_pointed_out(kind, tmp_path):
    kept, _ = _that_matter(kind, 1, 5)
    case, change = wrong_plane_case(kind, kept[0], 5)
    assert change >= 0.1
    report = PDEAgent(home=tmp_path).assimilate(case.problem, case.obs, lf_coefficients=case.lf_coefficients)
    assert report.state == "unverified" and report.equation.state == "wrong", report.text()


def test_a_wrong_speed_is_named_with_the_right_value(tmp_path):
    case = demo_plane("convection_diffusion_2d", told="off")
    report = PDEAgent(home=tmp_path).assimilate(case.problem, case.obs)
    assert report.state == "unverified" and report.action == "model_mismatch"
    first = report.equation.suspects[0]
    assert first.name == "c" and first.stated + first.amplitude == pytest.approx(0.8, rel=0.1)


def test_what_is_only_done_in_one_dimension_says_so(tmp_path):
    case = demo_plane("fisher_kpp_2d")
    with pytest.raises(ValueError, match="一维"):
        PDEAgent(home=tmp_path).assimilate(case.problem, case.obs, unknown=["r"])


# --- the exam's own rules ----------------------------------------------------------------------------------------


def test_cases_are_random_but_repeatable():
    a, b = random_specs(3, seed=1), random_specs(3, seed=1)
    assert a == b and a != random_specs(3, seed=2)
    assert {k[0] for k in WRONG.values()} <= set(EQUATIONS)


def test_the_gate_fails_on_a_false_verified():
    from pde_agent.plane_exam import plane_summary

    row = {"part": "right", "kind": "fisher_kpp_2d", "state": "verified", "true_error": 0.05, "beats": True, "error": None,
           "check": "ok", "seconds": 1.0, "lf": 1.0, "interp": 1.0, "observed_error": 0.05}
    good = [row, {**row, "kind": "gray_scott"}]
    assert plane_summary(good, 0.1)["failures"] == []
    assert any("假可信" in f for f in plane_summary([*good, {**row, "true_error": 0.2}], 0.1)["failures"])
    wrong = {"part": "wrong", "kind": "no_cubic", "state": "verified", "true_error": 0.05, "check": "ok", "error": None, "seconds": 1.0}
    assert any("判可信" in f for f in plane_summary([*good, wrong], 0.1)["failures"])


# --- the page and the command line ----------------------------------------------------------------------------------


def test_web_json(tmp_path):
    from pde_agent.app import AppState

    state = AppState(PDEAgent(home=tmp_path), "deepseek")
    out = state.assimilate({"source": "demo", "demo": {"equation": "convection_diffusion_2d", "sensors": 36, "seed": 1},
                            "added": [[0.31, 0.47]]})
    json.dumps(out, allow_nan=False)
    assert out["kind"] == "plane" and out["components"] == ["u"] and len(out["sensors"]) == 37
    assert len(out["frames"][0]["fields"]["u"]["truth"]) == 32 and out["frames"][0]["t"] == 0
    assert out["report"]["recommendation"] is None or out["report"]["recommendation"]["y"] is not None


def test_web_takes_the_users_own_2d_data(tmp_path):
    from pde_agent.app import AppState, RequestError

    case = demo_plane("convection_diffusion_2d", seed=1)
    state = AppState(PDEAgent(home=tmp_path), "deepseek")
    mine = {**case.problem.to_dict(), "kind": "my_river"}
    payload = {"source": "data", "problem": json.dumps({"problem": mine}), "csv": case.obs.to_csv()}
    out = state.assimilate(payload)
    assert out["report"]["state"] == "verified" and "true_error" not in out
    with pytest.raises(RequestError, match="一维"):
        state.assimilate({**payload, "candidates": "u_t = D*u_xx"})


def test_command_line(tmp_path, capsys):
    from pde_agent.cli import main

    folder = tmp_path / "demo"
    common = ["--demo", str(folder), "--equation", "convection_diffusion_2d", "--seed", "1"]
    assert main(["--home", str(tmp_path / "home"), "assimilate", *common, "--compare", "--out", str(tmp_path / "a.npz")]) == 0
    assert "通用二维同化" in capsys.readouterr().out
    with np.load(tmp_path / "a.npz") as saved:
        assert saved["u"].shape[1:] == (1, 64, 64)
    assert main(["--home", str(tmp_path / "home"), "assimilate", str(folder / "problem.json"), "--obs", str(folder / "sensors.csv"),
                 "--agent"]) == 0
    assert "VERIFIED" in capsys.readouterr().out
