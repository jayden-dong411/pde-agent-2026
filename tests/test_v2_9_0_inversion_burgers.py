"""v2.9.0: alpha inversion with honest intervals, Burgers MF-VarDA (Gauss-Newton), rolling windows."""

import json
import math

import numpy as np
import pytest

from pde_agent import cli
from pde_agent.burgers_da import _window_obs, assimilate_burgers, low_fidelity, rolling
from pde_agent.da_exam import burgers_case, cole_hopf_coefficients, heat_case
from pde_agent.inversion import IDENTIFIED, cn_forward, invert_alpha, quasi_steady
from pde_agent.observation import relative_l2
from pde_agent.problem import PDEProblem

# --- the exams --------------------------------------------------------------------------------------------


def test_heat_case_noise_seed_keeps_the_truth():
    a = heat_case(seed=3, noise_seed=10)
    b = heat_case(seed=3, noise_seed=11)
    assert np.array_equal(a.amplitudes, b.amplitudes)
    assert not np.allclose(a.obs.values, b.obs.values)
    assert np.allclose(a.truth(a.obs.coords[:, 0], a.obs.times), b.truth(b.obs.coords[:, 0], b.obs.times))


def test_heat_case_read_window_and_guess():
    case = heat_case(seed=0, t_final=3.0, read_from=2.0, alpha_guess=0.1)
    assert case.obs.times.min() > 2.0 and case.obs.times.max() == pytest.approx(3.0)
    assert case.problem.coefficients["alpha"] == 0.1 and case.alpha == 0.05


def test_cole_hopf_truth_is_burgers():
    case = burgers_case(seed=1)
    x = np.linspace(0.0, 1.0, 9)
    k = np.arange(1, case.amplitudes.size + 1)
    u0 = np.sum(case.amplitudes[:, None] * np.sin(np.outer(k, math.pi * x)), axis=0)
    assert np.allclose(case.truth(x, np.zeros_like(x)), u0, atol=1e-8)
    # the PDE residual by central differences at interior points
    xs, t, h, dt = np.linspace(0.2, 0.8, 7), 0.3, 1e-4, 1e-5
    u = case.truth(xs, t + 0 * xs)
    ut = (case.truth(xs, t + dt + 0 * xs) - case.truth(xs, t - dt + 0 * xs)) / (2 * dt)
    up, um = case.truth(xs + h, t + 0 * xs), case.truth(xs - h, t + 0 * xs)
    res = ut + u * (up - um) / (2 * h) - case.nu * (up - 2 * u + um) / h**2
    assert np.max(np.abs(res)) < 1e-3 * max(1.0, np.max(np.abs(u)))
    assert np.allclose(case.truth(np.array([0.0, 1.0]), np.array([0.5, 0.5])), 0.0, atol=1e-10)


def test_cole_hopf_refuses_lost_precision():
    with pytest.raises(ValueError):
        cole_hopf_coefficients(np.array([30.0]), 0.01)


def test_burgers_case_model_error_and_lf_bias():
    case = burgers_case(seed=0, model_error=0.3, bias=0.5)
    assert case.problem.coefficients["nu"] == pytest.approx(case.nu * 1.3)
    assert case.lf_coefficients["nu"] == pytest.approx(case.nu * 1.3 * 1.5)
    assert not case.problem.has_exact()


# --- alpha inversion --------------------------------------------------------------------------------------


def test_cn_forward_decays_a_sine_mode():
    p = PDEProblem(kind="heat", domain=[(0.0, 1.0)], t_final=0.5, coefficients={"alpha": 0.05},
                   initial="sin(pi*x)", boundary_value="0")
    x, t = np.linspace(0, 1, 65), np.linspace(0, 0.5, 129)
    u = cn_forward(p, x, t, 0.05, np.sin(math.pi * x))
    exact = np.exp(-0.05 * math.pi**2 * 0.5) * np.sin(math.pi * x)
    assert np.max(np.abs(u[-1] - exact)) < 1e-4


def test_quasi_steady_is_the_linear_profile():
    case = heat_case(seed=0)
    x, t = np.linspace(0, 1, 33), np.array([0.0, 0.3])
    s = quasi_steady(case.problem.for_solver(), x, t, 0.05)
    assert np.allclose(s[1], 0.2 - 0.3 * x)


def test_invert_alpha_finds_alpha_with_an_interval():
    case = heat_case(seed=0, alpha_guess=0.1)
    inv = invert_alpha(case.problem, case.obs, points=41)
    assert inv.state == IDENTIFIED and not inv.near_steady
    assert inv.covers(0.05) and inv.covers(0.05, "fisher")
    assert abs(inv.alpha - 0.05) < 0.003
    lo, hi = inv.interval
    assert lo < inv.alpha < hi and hi / lo < 1.2 and all(inv.closed)
    assert inv.misfit < 1.5 and inv.inflate >= 1.0
    assert "α ≈" in inv.text()
    assert inv.u.shape == (inv.times.size, inv.x.size)
    assert relative_l2(inv.u, case.truth_on(inv.x, inv.times)) < 0.05


def test_near_steady_sampling_is_not_identified():
    case = heat_case(seed=0, alpha_guess=0.1, t_final=12.0, read_from=10.0)
    inv = invert_alpha(case.problem, case.obs, points=41)
    assert inv.near_steady and inv.state != IDENTIFIED
    assert any("近稳态采样，α 不可辨识" in r for r in inv.reasons)


def test_inversion_never_uses_the_exact_solution():
    p = PDEProblem(kind="heat", domain=[(0.0, 1.0)], t_final=0.5, coefficients={"alpha": 0.1},
                   exact="exp(-0.05*pi**2*t)*sin(pi*x)", initial="1.2*sin(pi*x)")
    case = heat_case(seed=0)
    obs = case.obs
    with_exact = invert_alpha(p, obs, points=21)
    data = p.to_dict()
    data["exact"] = None
    without = invert_alpha(PDEProblem.from_dict(data), obs, points=21)
    assert with_exact.alpha == pytest.approx(without.alpha)


def test_inversion_rejects_other_equations():
    case = burgers_case(seed=0)
    with pytest.raises(ValueError):
        invert_alpha(case.problem, case.obs)


# --- Burgers MF-VarDA and rolling windows -----------------------------------------------------------------


def test_burgers_lf_run():
    case = burgers_case(seed=0)
    view = case.problem.for_solver()
    times = np.linspace(0, 1, 9)
    x = np.linspace(0, 1, 17)
    lf = low_fidelity(view, times, 16, 0.06, view.fn("initial")(x, 0.0, 0.0))
    assert lf.u.shape == (9, 17) and np.all(np.isfinite(lf.u))
    assert np.allclose(lf.u[:, [0, -1]], 0.0)


def test_burgers_mfvar_beats_lf_with_a_perfect_model():
    case = burgers_case(seed=1)
    result = assimilate_burgers(case.problem, case.obs, case.lf_coefficients, {"nt": 128})
    score = case.score(result)["space_time"]
    lf_error = relative_l2(result.lf, case.truth_on(result.x, result.times))
    assert result.info["converged"] and score < 0.05 and score < 0.2 * lf_error
    assert result.obs_misfit < 1.5 and result.pde_residual < 1e-3


def test_rolling_windows_beat_one_window_when_the_model_is_off():
    case = burgers_case(seed=0, model_error=0.3)
    single = assimilate_burgers(case.problem, case.obs, case.lf_coefficients, {"nt": 256})
    roll = rolling(case.problem, case.obs, 4, case.lf_coefficients)
    assert roll.u.shape == single.u.shape and np.allclose(roll.times, single.times)
    assert case.score(roll)["space_time"] < case.score(single)["space_time"]
    assert roll.obs_misfit < single.obs_misfit
    assert roll.info["windows"] == 4 and len(roll.info["per_window"]) == 4
    assert sum(w["readings"] for w in roll.info["per_window"]) == len(case.obs)


def test_window_readings_are_split_once():
    case = burgers_case(seed=0)
    edges = np.linspace(0, 1, 5)
    counts = [len(_window_obs(case.obs, edges[w], edges[w + 1], w == 0)) for w in range(4)]
    assert sum(counts) == len(case.obs)
    assert _window_obs(case.obs, 0.0, 0.001, True) is None


def test_burgers_rejects_heat():
    case = heat_case(seed=0)
    with pytest.raises(ValueError):
        assimilate_burgers(case.problem, case.obs)


# --- command line -----------------------------------------------------------------------------------------


def test_cli_invert_demo(tmp_path, capsys):
    out = tmp_path / "inv.json"
    code = cli.main(["invert", "--demo", str(tmp_path / "d"), "--json", str(out)])
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["covers_truth"] and data["state"] == "identified"
    assert "95% 似然区间" in capsys.readouterr().out


def test_cli_assimilate_burgers_demo(tmp_path, capsys):
    out = tmp_path / "b.json"
    code = cli.main(["assimilate", "--demo", str(tmp_path / "b"), "--equation", "burgers", "--model-error", "0.3",
                     "--compare", "--json", str(out)])
    assert code == 0
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert [r["method"] for r in rows] == ["burgers_mfvar", "burgers_rolling"]
    assert rows[1]["true_error"] < rows[0]["true_error"]
    assert "滚动窗口" in capsys.readouterr().out
