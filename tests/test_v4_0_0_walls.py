"""v4.0.0: 2-D equations between walls: fixed values, given fluxes, insulated sides."""

import numpy as np
import pytest
import sympy as sp

from pde_agent.lines import read_equation
from pde_agent.plane_exam import judge_plane, random_specs, wrong_plane_case
from pde_agent.planes import PlaneModel, read_plane
from pde_agent.problem import PDEProblem, T, X, Y

EQUATION = "u_t = D*(u_xx + u_yy) + c*u_x + e1*u*u_y - r*u + f"
NUMBERS = {"D": 0.1, "c": 0.5, "e1": 0.7, "r": 0.3}


@pytest.mark.parametrize("walls, exact", [
    ({"x": ("value 1", "value 3"), "y": ("flux 0", "flux 0")}, "1 + x + exp(-t)*sin(pi*x/2)*cos(pi*y)"),
    ({"x": ("value 1", "value 3")}, "1 + x + exp(-t)*sin(pi*x/2)*cos(2*pi*y)"),  # periodic along y
    ({"y": ("value 1", "flux 2")}, "1 + 2*y + exp(-t)*sin(pi*y/2)*cos(pi*x)"),
    ({"y": ("flux 2", "value 1"), "x": ("flux 0", "flux 0")}, "1 + 2*(y - 1) + exp(-t)*cos(pi*y/2)*cos(pi*x)"),
])
def test_the_solver_against_exact_solutions(walls, exact):
    u = sp.sympify(exact, locals={"x": X, "y": Y, "t": T})
    c = NUMBERS
    f = sp.diff(u, T) - (c["D"] * (sp.diff(u, X, 2) + sp.diff(u, Y, 2)) + c["c"] * sp.diff(u, X) + c["e1"] * u * sp.diff(u, Y) - c["r"] * u)
    p = PDEProblem(kind="mine", domain=[(0, 2), (0, 1)], t_final=0.3, coefficients=c, equation=EQUATION, source=str(f), boundary="box",
                   walls=walls, initial=str(u.subs(T, 0)))
    spots = np.random.default_rng(0).random((50, 2)) * [2, 1]
    m = PlaneModel(p, read_plane(EQUATION, tuple(c)), 32)
    end = m.run(m.initial()[None, :, None], m.theta()[None], np.linspace(0, 0.3, 3), None, 40, watch=m.values(spots))[-1, 0, :, 0]
    assert np.max(np.abs(end - sp.lambdify((X, Y), u.subs(T, 0.3))(*spots.T))) < 1e-6


@pytest.mark.parametrize("walls, says", [
    ({"z": ("value 0", "value 0")}, "z|x|轴"), ({"x": ("value 0",)}, "."), ({"x": ("hot", "value 0")}, "."), ({}, ".")])
def test_walls_that_make_no_sense_are_refused(walls, says):
    with pytest.raises(ValueError, match=says):
        PDEProblem(kind="mine", domain=[(0, 1), (0, 1)], t_final=1.0, coefficients={"D": 0.1}, equation="u_t = D*(u_xx + u_yy)",
                   boundary="box", walls=walls, initial="0")


def test_a_plate_with_a_few_sensors_is_verified_and_a_wrong_one_is_not():
    spec = next(s for s in random_specs(6, ("plate_2d",), 61) if s["sensors"] >= 16)
    row = judge_plane(("right", "plate_2d", spec["index"], spec, 61, 0.1))
    assert row["error"] is None and row["true_error"] <= 0.1 and row["check"] != "wrong"
    index = next(k for k in range(10) if wrong_plane_case("no_loss", k, 61) is not None)
    wrong = judge_plane(("wrong", "no_loss", index, None, 61, 0.1))
    assert wrong["state"] != "verified"


def test_standing_terms_are_read_in_one_dimension():
    """v3.10.0 to v3.13.0 dropped a term without the unknown from the text of a 1-D equation."""
    assert "q" in read_equation("u_t = a*u_xx + q", ("a", "q")).names
    p = PDEProblem(kind="mine", domain=[(0, 1)], t_final=1.0, coefficients={"a": 0.1, "q": 0.5}, equation="u_t = a*u_xx + q",
                   boundary_value="0", initial="0")
    from pde_agent.equations import standing_part

    assert float(standing_part(p)) == pytest.approx(0.5)


def test_the_check_survives_large_values():
    """v3.13.0: in degrees Celsius the check's own trial runs with an extra u**3 blew up."""
    from pde_agent.observation import ObservationSet
    from pde_agent.plane_da import assimilate_plane

    w = 2 * np.pi
    p = PDEProblem(kind="mine", domain=[(0, 1), (0, 1)], t_final=0.5, coefficients={"D": 0.02}, equation="u_t = D*(u_xx + u_yy)",
                   boundary="periodic", initial="300 + 100*sin(2*pi*x)*cos(2*pi*y)")
    grid = np.array([(i / 5 + 0.05, j / 5 + 0.07) for i in range(5) for j in range(5)])
    times = np.linspace(0.1, 0.5, 5)
    xy, t = np.tile(grid, (5, 1)), np.repeat(times, 25)
    clean = 300 + 100 * np.exp(-2 * w**2 * 0.02 * t) * np.sin(w * xy[:, 0]) * np.cos(w * xy[:, 1])
    obs = ObservationSet(xy, clean + np.random.default_rng(1).normal(0, 1.0, clean.size), t, 1.0)
    check = assimilate_plane(p, obs, 0.1).info["equation"]
    assert check.state == "ok"
