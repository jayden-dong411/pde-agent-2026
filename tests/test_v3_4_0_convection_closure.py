"""v3.4.0: a Smagorinsky eddy viscosity lets the coarse convection LF run at the true Ra without blowing up.
It is an option (``closure: "smagorinsky"``); the default stays the capped Ra, which was more accurate in every
synthetic comparison."""

import numpy as np
import pytest

from pde_agent.boussinesq import Channel
from pde_agent.convection_da import DEFAULTS, lf_channel, lf_closure, lf_ra
from pde_agent.problem import PDEProblem


def _problem(Ra):
    return PDEProblem(kind="rayleigh_benard", domain=[(0.0, 4.0), (0.0, 1.0)], boundary="channel", t_final=1.0,
                      components=("b", "u", "v", "p"), coefficients={"Ra": Ra, "Pr": 1.0, "bottom": 1.0, "top": 0.0})


def test_a_plain_coarse_model_blows_up_at_ra_1e8_and_the_eddy_viscosity_holds_it():
    times = np.arange(1, 161) * 0.25  # convection sets in near t = 15
    plain = Channel(64, 33, 1e8)
    with pytest.raises(FloatingPointError):
        plain.run(plain.perturbed((), 40), times)
    les = Channel(64, 33, 1e8, smagorinsky=0.17)
    states = les.run(les.perturbed((), 40), times)
    f = les.fields(states[-1])
    assert np.all(np.isfinite(f["b"])) and 0.02 < np.sqrt(np.mean(f["v"] ** 2)) < 1.0
    assert les.nut_max > 0


def test_off_means_the_plain_model():
    a, b = Channel(32, 17, 1e5), Channel(32, 17, 1e5, smagorinsky=0.0)
    sa = a.run(a.perturbed((), 3), [0.5])[-1]
    sb = b.run(b.perturbed((), 3), [0.5])[-1]
    assert np.array_equal(sa.b, sb.b) and np.array_equal(sa.w, sb.w)
    with pytest.raises(ValueError):
        Channel(32, 17, 1e5, smagorinsky=-1.0)


def test_eddy_terms_vanish_without_strain_and_conserve_heat():
    ch = Channel(32, 17, 1e7, smagorinsky=0.17)
    rest = ch.conduction()
    P = ch.streamfunction(rest.w)
    assert np.allclose(ch.eddy_viscosity(P), 0.0)  # no motion, no eddy viscosity
    rng = np.random.default_rng(0)
    nut = rng.uniform(0.0, 1e-3, (32, 17))
    f = rng.normal(size=(32, 17))
    f[:, 0] = f[:, -1] = 0.0
    div = ch._eddy(nut, f, ch.spectral(f))
    # interior total of a flux divergence = what leaves through the plates (here f = 0 at both plates)
    flux = 0.5 * (nut[:, 1:] + nut[:, :-1]) * (f[:, 1:] - f[:, :-1]) / ch.h
    assert np.isclose(np.sum(div[:, 1:-1] * ch.vol[1:-1]), np.sum(flux[:, -1] - flux[:, 0]), atol=1e-12)


def test_lf_closure_option():
    high, low = _problem(1e8), _problem(1e6)
    assert DEFAULTS["closure"] == "cap"
    assert lf_closure(low) is None and lf_ra(low) == 1e6 and lf_channel(low).cs == 0
    assert lf_closure(high) == "cap" and lf_ra(high) == 3e6 and lf_channel(high).cs == 0
    opts = {"closure": "smagorinsky"}
    ch = lf_channel(high, opts)
    assert lf_closure(high, opts) == "smagorinsky" and ch.Ra == 1e8 and ch.cs == DEFAULTS["smagorinsky"]
    assert lf_ra(high, opts) == 1e8
    with pytest.raises(ValueError):
        lf_closure(high, {"closure": "dns"})
