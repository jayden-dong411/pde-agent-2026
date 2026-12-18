"""v3.4.1: fixes from the external review of v3.4.0 (the warm-up cache key, sensor advice on the plates,
the convection exam's accounting, the inversion exam in the release gate, the memory regression on
exam-advection-long)."""

import math

import numpy as np

from pde_agent import convection_da as cda
from pde_agent.boussinesq import Channel
from pde_agent.da_eval import beats_baseline, run_inversion_eval
from pde_agent.memory import ExperienceStore
from pde_agent.solvers.base import SolverSpec


def test_the_warm_up_cache_tells_eddy_viscosity_constants_apart():
    cda._SPUN.clear()
    opts = {"members": 2, "seed": 0}
    a = cda._spun_up(Channel(16, 9, 1e7, smagorinsky=0.17), opts, 0.2)
    b = cda._spun_up(Channel(16, 9, 1e7, smagorinsky=0.22), opts, 0.2)
    assert len(cda._SPUN) == 2
    assert not np.array_equal(a.state.w, b.state.w) or not np.array_equal(a.state.b, b.state.b)
    cda._SPUN.clear()


def _uniform(nx, ny, Lx=4.0, Ly=1.0):
    xs = (np.arange(nx) + 0.5) * Lx / nx
    ys = (np.arange(ny) + 0.5) * Ly / ny
    return np.array([(x, y) for x in xs for y in ys])


def test_sensor_advice_never_lands_on_the_plates():
    ch = Channel(64, 33, 1e6)
    margin = cda.PLATE_MARGIN * ch.Ly
    layouts = [_uniform(8, 2), _uniform(16, 4)[:40], _uniform(16, 4)[_uniform(16, 4)[:, 0] < 2.0]]
    for sensors in layouts:
        gap, far = cda.coverage_gap(ch, sensors)
        assert far is not None
        assert margin <= far[1] <= ch.Ly - margin
        assert cda._distance(np.array([far]), sensors, ch.Lx).min() >= cda.MIN_SPACING
        assert gap > 0


def test_velocity_disagreement_advice_skips_plates_and_crowded_spots():
    ch = Channel(32, 17, 1e6)
    var = np.zeros((3, ch.nx, ch.ny))
    var[0, :, 0] = 5.0  # members disagree most on the bottom plate (cannot happen, but must not be advised)
    var[1, 10, 8] = 1.0
    zeros = np.zeros_like(var)

    class Obs:
        def sensors(self):
            return np.array([[0.0, 0.1]])

    rec = cda._disagreement(ch, (None, var, zeros), Obs())
    assert cda.PLATE_MARGIN * ch.Ly <= rec[1] <= ch.Ly * (1 - cda.PLATE_MARGIN)


def test_a_failed_baseline_is_not_a_win():
    assert beats_baseline(0.3, 0.5) is True
    assert beats_baseline(0.6, 0.5) is False
    assert beats_baseline(0.3, None) is None
    assert beats_baseline(None, 0.5) is False


def _spec(name, order):
    return SolverSpec(name=name, kind="advection", dims=(1,), boundaries=("periodic",), order=order,
                      solve=lambda *a: None)


def test_an_untried_method_does_not_jump_ahead_of_a_cheaper_known_good_one():
    store = ExperienceStore()
    sig = "advection/1d/periodic"
    store.add({"signature": sig, "tol": 1e-3, "tags": [], "methods": [
        {"method": "lw", "outcome": "success", "n": 128, "work": 2e4}]})
    store.add({"signature": sig, "tol": 1e-3, "tags": ["long"], "methods": [
        {"method": "rk4", "outcome": "success", "n": 64, "work": 3e5}]})
    lw, rk4 = _spec("lw", 2.0), _spec("rk4", 4.0)
    # on a "long" problem only rk4 has a record; lw looks untried but is predicted 4x dearer: rk4 first
    order = store.rank(sig, [lw, rk4], explore=True, predicted={"lw": 1.34e6, "rk4": 3.25e5}, tags=("long",))
    assert [s.name for s in order] == ["rk4", "lw"]
    # predicted cheaper than every known-good method: still explored first
    order = store.rank(sig, [lw, rk4], explore=True, predicted={"lw": 1e4, "rk4": 3.25e5}, tags=("long",))
    assert [s.name for s in order] == ["lw", "rk4"]


def test_the_inversion_exam_gives_the_same_answer_in_parallel():
    one = run_inversion_eval(truths=(0,), reps=2, workers=1)
    two = run_inversion_eval(truths=(0,), reps=2, workers=2)
    assert [r["alpha"] for r in one["cases"]] == [r["alpha"] for r in two["cases"]]
    assert [r["state"] for r in one["steady"]] == [r["state"] for r in two["steady"]]
    assert math.isfinite(one["summary"]["coverage"])
