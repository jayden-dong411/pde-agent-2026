"""v3.6.0: the 稀疏同化 tab shows the assimilation as a process: per-frame forecast / correction / analysis and
spread for convection, curves over time, the 1-D space-time picture, and the alpha likelihood curve."""

import numpy as np
import pytest

from pde_agent.agent import PDEAgent
from pde_agent.app import AppState


def _state(tmp_path):
    return AppState(PDEAgent(home=tmp_path, remember=False), "deepseek", isolate=False)


def test_heat_demo_sends_space_time_curves_and_readings(tmp_path):
    out = _state(tmp_path).assimilate({"demo": {"layout": "eccentric", "seed": 1}})
    st, c = out["st"], out["curves"]
    assert len(st["t"]) == len(st["u"]) == len(st["lf"]) == len(st["std"]) == len(st["truth"])
    assert len(st["u"][0]) == len(out["x"])
    assert np.all(np.diff(st["t"]) > 0)
    assert len(c["t"]) == len(c["std"]) == len(c["error"]) == len(c["error_lf"])
    assert len(c["misfit_t"]) == len(c["misfit"]) and min(c["misfit"]) >= 0
    # the assimilation beats the low-fidelity model it starts from (the demo's whole point)
    assert np.median(c["error"]) < np.median(c["error_lf"])
    assert len(out["points"]) == out["readings"] and all(len(p) == 3 for p in out["points"])
    # the old per-frame keys stay for anything that read them
    assert {"u", "lf", "std", "truth", "readings"} <= set(out["frames"][-1])


def test_user_data_never_carries_the_truth(tmp_path):
    import json

    from pde_agent.da_exam import heat_case

    case = heat_case(seed=0)
    out = _state(tmp_path).assimilate({"source": "data", "csv": case.obs.to_csv(),
                                       "problem": json.dumps({"problem": case.problem.to_dict(),
                                                              "lf": {"coefficients": case.lf_coefficients}})})
    assert "truth" not in out["st"] and "error" not in out["curves"]


def test_inversion_demo_draws_the_likelihood(tmp_path):
    out = _state(tmp_path).assimilate({"demo": {"equation": "inversion", "seed": 0}})
    assert out["kind"] == "inversion" and out["demo"]
    inv = out["inversion"]
    curve, grid = np.array(out["curve"]), np.array(out["grid"])
    assert curve.min() == pytest.approx(0.0, abs=1e-9) and grid.size == curve.size
    lo, hi = inv["interval"]
    assert lo < inv["alpha"] < hi
    zoom = out["zoom"]
    assert zoom["grid"][0] < lo and zoom["grid"][-1] > hi
    zc = np.array(zoom["curve"])
    assert zc.min() >= -1e-6 and zc[0] > zoom["level"] and zc[-1] > zoom["level"]
    assert out["covers_truth"] == (lo <= out["true_alpha"] <= hi)
    assert len(out["st"]["u"]) == len(out["st"]["truth"]) and len(out["points"]) == out["readings"]


def test_steady_inversion_demo_is_flagged(tmp_path):
    out = _state(tmp_path).assimilate({"demo": {"equation": "inversion", "seed": 0, "steady": True}})
    assert out["inversion"]["near_steady"] and out["inversion"]["state"] != "identified"
    assert out.get("zoom") is None or isinstance(out["zoom"], dict)


@pytest.fixture(scope="module")
def convection(tmp_path_factory):
    pytest.importorskip("h5py")
    from pde_agent.da_exam import convection_case
    from pde_agent.the_well import write_synthetic

    path = tmp_path_factory.mktemp("well") / "rayleigh_benard_Rayleigh_1e5_Prandtl_1.hdf5"
    write_synthetic(path, Ra=1e5, frames=97, nx=64, ny=33, out_ny=32, seed=3)
    case = convection_case(str(path), 0, 18.0, 24.0, sensors=16)
    report = PDEAgent(home=tmp_path_factory.mktemp("home"), remember=False).assimilate(
        case.problem, case.obs, None, 1, None, {"nx": 32, "ny": 17, "members": 12, "folds": 2})
    return case, report


def test_convection_page_replays_every_frame(convection):
    from pde_agent.app import da_report_json_convection

    case, report = convection
    page = da_report_json_convection(report, case.obs, case)
    frames = page["frames"]
    assert len(frames) == np.unique(case.obs.times).size
    f = frames[-1]
    for key in ("b", "v", "fb", "fv", "db", "dv", "spread", "lf_b", "lf_v", "truth_b", "truth_v", "readings"):
        assert key in f, key
    b, fb, db = (np.array(f[k]) for k in ("b", "fb", "db"))
    assert b.shape == fb.shape == db.shape == np.array(f["spread"]).shape
    # the picture adds up: analysis = forecast + correction (up to the 3-decimal rounding)
    assert np.max(np.abs(fb + db - b)) < 3e-3
    assert np.min(f["spread"]) >= 0
    c = page["curves"]
    n = len(frames)
    assert len(c["t"]) == len(c["consistency"]) == len(c["spread_forecast"]) == len(c["spread_analysis"]) == n
    assert len(c["error"]) == len(c["error_lf"]) == n and 0 <= c["judged_from"] < n
    # a reading lowers the spread on average
    assert np.mean(c["spread_analysis"]) <= np.mean(c["spread_forecast"])
    assert np.array(page["dist"]).shape == b.shape
    assert page["margin"] > 0 and page["spacing"] > 0
    assert len(f["readings"]) == len(case.obs.sensors())


def test_page_has_the_process_views():
    from importlib.resources import files

    html = files("pde_agent").joinpath("templates/app.html").read_text(encoding="utf-8")
    for id_ in ("da-timeline", "da-diag", "da-formula", "da-layers", "da-maps", "da-player", "da-frame", "da-curves",
                "da-reveal", "da-compare", "da-hover"):
        assert f'id="{id_}"' in html, id_
    assert 'value="inversion"' in html and "不是真实误差" in html
    # one definition per function: a second one silently replaces the first in the browser
    import re

    names = re.findall(r"^function (\w+)\(", html, re.M)
    assert len(names) == len(set(names))
