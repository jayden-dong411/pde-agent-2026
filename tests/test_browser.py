"""The web app in a real browser (v3.11.0): the page's own script runs, so a broken handler or a wrong id fails here.

Needs Playwright and a Chromium (``pip install playwright && playwright install chromium``, or point
``PDE_CHROMIUM`` at one); without them the tests are skipped, except in CI's ``browser`` job, which sets
``PDE_BROWSER_REQUIRED``."""

import os
import threading

import pytest

from pde_agent.agent import PDEAgent
from pde_agent.app import AppState, make_server

REQUIRED = bool(os.environ.get("PDE_BROWSER_REQUIRED"))
try:
    from playwright.sync_api import Error, expect, sync_playwright
except ImportError:
    if REQUIRED:
        raise
    pytest.skip("playwright is not installed", allow_module_level=True)


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        try:
            made = p.chromium.launch(executable_path=os.environ.get("PDE_CHROMIUM") or None)
        except Error as exc:
            if REQUIRED:
                raise
            pytest.skip(f"no browser: {str(exc)[:200]}")
        yield made
        made.close()


@pytest.fixture
def page(browser, tmp_path):
    server = make_server(AppState(PDEAgent(home=tmp_path), "deepseek"), port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    tab = browser.new_page(viewport={"width": 1280, "height": 900})
    problems: list[str] = []
    tab.on("pageerror", lambda exc: problems.append(str(exc)))
    tab.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    tab.goto(f"http://127.0.0.1:{server.server_address[1]}/#assim")
    expect(tab.locator("#da-go")).to_be_enabled()  # the page fills its forms when it is ready: a choice made before is lost
    yield tab
    tab.close()
    server.shutdown()
    server.server_close()
    assert not problems, problems


def _run(page):
    page.click("#da-go")
    expect(page.locator("#da-go")).to_be_enabled(timeout=120_000)
    expect(page.locator("#da-error")).to_be_hidden()
    expect(page.locator("#da-badge")).to_be_visible()


def test_an_equation_without_a_method_of_its_own_gets_a_verdict(page):
    page.select_option("#da-eq", "advection")
    page.fill("#da-sensors", "5")
    _run(page)
    expect(page.locator("#da-badge")).to_contain_text("可信")
    table = page.locator("#da-diag")
    for name in ("误差估计", "留出传感器", "读数拟合", "求解器误差"):
        expect(table).to_contain_text(name)
    # the truth stays hidden until asked for
    assert "隐藏真值误差" not in page.inner_text("#da-stats")


def test_a_wrong_coefficient_is_pointed_out(page):
    page.select_option("#da-eq", "advection")
    page.fill("#da-sensors", "6")
    page.select_option("#da-told", "off")
    _run(page)
    expect(page.locator("#da-badge")).not_to_contain_text("可信")
    expect(page.locator("#da-equation")).to_contain_text("c")
    expect(page.locator("#da-diag")).to_contain_text("方程")


def test_an_unknown_coefficient_gets_an_interval(page):
    page.select_option("#da-eq", "advection")
    page.fill("#da-sensors", "6")
    page.select_option("#da-told", "unknown")
    _run(page)
    expect(page.locator("#da-equation")).to_contain_text("95%")


def test_any_2d_equation_shows_maps_and_takes_a_sensor(page):
    page.select_option("#da-eq", "convection_diffusion_2d")
    expect(page.locator("#da-sensors")).to_have_value("36")
    _run(page)
    expect(page.locator("#da-diag")).to_contain_text("留出传感器")
    maps = page.locator("#da-maps canvas")
    expect(maps).to_have_count(3)  # low fidelity, answer, std
    assert "隐藏真值" not in page.inner_text("#da-maps")
    maps.nth(1).click(position={"x": 31, "y": 47})
    page.get_by_role("button", name="把你放的 1 个补测并重算").click()
    expect(page.locator("#da-timeline")).to_contain_text("37 个传感器", timeout=60_000)
    page.get_by_role("button", name="揭晓隐藏真值").click()
    expect(maps).to_have_count(5)


def test_an_equation_with_robin_ends_is_solved(page):
    page.evaluate("location.hash = '#solve'")
    expect(page.locator("#robin-row")).to_be_hidden()
    page.select_option("#boundary", "robin")
    expect(page.locator("#robin-row")).to_be_visible()
    page.fill("#kind", "heat")
    page.fill("#t_final", "0.2")
    page.fill("#coefficients", "alpha = 0.5")
    page.fill("#exact", "cos(x) * exp(-0.5*t)")
    page.click("#go")
    expect(page.locator("#go")).to_be_enabled(timeout=60_000)
    expect(page.locator("#error")).to_be_hidden()


def test_my_own_equation_and_readings(page):
    page.click("#da-tab-data")
    page.click("#da-fill-any")
    assert '"advection"' in page.input_value("#da-problem")
    _run(page)
    expect(page.locator("#da-diag")).to_contain_text("留出传感器")


def test_an_equation_nobody_can_solve_says_so(page):
    page.click("#da-tab-data")
    page.click("#da-fill-any")
    text = page.input_value("#da-problem").replace('"advection"', '"unheard_of"')
    page.fill("#da-problem", text)
    page.click("#da-go")
    expect(page.locator("#da-error")).to_be_visible(timeout=60_000)
    expect(page.locator("#da-error")).to_contain_text("求解器")


def test_the_heat_demo_still_works(page):
    _run(page)
    expect(page.locator("#da-diag")).to_contain_text("留一传感器")


def test_the_run_button_waits_until_the_page_is_ready(browser, tmp_path):
    """Handlers are attached once /api/info has answered: a click before that was lost without a word."""
    server = make_server(AppState(PDEAgent(home=tmp_path), "deepseek"), port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    tab = browser.new_page()
    held = []
    tab.route("**/api/info", lambda route: held.append(route))
    try:
        tab.goto(f"http://127.0.0.1:{server.server_address[1]}/#assim", wait_until="domcontentloaded")
        expect(tab.locator("#da-go")).to_be_disabled()
        expect(tab.locator("#go")).to_be_disabled()
        tab.wait_for_timeout(300)
        assert held
        for route in held:
            route.continue_()
        expect(tab.locator("#da-go")).to_be_enabled()
        expect(tab.locator("#go")).to_be_enabled()
    finally:
        tab.close()
        server.shutdown()
        server.server_close()


def test_from_a_description_to_a_report(browser, tmp_path):
    """v4.0.0: a question first, then the report with its files."""
    from pde_agent.study_fixtures import ReferenceBrain, fixtures, simulate

    state = AppState(PDEAgent(home=tmp_path), "deepseek")
    state._brain_or_error = ReferenceBrain  # no key here
    server = make_server(state, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    tab, problems = browser.new_page(viewport={"width": 1280, "height": 900}), []
    tab.on("pageerror", lambda exc: problems.append(str(exc)))
    try:
        tab.goto(f"http://127.0.0.1:{server.server_address[1]}/#study")
        expect(tab.locator("#study-go")).to_be_enabled()
        by_name = {f.name: f for f in fixtures()}
        asks = by_name["unit-unclear"]
        tab.fill("#study-text", asks.text)
        tab.fill("#study-csv", asks.csv)
        tab.click("#study-go")
        expect(tab.locator("#study-ask")).to_contain_text("秒还是分钟", timeout=60_000)
        wire = by_name["heated-wire"]
        plan, _ = simulate(wire, 0)
        lines = wire.csv.splitlines()
        tab.fill("#study-text", wire.text)
        tab.fill("#study-csv", "\n".join([lines[0], *(",".join([*row.split(",")[:-1], f"{v:.6g}"]) for row, v in zip(lines[1:], plan.obs.values))]))
        tab.click("#study-go")
        expect(tab.locator("#study-out")).to_be_visible(timeout=60_000)
        expect(tab.locator("#study-badge")).to_contain_text("可信")
        expect(tab.locator("#study-links a")).not_to_have_count(0)
        expect(tab.locator("#study-out iframe").content_frame.locator("body")).to_contain_text("发热导线")
    finally:
        tab.close()
        server.shutdown()
        server.server_close()
    assert not problems, problems


def test_the_agent_adds_sensors_on_a_budget(page):
    """v4.0.0: it spends the sensors it may add, and the page keeps them for the next run."""
    page.select_option("#da-eq", "heat")
    page.select_option("#da-layout", "eccentric")
    page.fill("#da-sensors", "3")
    page.fill("#da-seed", "1")
    page.select_option("#da-more", "2")
    expect(page.locator("#da-budget-field")).to_be_hidden()
    _run(page)
    expect(page.locator("#da-badge")).to_contain_text("可信")
    assert page.evaluate("da.added.length") >= 1
