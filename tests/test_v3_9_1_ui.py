"""v3.9.1: the web page's structure, and the job API the assimilation view polls."""

import re
import time
from importlib.resources import files

import pytest
from test_app import call, serve  # noqa: F401  (serve is a fixture)


@pytest.fixture(scope="module")
def html():
    return files("pde_agent").joinpath("templates/app.html").read_text(encoding="utf-8")


def test_assimilation_job_is_polled_in_the_shape_the_server_sends(serve, html):  # noqa: F811
    # /start wraps the job, /api/jobs/<id> does not: unwrapping it twice left the page without any result
    base = serve()
    status, started = call(base + "/api/assimilate/start", {
        "source": "demo", "tol": "0.1", "budget": 1, "added": [],
        "demo": {"equation": "heat", "layout": "uniform", "sensors": 6, "seed": 0}})
    assert status == 200 and set(started) == {"job"}
    for _ in range(600):
        status, job = call(f"{base}/api/jobs/{started['job']['id']}")
        assert status == 200 and "job" not in job and isinstance(job["events"], list)
        if job["state"] != "running":
            break
        time.sleep(0.1)
    assert job["state"] == "done" and job["result"]["report"]["state"]
    assert "const job = await api(`/api/jobs/${da.jobId}`)" in html
    assert not re.search(r"\{ job \} = await api\(`/api/jobs/\$", html)


def test_ids_labels_and_links_resolve(html):
    body = html[html.index("<body>"):html.index("<script>")]
    ids = re.findall(r'\bid="([^"]+)"', body)
    assert len(ids) == len(set(ids))
    for attr in ("for", "aria-controls", "aria-labelledby", "list"):
        for ref in re.findall(rf'\b{attr}="([^"]+)"', body):
            assert ref in ids, (attr, ref)
    nav = re.findall(r'href="#([\w-]+)"', body)
    assert len(nav) == 8 and set(nav) <= set(ids)  # the skip link and seven sections (v4.0.0: study)


def test_every_css_variable_is_defined(html):
    css = html[html.index("<style>"):html.index("</style>")]
    defined = set(re.findall(r"(--[\w-]+)\s*:", css))
    assert set(re.findall(r"var\((--[\w-]+)", html)) <= defined


def test_accessibility_preferences_and_labels(html):
    assert "prefers-reduced-transparency: reduce" in html and "prefers-reduced-motion: reduce" in html
    assert ".backdrop i { animation: none !important; }" in html  # not a 1 ms loop
    for icon in "⏮⏭⏸▶":  # icons are line SVGs
        assert icon not in html
