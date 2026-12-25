"""The interface in a real browser, used with a mouse like a person would. Needs `pip install playwright` and Google Chrome.

Without them these tests are skipped, except where FORGE_BROWSER=required: a missing browser must not look like a success there.
"""

import json
import os
import re
import threading
from pathlib import Path

import pytest

from local_ai_forge.app import Forge
from local_ai_forge.server import Server

REQUIRED = os.environ.get("FORGE_BROWSER") == "required"
if not REQUIRED:
    pytest.importorskip("playwright.sync_api", reason="playwright is not installed")
from playwright.sync_api import Error, expect, sync_playwright  # noqa: E402

pytestmark = pytest.mark.browser
EN = json.loads((Path(__file__).resolve().parents[1] / "src/local_ai_forge/web/locales/en.json").read_text(encoding="utf-8"))
SLOW = 60_000
STAGES = ("Project", "Dataset", "Model", "Preflight", "Training", "Evaluation", "Export")


@pytest.fixture(scope="module")
def chrome():
    with sync_playwright() as tool:
        try:
            browser = tool.chromium.launch(channel="chrome")
        except Error as error:
            if REQUIRED:
                raise
            pytest.skip(f"Google Chrome cannot be started: {str(error).splitlines()[0]}")
        yield browser
        browser.close()


@pytest.fixture
def site(tmp_path):
    forge = Forge(tmp_path / "home")
    forge.jobs.start()
    server = Server(forge, 0)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()
    forge.close()


@pytest.fixture
def page(chrome, site):
    context = chrome.new_context(locale="en-US", viewport={"width": 1280, "height": 900})
    page = context.new_page()
    broken = []
    page.on("pageerror", lambda error: broken.append(str(error)))
    page.on("response", lambda reply: broken.append(f"{reply.status} {reply.url}") if reply.status >= 500 else None)
    page.set_default_timeout(15_000)
    page.goto(site.single_use_address())
    yield page
    context.close()
    assert broken == []


def click(page, name, within="main", exact=True):
    """A click needs a button that a person can see: hidden, covered or empty buttons fail here."""
    page.locator(within).get_by_role("button", name=name, exact=exact).first.click()


def stage(page, name):
    page.locator(".rail").get_by_role("link", name=re.compile(f"^{name}")).click()
    expect(page.locator(".rail [aria-current]")).to_contain_text(name)


def verified(page, name):
    expect(page.locator(".rail").get_by_role("link", name=re.compile(f"^{name}"))).to_contain_text("Verified", timeout=SLOW)


def test_the_seven_stages_by_hand(page, site):
    # Data and model are added on their own pages, so that the project has to choose them with a click.
    page.goto(f"{site.address.split('#')[0]}#/data")
    click(page, EN["dataset"]["addDiagnostic"])
    expect(page.get_by_role("heading", level=1)).to_contain_text("Forge Diagnostic")
    page.get_by_role("link", name="Models", exact=True).click()
    click(page, EN["model"]["addSimulation"])
    expect(page.locator("main table")).to_contain_text("Simulation toy")

    page.get_by_role("link", name="Projects", exact=True).click()
    click(page, EN["home"]["new"])
    page.get_by_label("Name").fill("By hand")
    click(page, EN["home"]["create"], within="dialog")
    expect(page.get_by_role("heading", level=1)).to_have_text("By hand")
    assert page.locator(".rail .name").all_inner_texts() == list(STAGES)

    stage(page, "Dataset")
    click(page, "Choose", within="main table")
    verified(page, "Dataset")
    click(page, EN["dataset"]["toModel"])
    click(page, "Choose", within="main table")
    verified(page, "Model")
    click(page, EN["model"]["toPreflight"])
    click(page, EN["preflight"]["start"])
    expect(page.locator("main")).to_contain_text("This can start")
    click(page, EN["preflight"]["toTraining"])
    click(page, EN["training"]["start"])
    verified(page, "Training")
    expect(page.locator("main svg[role=img], main .chart svg").first).to_be_visible()
    click(page, EN["training"]["toEvaluation"])
    click(page, EN["evaluation"]["start"])
    verified(page, "Evaluation")
    expect(page.locator("main")).to_contain_text(EN["verdict"]["improved_with_regressions"])
    expect(page.locator("main")).to_contain_text("+31.9 points")
    click(page, EN["evaluation"]["toExport"])
    click(page, EN["export"]["start"])
    verified(page, "Export")
    expect(page.locator("main")).to_contain_text("3 of 3 texts identical")
    for name in STAGES:
        verified(page, name)

    with page.expect_download() as download:
        click(page, EN["export"]["download"])
    assert Path(download.value.path()).read_bytes()[:2] == b"PK"

    stage(page, "Project")
    click(page, EN["erase"]["start"])
    expect(page.locator("dialog")).to_contain_text("By hand")
    click(page, "Cancel", within="dialog")
    assert len(site.forge.store.list_projects()) == 1
    click(page, EN["erase"]["start"])
    click(page, EN["erase"]["go"], within="dialog")
    expect(page.get_by_role("heading", level=1)).to_contain_text(EN["home"]["emptyTitle"])
    assert site.forge.store.list_projects() == []


def test_a_file_with_defects_is_imported_settled_and_sealed(page, site, tmp_path):
    topics = ["kettle", "bicycle", "harbour", "violin", "orchard", "glacier", "lantern", "compass", "quarry", "theatre"]
    rows = [f"What makes the {topics[i % 10]} special in story {i} about {topics[(i * 3 + 1) % 10]}?,It glows {i}.,{topics[i % 10]}" for i in range(60)]
    rows += [rows[0], rows[1].replace("It glows 1.", "It sleeps."), "Write to jane.roe@acme-widgets.fr now?,Yes.,mail", ",No question.,none"]
    path = tmp_path / "messy.csv"
    path.write_text("question,answer,family\n" + "\n".join(rows), encoding="utf-8")

    page.goto(f"{site.address.split('#')[0]}#/data")
    page.locator("#data-file").set_input_files(path)
    click(page, EN["import"]["start"])
    seal = page.locator("main").get_by_role("button", name=EN["seal"]["start"], exact=True)
    expect(seal).to_be_disabled()
    for key in ("drop_invalid", "drop_duplicates", "drop_conflicts", "mask"):
        click(page, EN["clean"][key])
        expect(page.locator("main").get_by_role("button", name=EN["clean"][key], exact=True)).to_have_count(0)
    page.get_by_label("Source").fill("Written for this test")
    page.get_by_label("Licence").last.fill("CC0-1.0")
    page.locator("section", has=page.get_by_role("heading", name=EN["provenance"]["title"])).get_by_role("button", name="Save").click()
    expect(seal).to_be_enabled()
    seal.click()
    click(page, EN["seal"]["start"], within="dialog")
    expect(page.locator("main")).to_contain_text(EN["dataset"]["sealedWhy"])
    made = site.forge.datasets()[0]
    assert made["status"] == "sealed"
    page.locator("summary", has_text=EN["dataset"]["browse"]).click()
    expect(page.locator("main pre").first).to_be_visible()


@pytest.mark.parametrize("language", ["en", "fr"])
def test_every_page_opens_in_both_languages_also_on_a_phone(page, site, language):
    made = site.forge.demo_project()
    page.evaluate("value => localStorage.setItem('forge-language', value)", language)
    page.set_viewport_size({"width": 375, "height": 800})
    page.reload()
    expect(page.locator("html")).to_have_attribute("lang", language)
    expect(page.locator("main h1")).to_be_visible()
    places = ["data", "models", "exports", "activity", *(f"project/{made['id']}/{s.lower()}" for s in STAGES), ""]
    for place in places:
        page.evaluate("place => { document.querySelector('main h1').dataset.old = 'yes'; location.hash = '#/' + place; }", place)
        expect(page.locator("main h1:not([data-old])")).to_be_visible()  # the new page, not the one before
        assert not re.search(r"\b[a-z]+\.[a-z]+[A-Z_]\w*\b|undefined|\[object", page.locator("main").inner_text()), place
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), place
        hollow = page.locator("main button").evaluate_all("all => all.filter(b => !(b.textContent.trim() || b.getAttribute('aria-label'))).length")
        assert hollow == 0, place


def test_a_page_without_its_key_shows_nothing_of_the_workspace(chrome, site):
    site.forge.create_project("Secret name")
    context = chrome.new_context(locale="en-US")
    page = context.new_page()
    page.goto(site.address.split("#")[0])
    expect(page.locator("main")).to_contain_text(EN["key"]["title"])
    assert "Secret name" not in page.content()
    context.close()
