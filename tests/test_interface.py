"""The interface: complete in both languages, readable in both themes, and without a hole for a script."""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "src" / "local_ai_forge" / "web"
sys.path.insert(0, str(ROOT / "tools"))
import list_codes  # noqa: E402

SOURCES = {p.relative_to(WEB).as_posix(): p.read_text(encoding="utf-8") for p in WEB.rglob("*") if p.suffix in (".js", ".css", ".html")}
EN, FR = (json.loads((WEB / "locales" / f"{n}.json").read_text(encoding="utf-8")) for n in ("en", "fr"))
SERVER_ONLY = {"errors", "checks", "problems", "warnings", "issues"}  # their English text comes from the server


def flat(tree, prefix=""):
    out = {}
    for key, value in tree.items():
        plural = isinstance(value, dict) and set(value) == {"one", "other"}
        out |= flat(value, f"{prefix}{key}.") if isinstance(value, dict) and not plural else {f"{prefix}{key}": value}
    return out


def test_both_languages_have_the_same_keys():
    en, fr = flat(EN), {k: v for k, v in flat(FR).items() if k.split(".")[0] not in SERVER_ONLY}
    assert set(en) == set(fr)
    for key, text in en.items():
        first, second = (json.dumps(t, ensure_ascii=False) for t in (text, fr[key]))
        assert sorted(set(re.findall(r"\{\w+\}", first))) == sorted(set(re.findall(r"\{\w+\}", second))), key
        assert isinstance(text, dict) == isinstance(fr[key], dict), key


def test_every_code_of_the_application_is_translated():
    found = list_codes.codes()
    for group in SERVER_ONLY:
        missing = set(found[group]) - set(FR[group])
        assert not missing, (group, sorted(missing))
    assert not set(found["phase"]) - set(EN["phase"])


def test_every_text_used_by_the_scripts_exists():
    known, missing = flat(EN), set()
    for name, text in SOURCES.items():
        for key in re.findall(r'\bt\(\s*"([\w.]+)"', text) + re.findall(r'\? "([a-z]+\.\w+)"', text) + re.findall(r': "([a-z]+\.\w+)"', text):
            if key not in known and key.split(".")[0] in EN:
                missing.add((name, key))
    assert not missing


def test_texts_chosen_by_a_code_exist():
    """Keys built from a value, such as t(`stage.${key}`)."""
    from local_ai_forge import stages
    from local_ai_forge.datasets import sensitive
    from local_ai_forge.jobs import state
    from local_ai_forge.preflight import recipes
    from local_ai_forge.worker.main import HANDLERS

    wanted = (
        {f"stage.{k}" for k in stages.KEYS} | {f"job.{k}" for k in HANDLERS} | {f"state.{k}" for k in state.STATES if k not in ("running", "cancel_requested")}
    )
    wanted |= {f"sensitive.{c}" for c in sensitive.CODES} | {f"recipe.{k}" for k in recipes.LIMITS} | {f"recipe.{k}Help" for k in recipes.LIMITS}
    wanted |= {f"recipe.{k}_{c.replace('+', '_')}" for k, rule in recipes.LIMITS.items() for c in rule.get("choices", [])}
    wanted |= {
        f"verdict.{v}{end}"
        for v in ("improved", "improved_with_regressions", "closer_wording", "closer_wording_with_regressions", "not_demonstrated", "worse", "incomplete")
        for end in ("", "Why")
    }
    wanted |= {
        f"blocking.{b}"
        for b in ("unusable_rows", "sensitive_data", "exact_duplicates", "conflicting_answers", "no_split", "leakage", "missing_source", "missing_license")
    }
    wanted |= {f"criterion.{c}" for c in ("gain", "certain", "beats_prompt", "schema_valid", "false_proof", "unjustified", "ood", "retention")}
    wanted |= {f"unmeasured.{c}" for c in ("prompt", "general", "ood", "rules", "graphics_card", "full_precision", "quantized_inference", "human_review")}
    wanted |= {
        f"metric.{m}"
        for m in (
            "right_verdict",
            "exact",
            "overlap",
            "cut",
            "schema_valid",
            "evidence",
            "checks",
            "unjustified",
            "false_proof",
            "abstention",
            "invented",
            "time",
            "speed",
        )
    }
    assert not wanted - set(flat(EN))


def test_nothing_is_ever_inserted_as_html():
    for name, text in SOURCES.items():
        if name.endswith(".js"):
            assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|new Function|DOMParser", text), name
        if name.endswith(".html"):
            assert not re.search(r"<script(?![^>]*\bsrc=)|\son\w+=|style=", text), name


def test_french_typography():
    for key, value in flat(FR).items():
        for text in value.values() if isinstance(value, dict) else value if isinstance(value, list) else [value]:
            assert not re.search(r"\w[?!;:](\s|$)| [?!;:%»]|« ", text.replace("https:", "")), (key, text)  # needs a no-break space
            assert "..." not in text and " ," not in text, key


def luminance(colour):
    parts = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    red, green, blue = (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in parts)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast(a, b):
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_contrast_of_every_text_colour(theme):
    css = SOURCES["css/base.css"]
    block = re.search(r':root\[data-theme="light"\] \{(.*?)\n\}' if theme == "light" else r":root \{(.*?)\n\}", css, re.S)[1]
    token = dict(re.findall(r"--([\w-]+): (#[0-9a-f]{6})", block))
    for surface in ("page", "panel", "raised"):
        for text in ("text", "muted", "copper", "verdigris", "red", "brass", "steel-text"):
            assert contrast(token[text], token[surface]) >= 4.5, (theme, text, surface)
        assert contrast(token["line"], token[surface]) >= 3, (theme, "line", surface)
    assert contrast(token["on-copper"], token["copper"]) >= 4.5
    for text, background in (("page", "brass"), ("page", "steel-text"), ("page", "text"), ("panel", "verdigris")):
        assert contrast(token[text], token[background]) >= 4.5, (theme, text, background)
    for graphic in ("copper-deep", "steel"):
        assert contrast(token[graphic], token["panel"]) >= 3, (theme, graphic)


def test_a_button_in_a_table_is_shown():
    """A button has a `value`, like the description of a cell: every "Choose" button was once replaced by nothing."""
    assert re.search(r"const cell = .*instanceof Node", SOURCES["js/dom.js"])
