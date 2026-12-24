"""The report: every number must be recomputable from the answers it shows."""

import json

import pytest

from local_ai_forge.arena import contract, report
from local_ai_forge.diagnostic import corpus, rules

CASES = corpus.load()
TRAIN = [c for c in CASES if c["split"] == "train"]
HELD = [c for c in CASES if c["split"] in ("test", "ood")]
DIAGNOSTIC = {"info": {"origin": {"builtin": "forge-diagnostic"}}}
OTHER = {"info": {"origin": {"kind": "file"}}}


def answers(text_for):
    return {c["id"]: {"id": c["id"], "text": text_for(c), "seconds": 0.5, "tokens": 40} for c in HELD}


def spec(**changes):
    criteria = contract.default("forge-diagnostic.v1", retention=False, prompt=False)
    return {
        "evidence": "simulation",
        "model": {"name": "toy"},
        "dataset": {"name": "corpus"},
        "contract": criteria,
        "contract_sha256": contract.fingerprint(criteria),
        "contenders": ["base", "adapter"],
        **changes,
    }


def test_the_worker_never_receives_the_expected_answers():
    sent = report.without_answers(HELD)
    assert [set(c) for c in sent] == [{"id", "split", "prompt"}] * len(HELD)
    assert HELD[0]["completion"] not in json.dumps(sent[0])


def test_nearest_example_answers_with_the_closest_training_case():
    echo = report.nearest(TRAIN, TRAIN[:5])
    assert [echo[c["id"]]["text"] for c in TRAIN[:5]] == [c["completion"] for c in TRAIN[:5]]
    stranger = {"id": "x", "prompt": [{"role": "user", "content": "zzz qqq www vvv"}]}
    assert report.nearest(TRAIN, [stranger])["x"]["text"] == ""


def test_report_counts_match_the_shown_answers():
    given = {"base": answers(lambda c: "no idea"), "adapter": answers(lambda c: c["completion"])}
    made = report.build(spec(), {"reload": {"identical": 3, "of": 3}, "device": "cpu"}, DIAGNOSTIC, TRAIN, HELD, given)
    assert made["verdict"] == "improved"
    assert made["main"]["before"] == 0 and made["main"]["after"] == 1
    for name in ("base", "adapter", "rules", "nearest"):
        for split in ("test", "ood"):
            shown = [e["answers"][name] for e in made["examples"] if e["split"] == split]
            found = made["summary"]["contenders"][name][split]["metrics"]["correct"]
            assert (found["count"], found["of"]) == (sum(a["correct"] for a in shown), len(shown))
    first = made["examples"][0]
    assert first["expected"] == HELD[0]["completion"] and first["prompt"] == HELD[0]["prompt"]


def test_rules_use_the_same_input_as_a_model():
    given = {"base": answers(lambda c: ""), "adapter": answers(lambda c: "")}
    made = report.build(spec(), {"reload": None, "device": "cpu"}, DIAGNOSTIC, TRAIN, HELD, given)
    assert made["examples"][3]["answers"]["rules"]["text"] == rules.answer(HELD[3]["prompt"][-1]["content"])


def test_answers_cut_by_the_token_limit_are_counted():
    given = {"base": answers(lambda c: "no idea"), "adapter": answers(lambda c: c["completion"])}
    for row in list(given["base"].values())[:10]:
        row["cut"] = True
    made = report.build(spec(), {"reload": None, "device": "cpu"}, DIAGNOSTIC, TRAIN, HELD, given)
    assert made["summary"]["contenders"]["base"]["test"]["metrics"]["cut"]["count"] == 10
    assert made["summary"]["contenders"]["adapter"]["test"]["metrics"]["cut"]["count"] == 0


def test_what_was_not_measured_is_written_down():
    given = {"base": answers(lambda c: ""), "adapter": answers(lambda c: "")}
    made = report.build(spec(), {"reload": None, "device": "cpu"}, DIAGNOSTIC, TRAIN, HELD, given)
    assert {"prompt", "general", "graphics_card", "quantized_inference"} <= set(made["not_measured"])
    assert "ood" not in made["not_measured"]


def test_a_missing_answer_is_an_error_not_a_zero():
    given = {"base": answers(lambda c: ""), "adapter": answers(lambda c: "")}
    del given["adapter"][HELD[0]["id"]]
    with pytest.raises(Exception) as caught:
        report.build(spec(), {"reload": None, "device": "cpu"}, DIAGNOSTIC, TRAIN, HELD, given)
    assert caught.value.code == "incomplete_answers"


def test_ordinary_data_uses_the_text_scorer_and_has_no_rules():
    train = [
        {"id": f"a{i}", "group": f"g{i}", "label": None, "prompt": [{"role": "user", "content": f"say {w} please now"}], "completion": w}
        for i, w in enumerate(("one", "two"))
    ]
    cases = [{**train[0], "id": "t0", "group": "h0", "split": "test"}, {**train[1], "id": "t1", "group": "h1", "split": "test"}]
    given = {n: {c["id"]: {"id": c["id"], "text": t, "seconds": 1, "tokens": 1} for c in cases} for n, t in (("base", "none"), ("adapter", "one"))}
    criteria = contract.default("text.v1", retention=False)
    made = report.build(spec(contract=criteria), {"reload": None, "device": "cpu"}, OTHER, train, cases, given)
    assert made["scorer"] == "text.v1"
    assert set(made["summary"]["contenders"]) == {"base", "adapter", "nearest"}
    assert {"ood", "rules"} <= set(made["not_measured"])


def test_few_examples_make_a_prompt_from_training_only():
    text = report.few_shot(TRAIN, seed=1)
    assert text == report.few_shot(list(reversed(TRAIN)), seed=1)
    assert sum(c["completion"] in text for c in TRAIN) >= 3
    assert not any(c["prompt"][-1]["content"] in text for c in HELD)


def test_sizes_are_part_of_the_comparison():
    given = {"base": answers(lambda c: ""), "adapter": answers(lambda c: "")}
    made = report.build(spec(sizes={"base": 1000, "adapter": 10}), {"reload": None, "device": "cpu"}, DIAGNOSTIC, TRAIN, HELD, given)
    assert made["sizes"] == {"base": 1000, "adapter": 10} and report.shareable(made)["sizes"] == made["sizes"]
