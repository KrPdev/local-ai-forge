import json
import random

import pytest

from local_ai_forge.arena import contract, judge, stats, text_scorer
from local_ai_forge.errors import ForgeError

# --- statistics --------------------------------------------------------------------


def test_wilson_interval_matches_published_values():
    low, high = stats.wilson(8, 10)
    assert (round(low, 4), round(high, 4)) == (0.4902, 0.9433)
    assert stats.wilson(0, 0) is None
    assert stats.wilson(10, 10)[1] == 1.0 and stats.wilson(0, 10)[0] == 0.0


def test_intervals_of_a_rate_are_honest_when_examples_come_in_families():
    """The plain interval contained the truth in 77 to 86% of cases (review of 2026-12-24). It must be about 95%."""
    rng = random.Random(5)
    for truth in (0.15, 0.5):
        inside = 0
        for _ in range(600):
            groups, hits = [], []
            for family in range(24):
                together = rng.random() < 0.7  # the variants of most families succeed or fail as one
                first = rng.random() < truth
                for _ in range(3):
                    groups.append(f"g{family}")
                    hits.append(first if together else rng.random() < truth)
            low, high = stats.rate_interval(groups, hits)
            inside += low <= truth <= high
        assert inside / 600 >= 0.92, truth


def test_a_rate_of_zero_or_one_keeps_a_wide_interval():
    groups = [f"g{i // 3}" for i in range(72)]
    assert stats.rate_interval(groups, [False] * 72) == stats.wilson(0, 24)
    assert stats.rate_interval(groups, [True] * 72) == stats.wilson(24, 24)
    assert stats.rate_interval([], []) is None
    independent = stats.rate_interval([str(i) for i in range(100)], [i < 50 for i in range(100)])
    assert independent == pytest.approx(stats.wilson(50, 100), abs=0.01)


def test_paired_bootstrap_is_reproducible_and_resamples_families():
    groups = [f"g{i // 3}" for i in range(60)]
    before = [i % 3 == 0 for i in range(60)]
    after = [True] * 60
    one, two = (stats.paired_difference(groups, before, after, seed=7) for _ in range(2))
    assert one == two
    assert one["difference"] == pytest.approx(2 / 3)
    assert one["low"] == one["high"] == pytest.approx(2 / 3)  # every family gains the same


def test_bootstrap_is_wider_when_examples_come_in_families():
    rng = random.Random(1)
    gains = [rng.random() < 0.5 for _ in range(12)]
    before = [False] * 72
    after = [gains[i // 6] for i in range(72)]
    by_family = stats.paired_difference([f"g{i // 6}" for i in range(72)], before, after, seed=1)
    alone = stats.paired_difference([str(i) for i in range(72)], before, after, seed=1)
    assert by_family["high"] - by_family["low"] > 1.5 * (alone["high"] - alone["low"])


# --- free text scorer --------------------------------------------------------------------


def test_free_text_scores():
    case = {"completion": "The capital is Paris."}
    assert text_scorer.score(case, "the capital is paris")["correct"]
    partial = text_scorer.score(case, "Paris")
    assert not partial["correct"] and 0 < partial["overlap"] < 1
    assert text_scorer.score(case, "")["overlap"] == 0
    assert text_scorer.score({"completion": "12", "meta": {"accept": ["12", "twelve"]}}, "Twelve.")["correct"]
    assert text_scorer.score({"completion": "12", "meta": {"accept": ["12"], "contains": True}}, "7 + 5 = 12.")["correct"]
    assert not text_scorer.score({"completion": "12", "meta": {"accept": ["12"], "contains": True}}, "It is 112.")["correct"]


# --- verdict ---------------------------------------------------------------------------------


def rows(correct, split="test", groups=None, **flags):
    base = {"schema_valid": True, "unjustified": False, "false_proof": False, "invented": False, "abstained": False, "should_abstain": False}
    base |= {"evidence_ok": True, "checks_ok": True, "readable": True, "answer": "x", "label": "x"}
    return [
        {
            "id": f"{split}-{i}",
            "group": groups[i] if groups else f"{split}-g{i // 3}",
            "split": split,
            **base,
            "correct": c,
            **{k: v[i] for k, v in flags.items()},
        }
        for i, c in enumerate(correct)
    ]


def results(base, adapter, prompt=None, **more):
    """Correct answers out of 60 test, 30 ood and 20 general examples."""

    def one(test, ood=10, general=15):
        return [*rows([i < test for i in range(60)]), *rows([i < ood for i in range(30)], "ood"), *rows([i < general for i in range(20)], "general")]

    out = {"base": one(*base), "adapter": one(*adapter)}
    if prompt is not None:
        out["prompt"] = one(*prompt)
    return {**out, **more}


STANDARD = contract.default("forge-diagnostic.v1")


def test_contract_is_hashed_and_any_change_is_visible():
    assert contract.fingerprint(STANDARD) == contract.fingerprint(json.loads(json.dumps(STANDARD)))
    assert contract.fingerprint({**STANDARD, "minimum_gain": 0.01}) != contract.fingerprint(STANDARD)
    with pytest.raises(ForgeError):
        contract.validate({**STANDARD, "minimum_gain": -1})
    with pytest.raises(ForgeError):
        contract.validate({**STANDARD, "surprise": True})


def test_clear_gain_is_improved():
    verdict = judge.decide(results((20,), (50,), (30,)), STANDARD)
    assert verdict["verdict"] == "improved"
    assert all(c["passed"] for c in verdict["criteria"])


def test_small_gain_is_not_demonstrated():
    assert judge.decide(results((20,), (23,), (20,)), STANDARD)["verdict"] == "not_demonstrated"


def test_loss_is_worse():
    assert judge.decide(results((50,), (20,), (30,)), STANDARD)["verdict"] == "worse"


def test_gain_with_broken_guard_is_not_a_clean_success():
    forgets = judge.decide(results((20, 10, 18), (50, 10, 6), (30,)), STANDARD)
    assert forgets["verdict"] == "improved_with_regressions"
    assert [c["code"] for c in forgets["criteria"] if not c["passed"]] == ["retention"]


def test_a_good_prompt_must_be_beaten_too():
    verdict = judge.decide(results((20,), (45,), (55,)), STANDARD)
    assert verdict["verdict"] == "not_demonstrated"
    assert "beats_prompt" in [c["code"] for c in verdict["criteria"] if not c["passed"]]


def test_not_being_worse_than_the_prompt_has_to_be_shown_not_assumed():
    """Same average, but the families disagree so much that a clear loss cannot be excluded."""
    prompt = [i % 6 < 3 for i in range(60)]  # every second family
    adapter = [not p for p in prompt]
    data = {"base": rows([False] * 60), "prompt": rows(prompt), "adapter": rows(adapter)}
    verdict = judge.decide(data, contract.default("forge-diagnostic.v1", retention=False) | {"ood_drop_max": None})
    versus = next(c for c in verdict["criteria"] if c["code"] == "beats_prompt")
    assert versus["passed"] is False and versus["threshold"] == -0.05
    assert verdict["verdict"] == "not_demonstrated"


@pytest.mark.parametrize("families", [1, 2, 10, 19])
def test_too_few_families_never_give_a_verdict(families):
    """One test example was enough for "improved" (review of 2026-12-24)."""
    groups = [f"g{i % families}" for i in range(60)]
    data = {"base": rows([False] * 60, groups=groups), "prompt": rows([False] * 60, groups=groups), "adapter": rows([True] * 60, groups=groups)}
    verdict = judge.decide(data, contract.default("forge-diagnostic.v1", retention=False) | {"ood_drop_max": None})
    assert verdict["verdict"] == "incomplete"
    assert next(c for c in verdict["criteria"] if c["code"] == "certain")["passed"] is None


def test_closer_wording_is_never_called_an_improvement():
    """An adapter that copies the style and gets every fact wrong was "improved" (review of 2026-12-24)."""
    free = contract.default("text.v1", retention=False, exact=False)
    assert free["primary"] == "overlap"
    data = {name: rows([False] * 60, overlap=[share] * 60) for name, share in (("base", 0.2), ("prompt", 0.5), ("adapter", 0.8))}
    assert judge.decide(data, free)["verdict"] == "closer_wording"
    exact = contract.default("text.v1", retention=False)
    assert exact["primary"] == "correct" and judge.decide(data, exact)["verdict"] == "not_demonstrated"
    data["prompt"] = rows([False] * 60, overlap=[0.95] * 60)
    assert judge.decide(data, free)["verdict"] == "not_demonstrated"  # the prompt does better, also for ordinary data


def test_criteria_that_a_scorer_cannot_measure_are_refused():
    with pytest.raises(ForgeError):
        contract.validate({**STANDARD, "primary": "overlap"})
    with pytest.raises(ForgeError):
        contract.validate({**STANDARD, "min_families": 1})
    contract.validate({**STANDARD, "prompt_margin": None})


def test_missing_measurement_is_incomplete_never_a_pass():
    verdict = judge.decide(results((20,), (50,)), STANDARD)
    assert verdict["verdict"] == "incomplete"
    missing = next(c for c in verdict["criteria"] if c["code"] == "beats_prompt")
    assert missing["passed"] is None


def test_partial_outputs_are_incomplete():
    data = results((20,), (50,), (30,))
    data["adapter"] = data["adapter"][:-5]
    assert judge.decide(data, STANDARD)["verdict"] == "incomplete"


def test_retention_is_waived_explicitly_when_it_makes_no_sense():
    data = {k: [r for r in v if r["split"] != "general"] for k, v in results((20,), (50,), (30,)).items()}
    verdict = judge.decide(data, contract.default("forge-diagnostic.v1", retention=False))
    assert verdict["verdict"] == "improved"
    assert "retention" not in [c["code"] for c in verdict["criteria"]]


# --- summary ------------------------------------------------------------------------------------


def test_summary_reports_counts_rates_and_regressions():
    data = results((20,), (50,), (30,))
    data["adapter"][0]["correct"] = False  # the base was right here
    summary = judge.summarise(data)
    test = summary["contenders"]["adapter"]["test"]
    assert test["n"] == 60
    assert test["metrics"]["correct"]["count"] == 49
    assert test["metrics"]["correct"]["rate"] == pytest.approx(49 / 60)
    assert summary["regressions"] == [{"id": "test-0", "split": "test"}]
    assert summary["fixed"] == 30


def test_abstention_counts_recall_and_precision():
    should, did = [True] * 10 + [False] * 20, [True] * 6 + [False] * 4 + [True] * 3 + [False] * 17
    data = {"base": rows([True] * 30, should_abstain=should, abstained=did)}
    metrics = judge.summarise(data)["contenders"]["base"]["test"]["metrics"]
    assert metrics["abstention_recall"]["rate"] == pytest.approx(0.6)
    assert metrics["abstention_precision"]["rate"] == pytest.approx(6 / 9)


def test_macro_f1_punishes_always_giving_the_same_answer():
    labels = ["a"] * 10 + ["b"] * 10
    data = {"base": rows([True] * 10 + [False] * 10, label=labels, answer=["a"] * 20)}
    test = judge.summarise(data)["contenders"]["base"]["test"]
    assert test["macro_f1"] == pytest.approx((2 * 0.5 * 1 / 1.5 + 0) / 2)
    assert test["by_label"]["b"] == {"n": 10, "correct": 0}
