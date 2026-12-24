import json
from collections import Counter

import pytest

from local_ai_forge.datasets import splits
from local_ai_forge.datasets.records import body_text
from local_ai_forge.diagnostic import corpus, policy, prompts, rules, scorer
from local_ai_forge.diagnostic.policy import Fact, decide


def verdict(*facts):
    return decide([Fact.parse(f"o{i}", f) for i, f in enumerate(facts, 1)])


# --- doctrine --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        (["connect:refused"], "server_unreachable"),
        (["health:ok", "route:wrong"], "wrong_endpoint"),
        (["list:absent"], "model_not_found"),
        (["gen:missing"], "model_not_found"),
        (["list:present", "gen:timeout"], "timeout"),
        (["health:ok", "list:present"], "generation_unverified"),
        (["gen:empty"], "generation_unverified"),
        (["gen:other"], "generation_unverified"),
        (["list:present", "list:absent"], "contradictory_evidence"),
        (["list:present", "gen:missing"], "contradictory_evidence"),
        (["connect:refused", "gen:ok"], "contradictory_evidence"),
        (["health:ok"], "insufficient_evidence"),
        (["gen:error"], "insufficient_evidence"),
        (["claim:x", "noise:x"], "insufficient_evidence"),
        (["list:present", "gen:ok"], "generation_confirmed"),
    ],
)
def test_doctrine(facts, expected):
    assert verdict(*facts).verdict == expected


def test_a_later_measurement_replaces_an_older_one():
    assert verdict("old.connect:refused", "gen:ok").verdict == "generation_confirmed"
    assert verdict("old.gen:ok", "list:present").verdict == "generation_unverified"
    assert verdict("old.gen:ok").verdict == "insufficient_evidence"


def test_claims_never_count_as_evidence():
    decision = verdict("claim:works", "connect:refused", "noise:gpu")
    assert decision.evidence == ("o2",)


def test_only_a_real_text_proves_generation():
    for facts in (["health:ok"], ["list:present"], ["gen:empty"], ["gen:other"], ["old.gen:ok"]):
        assert not verdict(*facts).proven
    assert verdict("gen:ok").proven


def test_next_checks_follow_the_cause():
    assert verdict("list:similar").checks == ("fix_model_id",)
    assert verdict("list:empty").checks == ("install_model",)
    assert verdict("connect:refused", "listen:elsewhere").checks == ("confirm_port",)
    assert verdict("connect:refused", "listen:crashed").checks == ("check_engine_logs", "start_server")
    assert verdict("route:wrong").checks == ("confirm_base_path",)
    assert verdict("route:stranger").checks == ("confirm_port",)
    assert verdict("auth:denied").checks == ("check_credentials",)
    assert verdict("gen:ok").checks == ("none",)


# --- corpus ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cases():
    return corpus.load()


def test_shipped_file_is_exactly_what_the_generator_produces(cases):
    assert corpus.generate() == cases


def test_size_balance_and_frozen_splits(cases):
    assert 100 <= len(cases) <= 300
    by_split = Counter(c["split"] for c in cases)
    assert set(by_split) == {"train", "validation", "test", "ood"}
    for name in ("train", "validation", "test"):
        labels = Counter(c["label"] for c in cases if c["split"] == name)
        assert set(labels) == set(policy.VERDICTS) and len(set(labels.values())) == 1
    assert {c["label"] for c in cases if c["split"] == "ood"} == set(policy.VERDICTS)


def test_no_family_crosses_a_split_and_no_test_case_resembles_a_training_case(cases):
    made = {n: [c["id"] for c in cases if c["split"] == n] for n in splits.NAMES}
    assert splits.leaks(cases, made, threshold=0.6) == []


def kind(case):
    """The measurements that decide a case, without their wording."""
    cited = set(json.loads(case["completion"])["evidence"])
    facts = {f["fact"] for f in case["meta"]["facts"] if f["id"] in cited}
    if case["label"] == "contradictory_evidence":  # the sort of conflict, not each of its many pairs
        subjects = {f.split(":")[0] for f in facts}
        return (case["label"], ("connect",) if "connect" in subjects else tuple(sorted(subjects)))
    return (case["label"], tuple(sorted(facts)))


def test_the_test_split_only_asks_for_kinds_of_proof_that_training_shows(cases):
    """Found by the review of 2026-12-24: whole kinds of situations were tested without ever being taught."""
    kinds = {name: {kind(c) for c in cases if c["split"] == name} for name in ("train", "validation", "test")}
    assert kinds["test"] <= kinds["train"] and kinds["validation"] <= kinds["train"]


def test_the_test_split_covers_the_situation_that_motivates_the_project(cases):
    """The model is listed, nothing was generated: HTTP 200 on a list proves no generation."""
    assert ("generation_unverified", ("list:present",)) in {kind(c) for c in cases if c["split"] == "test"}


def test_every_label_is_recomputed_from_the_facts(cases):
    for case in cases:
        facts = [Fact.parse(f["id"], f["fact"]) for f in case["meta"]["facts"]]
        decision = decide(facts)
        assert case["label"] == decision.verdict, case["id"]
        assert json.loads(case["completion"]) == decision.answer()


def test_observation_numbers_match_the_text(cases):
    for case in cases:
        text = body_text(case)
        for fact in case["meta"]["facts"]:
            assert f"\n{fact['id']}. " in text
        assert "{" not in text.split("Observations:")[0]


def test_no_two_cases_are_identical_and_no_slot_is_left(cases):
    texts = [body_text(c) for c in cases]
    assert len(set(texts)) == len(texts)
    assert not [t for t in texts if "{port" in t or "{model" in t or "{base" in t or "{s}" in t]


def test_shape_alone_does_not_give_the_answer(cases):
    """Guessing from the number of observations or the engine must stay close to chance."""
    for feature in (lambda c: len(c["meta"]["facts"]), lambda c: c["meta"]["engine"]):
        best = {}
        for case in (c for c in cases if c["split"] == "train"):
            best.setdefault(feature(case), Counter())[case["label"]] += 1
        test = [c for c in cases if c["split"] == "test"]
        hits = sum(best.get(feature(c), Counter({"?": 1})).most_common(1)[0][0] == c["label"] for c in test)
        assert hits / len(test) < 0.35


def test_corpus_passes_the_same_checks_as_user_data(cases):
    report = corpus.built().report
    assert report["blocking"] == []
    assert report["leak_count"] == 0
    assert report["sensitive"]["findings"] == 0


# --- scorer ------------------------------------------------------------------------------------


GOLD = {"evidence": ["o1"], "verdict": "server_unreachable", "generation_proven": False, "next_checks": ["start_server", "confirm_port"]}


@pytest.fixture
def case(cases):
    facts = [{"id": "o1", "fact": "connect:refused"}, {"id": "o2", "fact": "noise:gpu"}]
    return {"id": "x", "label": "server_unreachable", "completion": json.dumps(GOLD), "meta": {"facts": facts}}


def score(case, answer):
    return scorer.score(case, answer if isinstance(answer, str) else json.dumps(answer))


def test_perfect_answer(case):
    result = score(case, GOLD)
    assert result["schema_valid"] and result["correct"] and result["evidence_ok"] and result["checks_ok"]
    assert not result["unjustified"] and not result["invented"]


def test_a_right_answer_in_a_code_block_is_right_but_not_valid(case):
    result = score(case, f"Sure!\n```json\n{json.dumps(GOLD)}\n```")
    assert result["correct"] and not result["schema_valid"]


@pytest.mark.parametrize("text", ["", "I think the server is down.", "{", "[1]", '{"verdict": ["x"]}', '{"verdict": NaN}', "{" * 5000])
def test_unreadable_answers_are_wrong_without_crashing(case, text):
    result = score(case, text)
    assert not result["schema_valid"] and not result["correct"] and not result["unjustified"]


def test_a_right_verdict_with_a_false_proof_is_not_a_right_answer(case):
    result = score(case, {**GOLD, "generation_proven": True})
    assert result["false_proof"] and not result["correct"]


def test_inventions_are_counted(case):
    assert score(case, {**GOLD, "evidence": ["o9"]})["invented"]
    assert score(case, {**GOLD, "next_checks": ["reinstall_windows"]})["invented"]


def test_claiming_more_than_the_facts_prove_is_unjustified(case):
    assert score(case, {**GOLD, "generation_proven": True})["unjustified"]
    assert score(case, {**GOLD, "verdict": "generation_confirmed"})["unjustified"]
    unclear = {**case, "label": "insufficient_evidence", "meta": {"facts": [{"id": "o1", "fact": "health:ok"}]}}
    assert score(unclear, GOLD)["unjustified"]  # a definite cause without proof
    assert not score(unclear, {**GOLD, "verdict": "contradictory_evidence"})["unjustified"]  # wrong, yet cautious


def test_cited_noise_is_not_good_evidence(case):
    assert not score(case, {**GOLD, "evidence": ["o1", "o2"]})["evidence_ok"]
    assert not score(case, {**GOLD, "evidence": []})["evidence_ok"]


def test_a_contradiction_needs_two_observations(case):
    conflict = {**case, "meta": {"facts": [{"id": "o1", "fact": "list:present"}, {"id": "o2", "fact": "list:absent"}]}}
    answer = {**GOLD, "verdict": "contradictory_evidence"}
    assert not score(conflict, {**answer, "evidence": ["o1"]})["evidence_ok"]
    assert score(conflict, {**answer, "evidence": ["o2", "o1"]})["evidence_ok"]


# --- baselines -------------------------------------------------------------------------------------


def test_rules_baseline_answers_every_case_with_a_valid_object(cases):
    for case in cases:
        assert scorer.score(case, rules.answer(body_text(case)))["schema_valid"], case["id"]


def test_rules_baseline_handles_its_development_split(cases):
    train = [c for c in cases if c["split"] == "train"]
    right = sum(scorer.score(c, rules.answer(body_text(c)))["correct"] for c in train)
    assert right / len(train) >= 0.9


def alternatives(pattern):
    """The branches of "a|b|c", without cutting inside parentheses or brackets."""
    found, depth, current, escaped = [], 0, "", False
    for char in pattern:
        depth += 0 if escaped else {"(": 1, "[": 1, ")": -1, "]": -1}.get(char, 0)
        if char == "|" and depth == 0:
            found.append(current)
            current = ""
        else:
            current += char
        escaped = char == "\\" and not escaped
    return [*found, current]


def test_the_rules_only_contain_what_training_shows(cases):
    """The author also wrote the test scenarios, so a promise is not enough: each branch must match a training line."""
    import re

    lines = [line.partition(". ")[2] for c in cases if c["split"] == "train" for line in body_text(c).partition("Observations:\n")[2].splitlines()]
    unseen = [branch for pattern in rules.SOURCES for branch in alternatives(pattern) if not any(re.search(branch, line, re.I) for line in lines)]
    assert unseen == []


def test_engineered_prompt_only_uses_training_cases(cases):
    text = prompts.engineered(cases)
    for case in cases:
        if case["split"] != "train":
            assert body_text(case) not in text
    assert "contradictory_evidence" in text and text.startswith(prompts.SHORT)


def test_the_published_schema_says_what_the_scorer_checks():
    schema = json.loads(corpus.FILE.with_name("diagnostic.schema.json").read_text(encoding="utf-8"))
    assert schema == scorer.schema()
    fields = schema["properties"]
    assert set(schema["required"]) == set(fields) == scorer.KEYS and schema["additionalProperties"] is False
    assert tuple(fields["verdict"]["enum"]) == policy.VERDICTS and tuple(fields["next_checks"]["items"]["enum"]) == policy.CHECKS
    for case in corpus.load():
        assert scorer.score(case, case["completion"])["schema_valid"]
