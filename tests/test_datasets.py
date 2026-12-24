import json

import pytest

from local_ai_forge.datasets import near, readers, records, sensitive, splits
from local_ai_forge.datasets.build import build
from local_ai_forge.errors import ForgeError

DETAILS = {"source": "written for this test", "license": "CC0-1.0"}


def rows(n, groups=10):
    topics = ["kettle", "bicycle", "harbour", "violin", "orchard", "glacier", "lantern", "compass", "quarry", "theatre", "meadow", "furnace"]
    return [
        {
            "question": f"Explain how the {topics[i % groups]} number {i} relates to {topics[(i * 5 + 1) % 12]} and {topics[(i * 7 + 2) % 12]}",
            "answer": f"Answer about {topics[i % groups]}",
            "family": topics[i % groups],
        }
        for i in range(n)
    ]


# --- reading ---------------------------------------------------------------------


def test_jsonl_keeps_good_lines_and_reports_bad_ones_with_their_number():
    data = b'{"a": 1}\n\nnot json\n[1,2]\n{"a": 2}\n'
    read = readers.read(data, "x.jsonl")
    assert [r["a"] for r in read["rows"]] == [1, 2]
    assert [(i["code"], i["row"]) for i in read["issues"]] == [("invalid_json", 3), ("not_an_object", 4)]


def test_csv_delimiter_bom_and_quotes_are_handled():
    data = '\ufeffquestion;answer\n"a;b";"line 1\nline 2"\n'.encode()
    read = readers.read(data, "x.csv")
    assert read["rows"] == [{"question": "a;b", "answer": "line 1\nline 2"}]
    assert read["fields"] == ["question", "answer"]


def test_csv_row_with_too_many_cells_is_reported():
    read = readers.read(b"q,a\n1,2,3\n4,5\n", "x.csv")
    assert read["rows"] == [{"q": "4", "a": "5"}]
    assert read["issues"][0]["code"] == "wrong_cell_count"


@pytest.mark.parametrize(
    ("data", "name", "code"),
    [
        (b"", "x.jsonl", "empty_file"),
        (b"MZ\x00\x01\x02", "x.jsonl", "binary_file"),
        (b"{}", "x.parquet", "unsupported_format"),
    ],
)
def test_unusable_files_are_refused_with_a_reason(data, name, code):
    with pytest.raises(ForgeError) as caught:
        readers.read(data, name)
    assert caught.value.code == code


def test_oversized_file_is_refused(monkeypatch):
    monkeypatch.setattr(readers, "MAX_BYTES", 10)
    with pytest.raises(ForgeError) as caught:
        readers.read(b'{"a": "0123456789"}', "x.jsonl")
    assert caught.value.code == "file_too_large"


# --- mapping ---------------------------------------------------------------------


def test_common_layouts_are_recognised():
    assert records.suggest(["instruction", "input", "output"])["prompt"] == "instruction"
    assert records.suggest(["instruction", "input", "output"])["context"] == "input"
    assert records.suggest(["messages", "id"]) == {**records.EMPTY, "kind": "messages", "messages": "messages", "id": "id"}
    assert records.suggest(["conversations"])["messages"] == "conversations"
    assert records.suggest(["foo", "bar"])["prompt"] is None


def test_prompt_and_completion_become_a_canonical_record():
    mapping = {**records.EMPTY, "prompt": "q", "context": "c", "completion": "a", "group": "g", "system_text": "Be brief."}
    made, issues = records.convert([{"q": "Hi", "c": "there", "a": "Yo", "g": "greet"}], mapping)
    assert issues == []
    assert made == [
        {
            "id": "row-000001",
            "group": "greet",
            "label": None,
            "split": None,
            "prompt": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi\n\nthere"}],
            "completion": "Yo",
        }
    ]


def test_chat_layouts_use_the_last_assistant_turn_as_the_target():
    chat = [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Yo"}, {"from": "human", "value": "Bye"}, {"from": "gpt", "value": "Ciao"}]
    made, issues = records.convert([{"c": chat}], {**records.EMPTY, "kind": "messages", "messages": "c"})
    assert issues == []
    assert [m["role"] for m in made[0]["prompt"]] == ["user", "assistant", "user"]
    assert made[0]["completion"] == "Ciao"


@pytest.mark.parametrize(
    ("row", "code"),
    [
        ({"q": "", "a": "x"}, "empty_prompt"),
        ({"q": "x", "a": "  "}, "empty_completion"),
        ({"a": "x"}, "missing_field"),
        ({"q": {"deep": 1}, "a": "x"}, "not_text"),
        ({"q": "caf\ufffd", "a": "x"}, "broken_characters"),
    ],
)
def test_unusable_rows_are_reported_not_guessed(row, code):
    made, issues = records.convert([row], {**records.EMPTY, "prompt": "q", "completion": "a"})
    assert [i["code"] for i in issues] == [code]
    assert made == [] or code == "broken_characters"


def test_mapping_to_a_field_that_does_not_exist_is_refused():
    with pytest.raises(ForgeError) as caught:
        records.check_mapping({**records.EMPTY, "prompt": "nope", "completion": "a"}, ["q", "a"])
    assert caught.value.code == "invalid_mapping"


# --- near duplicates -----------------------------------------------------------------


def test_template_variants_are_near_duplicates_even_when_numbers_change():
    a = "The server at port 8080 refused the connection after 12 ms, and nothing else was checked by the probe"
    b = "The server at port 11434 refused the connection after 3 ms, and nothing else was checked by the probe"
    c = "A completely different sentence about orchards, violins and the harbour at dawn in early winter light"
    assert near.similarity(a, b) == 1.0
    assert near.similarity(a, c) < 0.1
    assert near.clusters([a, c, b], 0.8) == [[0, 2]]


def test_near_duplicate_search_scales_and_is_deterministic():
    texts = [
        f"alpha{i} beta{i * 3} gamma{i * 7} delta{i * 11} epsilon{i * 13} zeta".replace("0", "x").translate(str.maketrans("123456789", "abcdefghi"))
        for i in range(1500)
    ]
    texts[700] = texts[10] + " extra"
    found = near.clusters(texts, 0.6)
    assert [10, 700] in found
    assert found == near.clusters(texts, 0.6)


# --- sensitive data --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("write to jane.doe@realcompany.com today", "email"),
        ("token hf_" + "aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3z", "api_key"),
        ("export OPENAI_API_KEY=sk-proj-" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4", "api_key"),
        ("-----BEGIN RSA PRIVATE KEY-----", "private_key"),
        ("card 4111 1111 1111 1111 exp", "card_number"),
        ("IBAN FR14 2004 1010 0505 0001 3M02 606", "iban"),
        (r"open C:\Users" r"\jane.roe\Documents\x.txt", "user_path"),
        ("log from /home/" + "jroe/app", "user_path"),
        ("client at 81.2.69.142 connected", "public_ip"),
        ("call +33 6 12 34 56 78 now", "phone"),
        ("password: hunter2-very-secret", "password"),
    ],
)
def test_sensitive_values_are_found_and_never_shown_in_full(text, code):
    found = sensitive.scan(text)
    assert [f["code"] for f in found] == [code]
    secret = text[found[0]["start"] : found[0]["end"]]
    assert secret not in found[0]["excerpt"]


@pytest.mark.parametrize(
    "text",
    [
        "http://127.0.0.1:11434/v1 and 192.168.1.20 and 0.0.0.0",
        "mail user@example.com",
        "version 1.2.3.4-beta",
        r"C:\Users\<you>\models",
        "/home/user/models",
        "id 4111 1111 1111 1112",
        "model qwen2.5:0.5b, latency 1203 ms, 2026-12-24",
    ],
)
def test_harmless_technical_text_is_not_flagged(text):
    assert sensitive.scan(text) == []


def test_redaction_replaces_the_value_with_its_kind():
    assert sensitive.redact("mail jane@realcompany.com or +33 6 12 34 56 78") == "mail [EMAIL] or [PHONE]"


# --- splits and leakage -------------------------------------------------------------------


def make(n, groups):
    return [
        {"id": f"r{i}", "group": f"g{i % groups}", "label": f"l{i % groups % 2}", "prompt": [{"role": "user", "content": str(i)}], "completion": "x"}
        for i in range(n)
    ]


def test_a_group_never_crosses_splits_and_the_result_is_reproducible():
    data = make(200, 20)
    first = splits.assign(data, {"train": 0.7, "validation": 0.1, "test": 0.2}, seed=3)
    assert first == splits.assign(list(reversed(data)), {"train": 0.7, "validation": 0.1, "test": 0.2}, seed=3)
    assert first != splits.assign(data, {"train": 0.7, "validation": 0.1, "test": 0.2}, seed=4)
    owner = {}
    for name, members in first.items():
        for identifier in members:
            assert owner.setdefault(f"g{int(identifier[1:]) % 20}", name) == name
    assert {k: len(v) for k, v in first.items()} == {"train": 140, "validation": 20, "test": 40}


def test_splits_keep_every_label_in_train_and_test():
    data = make(200, 20)
    made = splits.assign(data, {"train": 0.7, "validation": 0.1, "test": 0.2}, seed=3)
    label = {r["id"]: r["label"] for r in data}
    assert {label[i] for i in made["train"]} == {label[i] for i in made["test"]} == {"l0", "l1"}


def test_too_few_groups_is_an_error_not_a_silent_random_split():
    with pytest.raises(ForgeError) as caught:
        splits.assign(make(100, 2), {"train": 0.7, "validation": 0.1, "test": 0.2}, seed=1)
    assert caught.value.code == "too_few_groups"


def test_leaks_between_train_and_evaluation_are_found():
    data = [
        {
            "id": "a",
            "group": "g1",
            "prompt": [{"role": "user", "content": "The server at port 8080 refused the connection after a short delay"}],
            "completion": "x",
        },
        {
            "id": "b",
            "group": "g2",
            "prompt": [{"role": "user", "content": "The server at port 9090 refused the connection after a short delay"}],
            "completion": "x",
        },
        {
            "id": "c",
            "group": "g1",
            "prompt": [{"role": "user", "content": "Something unrelated about gardens and the long summer evenings"}],
            "completion": "y",
        },
    ]
    leaks = splits.leaks(data, {"train": ["a"], "test": ["b", "c"]}, 0.8)
    assert {(x["kind"], x["train"], x["other"]) for x in leaks} == {("near_duplicate", "a", "b"), ("same_group", "a", "c")}


# --- the whole build ----------------------------------------------------------------------


def decide(**changes):
    base = {
        "mapping": {**records.EMPTY, "prompt": "question", "completion": "answer", "group": "family"},
        "drop": [],
        "redact": False,
        "grouping": "field",
        "acknowledged": [],
        "details": DETAILS,
        "split": {"train": 0.7, "validation": 0.1, "test": 0.2, "seed": 7},
    }
    return {**base, **changes}


def test_a_clean_dataset_is_ready_to_seal():
    built = build(rows(120), decide())
    assert built.report["blocking"] == []
    assert sum(len(v) for v in built.splits.values()) == len(built.records) == 120


def test_missing_licence_or_source_blocks_sealing():
    built = build(rows(120), decide(details={"source": "", "license": ""}))
    assert {"missing_source", "missing_license"} <= set(built.report["blocking"])


def test_duplicates_block_until_dropped_and_conflicts_are_named():
    data = [*rows(120), rows(120)[3], {**rows(120)[4], "answer": "Something else"}]
    built = build(data, decide())
    assert built.report["duplicates"]["exact"] == 1
    assert built.report["duplicates"]["conflicting"] == 1
    assert {"exact_duplicates", "conflicting_answers"} <= set(built.report["blocking"])
    fixed = build(data, decide(drop=["duplicates", "conflicts"]))
    assert fixed.report["blocking"] == []
    assert len(fixed.records) == 119  # both contradictory answers are removed, not just one


def test_sensitive_values_block_until_a_decision_is_made():
    data = rows(120)
    data[5]["question"] += " write to jane@realcompany.com"
    assert "sensitive_data" in build(data, decide()).report["blocking"]
    redacted = build(data, decide(redact=True))
    assert redacted.report["blocking"] == []
    assert "[EMAIL]" in json.dumps(redacted.records)
    assert "jane@realcompany.com" not in json.dumps([redacted.records, redacted.report])
    assert len(build(data, decide(drop=["sensitive"])).records) == 119
    assert build(data, decide(acknowledged=["sensitive_data"])).report["blocking"] == []


def test_without_a_group_field_near_duplicates_become_the_groups():
    data = [
        {"question": f"Server number {i} on port {8000 + i} says {w} {w}ly about the {w} thing today", "answer": w}
        for i, w in enumerate(["quiet", "loud", "calm", "swift", "bold", "proud", "warm", "neat", "rare", "safe"] * 6)
    ]
    decided = decide(grouping="near_duplicates")
    decided["mapping"] = {**records.EMPTY, "prompt": "question", "completion": "answer"}
    built = build(data, decided)
    assert len({r["group"] for r in built.records}) == 10
    assert built.report["leaks"] == []


def test_a_leaky_split_column_blocks_sealing():
    data = [{**r, "split": "test" if i % 10 == 0 else "train"} for i, r in enumerate(rows(120, groups=7))]
    decided = decide(split={"field": "split"})
    built = build(data, decided)
    assert "leakage" in built.report["blocking"]
    assert built.report["leaks"][0]["kind"] == "same_group"
