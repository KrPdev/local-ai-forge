import json

import pytest

from local_ai_forge.errors import ForgeError
from local_ai_forge.models import architecture, catalog
from local_ai_forge.preflight import check, estimate, probe, recipes

GB = 10**9
QWEN = architecture.parse(catalog.get("qwen2.5-0.5b-instruct")["config"])
BIG = architecture.parse(catalog.get("qwen2.5-1.5b-instruct")["config"])


def recipe(**changes):
    return recipes.validate({**recipes.profile("balanced"), **changes})


def vram(arch, **changes):
    return estimate.memory(arch, recipe(**changes), "cuda")["accelerator"]


# --- recipes ------------------------------------------------------------------------


def test_profiles_are_valid_and_conservative_needs_less():
    small, medium = (recipes.validate(recipes.profile(n)) for n in ("conservative", "balanced"))
    assert small["rank"] == 8 and medium["rank"] == 16
    assert all(p["micro_batch"] == 1 and p["gradient_checkpointing"] for p in (small, medium))
    low = estimate.memory(QWEN, small, "cuda")["accelerator"]["expected"]
    assert low < estimate.memory(QWEN, medium, "cuda")["accelerator"]["expected"]


@pytest.mark.parametrize(
    "change",
    [
        {"rank": 0},
        {"rank": 512},
        {"rank": 8.5},
        {"rank": True},
        {"learning_rate": 0},
        {"learning_rate": float("nan")},
        {"learning_rate": "1e-4"},
        {"context": 100_000},
        {"method": "full"},
        {"targets": "everything"},
        {"precision": "int8"},
        {"epochs": -1},
        {"surprise": 1},
        {"seed": -5},
        {"dropout": 1.0},
    ],
)
def test_impossible_recipes_are_refused(change):
    with pytest.raises(ForgeError) as caught:
        recipe(**change)
    assert caught.value.code == "invalid_recipe"


# --- estimates ---------------------------------------------------------------------------


def test_estimate_is_itemised_and_grows_with_what_costs_memory():
    base = vram(QWEN)
    assert base["expected"] == sum(i["bytes"] for i in base["items"])
    assert base["low"] < base["expected"] < base["high"]
    assert {i["key"] for i in base["items"]} == {"weights", "adapter", "activations", "logits", "runtime"}
    assert vram(QWEN, context=1024)["expected"] > base["expected"]
    assert vram(QWEN, gradient_checkpointing=False)["expected"] > base["expected"]
    assert vram(QWEN, micro_batch=4)["expected"] > base["expected"]
    assert vram(BIG)["expected"] > base["expected"]


def test_weights_item_is_exact_for_half_precision():
    weights = next(i for i in vram(QWEN, method="lora", precision="bf16")["items"] if i["key"] == "weights")
    assert weights["bytes"] == 494_032_768 * 2


def test_four_bit_only_shrinks_the_linear_layers():
    weights = next(i for i in vram(QWEN, method="qlora")["items"] if i["key"] == "weights")["bytes"]
    embeddings = 151_936 * 896 * 2
    assert embeddings < weights < 494_032_768 * 2 * 0.55


def test_context_is_rounded_like_the_trainer_does():
    assert vram(QWEN, context=300)["expected"] == vram(QWEN, context=384)["expected"]


# --- probes ---------------------------------------------------------------------------------


def test_nvidia_output_is_parsed_and_garbage_is_not_trusted():
    good = "NVIDIA GeForce RTX 4060, 610.88, 8188, 1736, 6221\n"
    assert probe.parse_gpu(good) == [{"name": "NVIDIA GeForce RTX 4060", "driver": "610.88", "total": 8188 * 2**20, "used": 1736 * 2**20, "free": 6221 * 2**20}]
    assert probe.parse_gpu("No devices were found\n") == []
    assert probe.parse_gpu("X, 1, [N/A], 1, 2\n") == []


def test_the_real_machine_can_be_measured(tmp_path):
    seen = probe.machine(tmp_path)
    assert seen["memory"]["total"] > seen["memory"]["available"] > 0
    assert seen["disk"]["free"] > 0
    assert seen["measured_at"]
    assert isinstance(seen["gpus"], list)


# --- verdict ------------------------------------------------------------------------------------


def machine(free_vram=6.5, ram=8.0, commit=12.0, disk=100.0, gpu=True):
    return {
        "measured_at": "2026-12-24T00:00:00.000Z",
        "system": {"os": "Windows", "version": "11", "wsl": False},
        "gpus": [{"name": "RTX 4060", "driver": "610.88", "total": 8 * GB, "used": 0, "free": int(free_vram * GB)}] if gpu else [],
        "memory": {"total": 16 * GB, "available": int(ram * GB), "commit_available": int(commit * GB)},
        "disk": {"free": int(disk * GB), "total": 500 * GB},
    }


CUDA = {"ready": True, "device": "cuda", "bf16": True, "bitsandbytes": True, "versions": {"torch": "2.16.0+cu132"}}
CPU = {"ready": True, "device": "cpu", "bf16": False, "bitsandbytes": False, "versions": {"torch": "2.16.0+cpu"}}
MODEL = {"kind": "catalog", "info": {"config": catalog.get("qwen2.5-0.5b-instruct")["config"], "problems": [], "license": "apache-2.0"}}
DATASET = {
    "status": "sealed",
    "info": {
        "report": {"leak_count": 0, "lengths": {"estimated_tokens_p95": 380}, "splits": {"train": {"records": 160}, "test": {"records": 60, "groups": 24}}}
    },
}


def judge(**changes):
    given = {"machine": machine(), "environment": CUDA, "model": MODEL, "dataset": DATASET, "recipe": recipe(), **changes}
    return check.judge(**given)


def codes(report, level):
    return {c["code"] for c in report["checks"] if c["level"] == level}


def test_a_reasonable_setup_is_ready_and_shows_estimate_next_to_measure():
    report = judge()
    assert report["verdict"] == "ready"
    assert report["budget"]["accelerator"]["measured_free"] == int(6.5 * GB)
    assert report["budget"]["accelerator"]["estimated"]["expected"] < 6.5 * GB
    assert report["budget"]["duration"] is None  # never estimated before a measurement


def test_too_little_memory_blocks_and_says_what_to_change():
    report = judge(machine=machine(free_vram=1.0))
    assert report["verdict"] == "blocked"
    found = next(c for c in report["checks"] if c["code"] == "accelerator_memory")
    assert found["level"] == "error"
    assert found["hint"]


@pytest.mark.parametrize(
    ("method", "graphics", "process", "promised"),
    [("lora", 1.98, 2.61, 5.73), ("qlora", 1.45, 2.63, 5.21)],
)
def test_the_estimate_agrees_with_what_was_measured(method, graphics, process, promised):
    """Qwen2.5-0.5B on an RTX 4060 under Windows, 2026-12-24. The first version was 18% too low for the ordinary memory."""
    need = estimate.memory(QWEN, {**recipes.profile("conservative"), "method": method}, "cuda", "win32")
    assert need["accelerator"]["high"] >= graphics * GB
    for part, seen in (("memory", process), ("commit", promised)):
        assert seen * GB <= need[part]["expected"] * 1.02 and need[part]["expected"] <= seen * GB * 1.25


def test_memory_of_a_mac_is_read_from_its_own_tools():
    counts = {"free": 1000, "active": 5000, "inactive": 2000, "speculative": 100, "wired down": 900, "purgeable": 50}
    pages = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n" + "".join(f"Pages {k}:   {v}.\n" for k, v in counts.items())
    found = probe.parse_mac(pages, "vm.swapusage: total = 2048.00M  used = 1024.00M  free = 1024.00M  (encrypted)", 16 * 2**30)
    assert found["available"] == 3150 * 16384 and found["commit_total"] == 18 * 2**30 and found["commit_available"] == 3150 * 16384 + 2**30


def test_memory_is_measured_on_this_system():
    found = probe.memory()
    assert 0 < found["available"] <= found["total"] <= found["commit_total"]


def test_a_tight_fit_is_a_warning_not_a_promise():
    need = estimate.memory(QWEN, recipe(), "cuda")["accelerator"]
    report = judge(machine=machine(free_vram=(need["expected"] * 1.05) / GB))
    assert report["verdict"] == "ready_with_warnings"
    assert "accelerator_memory" in codes(report, "warning")


def test_windows_commit_limit_is_checked_even_when_memory_looks_free():
    report = judge(machine=machine(ram=8.0, commit=1.0))
    assert "commit_memory" in codes(report, "error")


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"environment": {"ready": False}}, "environment"),
        ({"model": None}, "model"),
        ({"dataset": None}, "dataset"),
        ({"dataset": {"status": "draft", "info": {"report": None}}}, "dataset"),
        ({"environment": CPU, "recipe": recipe(method="qlora")}, "quantization"),
        ({"environment": {**CUDA, "bf16": False}, "recipe": recipe(precision="bf16")}, "precision"),
        ({"machine": machine(disk=0.2)}, "disk"),
        ({"model": {**MODEL, "info": {**MODEL["info"], "problems": [{"code": "remote_code", "severity": "error", "message": "x"}]}}}, "model_problem"),
    ],
)
def test_incompatible_configurations_are_blocked(changes, code):
    report = judge(**changes)
    assert report["verdict"] == "blocked"
    assert code in codes(report, "error")


def test_examples_longer_than_the_context_are_announced():
    long = {**DATASET, "info": {"report": {**DATASET["info"]["report"], "lengths": {"estimated_tokens_p95": 900}}}}
    assert "context_length" in codes(judge(dataset=long), "warning")


def test_real_model_on_cpu_is_announced_as_very_slow():
    assert "slow_device" in codes(judge(environment=CPU, recipe=recipe(precision="fp32"), machine=machine(gpu=False)), "warning")


def test_the_estimate_contains_what_was_really_measured_on_a_processor():
    """Training of the micro model on 2026-12-24, Windows 11, locked stack: the only measured point so far."""
    config = {"model_type": "qwen2", "hidden_size": 128, "intermediate_size": 384, "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2}
    shape = architecture.parse({**config, "vocab_size": 1536, "tie_word_embeddings": True, "max_position_embeddings": 2048})
    need = estimate.memory(shape, recipe(), "cpu")
    assert need["memory"]["low"] < 484_171_776 < need["memory"]["high"]
    assert need["commit"]["low"] < 938_512_384 < need["commit"]["high"]


def test_a_small_test_set_is_announced_before_the_training():
    few = json.loads(json.dumps(DATASET))
    few["info"]["report"]["splits"]["test"]["groups"] = 5
    report = judge(dataset=few)
    assert "small_test" in codes(report, "warning") and report["verdict"] == "ready_with_warnings"
    assert "small_test" not in codes(judge(), "warning")
