"""The real backend: Transformers, PEFT and TRL, always offline, never running model code.

Every claim in a result is measured here: finite losses and gradients, an adapter that
changed, a base model that did not, and saved files that load again and speak.
"""

from __future__ import annotations

import gc
import hashlib
import math
import statistics
import time
from pathlib import Path
from typing import Any

from .. import fsio
from ..errors import ForgeError
from ..jobs import checkpoints
from ..models import inspect
from ..preflight.recipes import steps as planned_steps
from . import usage
from .runtime import Cancelled, Worker

TARGETS = {
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "attention+mlp": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}
REHEARSAL = 3  # steps
RESERVE = 300 * 2**20  # graphics memory left to the screen and other programs

# --- loading ---------------------------------------------------------------------------


def _device(worker: Worker) -> str:
    import torch

    wanted = worker.spec.get("device", "auto")
    if wanted == "cuda" and not torch.cuda.is_available():
        raise ForgeError("no_cuda", "PyTorch cannot use the graphics card.", "Check the driver, or train on the processor.")
    device = "cuda" if wanted != "cpu" and torch.cuda.is_available() else "cpu"
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        # Without this limit Windows silently continues in ordinary memory, many times slower.
        torch.cuda.set_per_process_memory_fraction(max(0.05, min(0.98, (free - RESERVE) / total)))
        torch.cuda.reset_peak_memory_stats()
    elif threads := worker.spec.get("threads"):
        torch.set_num_threads(threads)
    return device


def _precision(recipe: dict[str, Any], device: str) -> str:
    import torch

    if recipe.get("precision", "auto") != "auto":
        return recipe["precision"]
    return ("bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16") if device == "cuda" else "fp32"


def _load(path: Path, device: str, precision: str, quantized: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    options: dict[str, Any] = {}
    if quantized:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype
        )
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=dtype,
        device_map={"": 0} if device == "cuda" else None,
        attn_implementation="sdpa",
        **options,
    )
    # The files of a model may ask for a repetition penalty or a temperature (Qwen2.5 does, 1.1), and every option that a
    # request leaves open would take that value. Only the end of a turn is kept.
    stops = model.generation_config.eos_token_id or tokenizer.eos_token_id
    model.generation_config = GenerationConfig(do_sample=False, repetition_penalty=1.0, eos_token_id=stops, pad_token_id=tokenizer.pad_token_id)
    return model, tokenizer


def _base(spec: dict[str, Any]) -> Path:
    """The files may have changed while the job was waiting: check them just before they are loaded."""
    path = Path(spec["model"]["path"])
    if "manifest" in spec["model"]:
        inspect.intact(path, spec["model"]["manifest"])
    return path


def _with_adapter(model, folder: Path, expected: str | None = None):
    from peft import PeftModel

    if expected and fsio.sha256_file(folder / "adapter_model.safetensors") != expected:
        raise ForgeError("output_corrupt", "The adapter changed since it was trained.", "Do not use it. Train again.")

    return PeftModel.from_pretrained(model, folder, is_trainable=False, local_files_only=True)


def _release(device: str) -> None:
    import torch

    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def _memory(device: str) -> dict[str, Any]:
    import torch

    found: dict[str, Any] = dict(usage.memory())
    if device == "cuda":
        found |= {"accelerator_allocated": torch.cuda.max_memory_allocated(), "accelerator_reserved": torch.cuda.max_memory_reserved()}
    return found


def _versions(device: str) -> dict[str, str]:
    import accelerate
    import datasets
    import peft
    import tokenizers
    import torch
    import transformers
    import trl

    found = {m.__name__: m.__version__ for m in (torch, transformers, peft, trl, accelerate, datasets, tokenizers)}
    if device == "cuda":
        found |= {"cuda": torch.version.cuda, "device": torch.cuda.get_device_name()}
    return found


# --- fingerprints of what is in memory ----------------------------------------------------


def _bytes(tensor) -> bytes:
    import torch

    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _digest(model, adapter: bool) -> str:
    """SHA-256 of the adapter weights, or of every other weight."""
    result = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters(), key=lambda item: item[0]):
        if ("lora_" in name) == adapter:
            result.update(name.encode())
            result.update(_bytes(parameter.data))
    return result.hexdigest()


# --- generation -------------------------------------------------------------------------------


def _generate(model, tokenizer, prompt: list[dict[str, str]], limit: int, device: str) -> dict[str, Any]:
    """Greedy, one request at a time, with the same settings for every contender."""
    import torch
    from transformers import GenerationConfig

    stops = model.generation_config.eos_token_id
    settings = GenerationConfig(do_sample=False, repetition_penalty=1.0, max_new_tokens=limit, eos_token_id=stops, pad_token_id=tokenizer.pad_token_id)
    encoded = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(device)
    if device == "cuda":
        torch.cuda.synchronize()
    began = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**encoded, generation_config=settings)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - began
    new = out[0, encoded["input_ids"].shape[1] :].tolist()
    return {
        "text": tokenizer.decode(new, skip_special_tokens=True),
        "seconds": round(seconds, 4),
        "tokens": len(new),
        "prompt_tokens": encoded["input_ids"].shape[1],
        "cut": len(new) >= limit,
    }


# --- training --------------------------------------------------------------------------------------


def _lengths(tokenizer, rows: list[dict[str, Any]]) -> list[int]:
    turns = [[*r["prompt"], {"role": "assistant", "content": r["completion"]}] for r in rows]
    return [len(ids) for ids in tokenizer.apply_chat_template(turns, return_dict=True)["input_ids"]] if turns else []


def _learns_answers_only(trainer, tokenizer, rows: list[dict[str, Any]]) -> bool:
    """Decode the tokens that the loss is computed on: they must be the answer, and nothing of the question."""
    for index, row in enumerate(rows[:3]):
        batch = trainer.data_collator([trainer.train_dataset[index]])
        learned = batch["input_ids"][0][batch["labels"][0] != -100]
        if tokenizer.decode(learned, skip_special_tokens=True).strip() != row["completion"].strip():
            return False
    return True


FIRST = {"first_loss": None, "last_loss": None, "largest_gradient": 0.0, "best_validation": None}
SKIPS = 10  # FP16 starts with a scale that is too high on purpose, and skips a few steps while it finds the right one


def _watcher(worker: Worker, recipe: dict[str, Any], rehearsal: bool, precision: str, measured: dict[str, Any]):
    """Callback that reports, checks and stops. Built here because its base class needs Transformers."""
    from transformers import TrainerCallback

    class Watch(TrainerCallback):
        def __init__(self) -> None:
            self.measured = dict(measured)  # goes on from the checkpoint: a training resumed after its last step keeps its proofs
            self.skipped = 0
            self.durations: list[float] = []
            self.missing: set[str] = set()
            self.silent: set[str] | None = None
            self.reason = "finished"
            self.began = self.step_began = time.perf_counter()

        def on_train_begin(self, args, state, control, **_):
            worker.status["total_steps"] = state.max_steps
            worker.status["step"] = state.global_step
            self.began = time.perf_counter()
            worker.phase("training")

        def on_step_begin(self, args, state, control, **_):
            self.step_began = time.perf_counter()

        def on_pre_optimizer_step(self, args, state, control, model=None, **_):
            if len(self.durations) > 2:
                return
            silent = set()
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    if parameter.grad is None:
                        self.missing.add(name)
                    elif not bool(parameter.grad.isfinite().all()):
                        return self.not_finite()
                    elif not bool(parameter.grad.any()):
                        silent.add(name)
            # The first half of a LoRA pair starts to learn one step after the other: that is expected.
            self.silent = silent if self.silent is None else self.silent & silent
            return None

        def not_finite(self) -> None:
            self.skipped += 1
            if precision != "fp16" or self.skipped > SKIPS:
                raise ForgeError("gradient_not_finite", "A gradient is no longer a number.", "Lower the learning rate, or use another precision.")

        def on_step_end(self, args, state, control, **_):
            self.durations.append(time.perf_counter() - self.step_began)
            worker.status["step"] = state.global_step
            if worker.cancel_requested():
                self.reason = "cancelled"
            elif not rehearsal and time.perf_counter() - self.began > recipe["max_minutes"] * 60:
                self.reason = "time_budget"
            if self.reason != "finished":
                control.should_training_stop = True
                control.should_save = not rehearsal
            return control

        def on_log(self, args, state, control, logs=None, **_):
            logs = logs or {}
            if "eval_loss" in logs:
                value, best = float(logs["eval_loss"]), self.measured["best_validation"]
                worker.event("eval", step=state.global_step, validation_loss=round(value, 6))
                if best is None or value < best["validation_loss"]:
                    self.measured["best_validation"] = {"step": state.global_step, "validation_loss": value}
            if "loss" not in logs:
                return
            loss, norm = float(logs["loss"]), float(logs.get("grad_norm") or 0.0)
            if not math.isfinite(loss):
                raise ForgeError("loss_not_finite", "The loss is no longer a number.", "Lower the learning rate, or use another precision.")
            if math.isfinite(norm):
                self.skipped = 0
                self.measured["largest_gradient"] = max(self.measured["largest_gradient"], norm)
            else:
                self.not_finite()
            if self.measured["first_loss"] is None:
                self.measured["first_loss"] = loss
            self.measured["last_loss"] = loss
            fields = {"loss": round(loss, 6), "grad_norm": round(norm, 6) if math.isfinite(norm) else None, "learning_rate": logs.get("learning_rate")}
            worker.event("metric", step=state.global_step, epoch=round(state.epoch or 0, 4), **fields, **_live(args))

        def on_save(self, args, state, control, **_):
            folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            _without_paths(folder / "adapter_config.json", worker.spec["model"])
            checkpoints.seal(folder, state.global_step, **checkpoints.origin(worker.spec), measured=self.measured)
            worker.event("checkpoint", step=state.global_step, name=folder.name)

    return Watch()


def _live(args) -> dict[str, Any]:
    import torch

    return {} if args.use_cpu else {"accelerator_reserved": torch.cuda.memory_reserved()}


def _without_paths(config: Path, model: dict[str, Any]) -> None:
    """PEFT writes the local folder of the base model in its configuration. Replace it by the public name."""
    content = fsio.read_json(config)
    content["base_model_name_or_path"] = model.get("repo") or model["name"]
    content["revision"] = model.get("revision")
    fsio.write_json(config, content)


def train(worker: Worker) -> dict[str, Any]:
    spec, recipe = worker.spec, worker.spec["recipe"]
    rehearsal = bool(spec.get("rehearsal"))
    path = _base(spec)
    resume = Path(spec["resume"]["path"]) if spec.get("resume") else None
    point = checkpoints.resumable(resume, spec) if resume else {"step": None, "measured": FIRST}
    worker.phase("loading_libraries")
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    device = _device(worker)
    set_seed(recipe["seed"])
    precision, quantized = _precision(recipe, device), recipe["method"] == "qlora"
    if quantized and device != "cuda":
        raise ForgeError("no_cuda", "QLoRA needs an NVIDIA graphics card.", "Choose the LoRA method.")
    worker.check_cancel()
    worker.phase("loading_model")
    model, tokenizer = _load(path, device, precision, quantized)
    worker.check_cancel()

    worker.phase("preparing_data")
    rows, held = worker.input("train"), worker.input("validation")
    lengths = _lengths(tokenizer, rows)
    over = sum(n > recipe["context"] for n in lengths)
    if over == len(lengths):
        raise ForgeError(
            "context_too_short", "Every example is longer than the context.", "Increase the context.", details={"shortest": min(lengths, default=0)}
        )
    if over:
        worker.warn("examples_cut", f"{over} examples are longer than the context and were left out.", count=over)
    kept = [(n, r) for r, n in zip(rows, lengths, strict=True) if n <= recipe["context"]]
    held = [r for r, n in zip(held, _lengths(tokenizer, held), strict=True) if n <= recipe["context"]]
    if rehearsal:  # exactly three steps of the longest examples: this is where memory would run out
        kept, held = sorted(kept, key=lambda pair: -pair[0])[: REHEARSAL * recipe["micro_batch"] * recipe["accumulation"]], []
    rows = [r for _, r in kept]

    def table(data: list[dict[str, Any]]):
        return Dataset.from_list([{"prompt": r["prompt"], "completion": [{"role": "assistant", "content": r["completion"]}]} for r in data])

    settings = SFTConfig(
        output_dir=str(worker.path("checkpoints", "x").parent),
        per_device_train_batch_size=recipe["micro_batch"],
        per_device_eval_batch_size=recipe["micro_batch"],
        gradient_accumulation_steps=recipe["accumulation"],
        num_train_epochs=recipe["epochs"],
        max_steps=REHEARSAL if rehearsal else recipe["max_steps"] or -1,
        learning_rate=recipe["learning_rate"],
        lr_scheduler_type="cosine",
        warmup_steps=0 if rehearsal else recipe["warmup_steps"],
        weight_decay=recipe["weight_decay"],
        max_grad_norm=recipe["max_grad_norm"],
        optim="adamw_torch",
        seed=recipe["seed"],
        data_seed=recipe["seed"],
        bf16=precision == "bf16",
        fp16=precision == "fp16",
        use_cpu=device == "cpu",
        gradient_checkpointing=recipe["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False} if recipe["gradient_checkpointing"] else None,
        max_length=recipe["context"],
        packing=False,
        logging_steps=1,
        logging_nan_inf_filter=False,  # by default a loss that is no longer a number is silently replaced by an average
        save_strategy="no" if rehearsal else "steps",
        save_steps=recipe["save_every"],
        save_total_limit=max(2, recipe["keep_checkpoints"]),
        eval_strategy="steps" if held else "no",
        eval_steps=recipe["eval_every"],
        report_to="none",
        disable_tqdm=True,
        dataloader_pin_memory=device == "cuda",
        trust_remote_code=False,
    )
    lora = LoraConfig(
        r=recipe["rank"],
        lora_alpha=recipe["alpha"],
        lora_dropout=recipe["dropout"],
        target_modules=TARGETS[recipe["targets"]],
        bias="none",
        task_type="CAUSAL_LM",
    )
    watch = _watcher(worker, recipe, rehearsal, precision, point["measured"])
    trainer = SFTTrainer(
        model=model,
        args=settings,
        train_dataset=table(rows),
        eval_dataset=table(held) if held else None,
        processing_class=tokenizer,
        peft_config=lora,
        callbacks=[watch],
    )
    trainable = [n for n, p in trainer.model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in n for n in trainable):
        raise ForgeError("base_not_frozen", "The base model is not frozen. Training was not started.")
    if not _learns_answers_only(trainer, tokenizer, rows):
        raise ForgeError(
            "wrong_target",
            "With this model, the training would not learn exactly the expected answers.",
            "Its conversation template is unusual. Choose another model.",
        )
    base_before, adapter_before = _digest(trainer.model, adapter=False), _digest(trainer.model, adapter=True)
    loaded = _memory(device)
    steps = planned_steps(recipe, len(rows))
    if resume and point["step"] >= steps:
        _restore(trainer.model, resume / "adapter_model.safetensors")  # nothing is left to learn, and the Trainer would add one step
        steps = point["step"]
    else:
        trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        steps = trainer.state.global_step
    if watch.reason == "cancelled":
        raise Cancelled

    base_after, adapter_after = _digest(trainer.model, adapter=False), _digest(trainer.model, adapter=True)
    steady = watch.durations[1:] or watch.durations
    facts = {
        "device": device,
        "precision": precision,
        "method": recipe["method"],
        "versions": _versions(device),
        "steps": steps,
        "examples": len(rows),
        "examples_left_out": over,
        "tokens": {"longest": max(lengths), "median": int(statistics.median(lengths))},
        "resumed_from_step": point["step"],
        "stop_reason": watch.reason,
        "loss": {"first": watch.measured["first_loss"], "last": watch.measured["last_loss"]},
        "best_validation": watch.measured["best_validation"],
        "seconds_per_step": statistics.median(steady) if steady else None,
        "trainable_parameters": sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
        "memory": {"after_loading": loaded, "peak": _memory(device)},
        "proofs": {
            "learns_answers_only": True,  # checked above, before the first step
            "finite_loss": watch.measured["last_loss"] is not None,  # an invalid loss stops the training at once
            "gradients": {
                "finite": not watch.missing,
                "largest": watch.measured["largest_gradient"],
                "tensors": len(trainable),
                "without_signal": len(watch.silent or ()),
            },
            "adapter_changed": adapter_before != adapter_after,
            "base_unchanged": base_before == base_after,
        },
    }
    if rehearsal:
        facts["planned_steps"] = planned_steps(recipe, len(worker.input("train")) - over)
        return facts

    worker.phase("saving")
    folder = worker.path("adapter", "x").parent
    trainer.model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
    (folder / "README.md").unlink(missing_ok=True)  # written by PEFT, names a local folder
    _without_paths(folder / "adapter_config.json", spec["model"])
    facts["proofs"]["saved_equals_trained"] = _same_tensors(trainer.model, folder / "adapter_model.safetensors")

    worker.phase("reloading")
    trainer.model = trainer.model_wrapped = trainer.optimizer = trainer.lr_scheduler = None
    del trainer, model
    _release(device)
    model, tokenizer = _load(path, device, precision, quantized)  # as during the training: a base in full precision may not even fit
    limit, prompts = spec.get("max_new_tokens", 256), spec.get("sample_prompts", [])
    silent = [_generate(model, tokenizer, p, limit, device)["text"] for p in prompts]
    model = _with_adapter(model, folder)
    spoken = [_generate(model, tokenizer, p, limit, device)["text"] for p in prompts]
    fsio.write_json(
        folder / "samples.json",
        {
            "max_new_tokens": limit,
            "precision": precision,
            "quantized": quantized,
            "items": [{"prompt": p, "text": t} for p, t in zip(prompts, spoken, strict=True)],
        },
    )
    facts["proofs"]["reloaded_and_generated"] = any(t.strip() for t in spoken)
    facts["proofs"]["samples"] = len(prompts)
    facts["proofs"]["answers_changed_by_adapter"] = sum(a != b for a, b in zip(silent, spoken, strict=True))
    worker.declare("adapter/adapter_model.safetensors", "adapter/adapter_config.json", "adapter/samples.json")
    if device == "cpu":
        facts["threads"] = torch.get_num_threads()
    return facts


def _restore(model, file: Path) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    set_peft_model_state_dict(model, load_file(str(file)))
    if not _same_tensors(model, file):
        raise ForgeError("checkpoint_corrupt", "The weights of this checkpoint do not fit the model.", "Start a new training.")


def _same_tensors(model, file: Path) -> bool:
    import torch
    from safetensors.torch import load_file

    saved = load_file(str(file))
    trained = {n.replace(".default", ""): p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n}
    return set(saved) == set(trained) and all(torch.equal(saved[n].float(), trained[n].float()) for n in saved)


# --- evaluation and proof of an adapter ----------------------------------------------------------------


def _conditions(folder: Path, device: str) -> tuple[str, bool]:
    """The precision and the 4 bits of the training. Another setting is another model, for the base as well."""
    recorded = fsio.read_json(folder / "samples.json")
    return ("fp32", False) if device == "cpu" else (recorded.get("precision", "fp32"), bool(recorded.get("quantized")))


def _reload_check(model, tokenizer, folder: Path, device: str) -> dict[str, Any]:
    recorded = fsio.read_json(folder / "samples.json")
    texts = [_generate(model, tokenizer, i["prompt"], recorded["max_new_tokens"], device)["text"] for i in recorded["items"]]
    return {"identical": sum(a == i["text"] for a, i in zip(texts, recorded["items"], strict=True)), "of": len(texts)}


def _for_contender(name: str, case: dict[str, Any], prompts: dict[str, str]) -> list[dict[str, str]]:
    if name not in prompts:
        return case["prompt"]
    return [{"role": "system", "content": prompts[name]}, *(t for t in case["prompt"] if t["role"] != "system")]


def evaluate(worker: Worker) -> dict[str, Any]:
    spec, cases = worker.spec, worker.input("cases")
    prompts, limit = spec.get("prompts", {}), spec.get("max_new_tokens", 256)
    plan = {name: [c for c in cases if c["split"] != "general" or name not in prompts] for name in spec["contenders"]}
    worker.status["total_steps"] = sum(len(c) for c in plan.values())
    worker.phase("loading_libraries")
    import torch

    device, folder = _device(worker), Path(spec["adapter"]["path"])
    precision, quantized = _conditions(folder, device)
    worker.phase("loading_model")
    model, tokenizer = _load(_base(spec), device, precision, quantized)
    done, reload, memory = 0, None, {}
    for name in sorted(plan, key=lambda n: n == "adapter"):  # the adapter last: everything before it sees the bare base model
        if name == "adapter":
            worker.phase("loading_adapter")
            model = _with_adapter(model, folder, spec["adapter"].get("sha256"))
            reload = _reload_check(model, tokenizer, folder, device)
        worker.phase(f"generating_{name}")
        rows = []
        for case in plan[name]:
            worker.check_cancel()
            rows.append({"id": case["id"], **_generate(model, tokenizer, _for_contender(name, case, prompts), limit, device)})
            done += 1
            worker.status["step"] = done
            if done % 5 == 0:
                worker.event("metric", step=done, contender=name)
        fsio.write_jsonl(worker.path("output", f"{name}.jsonl"), rows)
        worker.declare(f"output/{name}.jsonl")
        memory[name] = _memory(device)
    return {
        "reload": reload,
        "device": device,
        "precision": precision,
        "quantized": quantized,
        "decoding": {"greedy": True, "repetition_penalty": 1.0, "max_new_tokens": limit, "requests_at_once": 1},
        "memory": memory,
        "versions": _versions(device),
        "threads": torch.get_num_threads() if device == "cpu" else None,
    }


def verify(worker: Worker) -> dict[str, Any]:
    """In a new process: load base and adapter from their files, generate, compare with what was recorded."""
    spec = worker.spec
    worker.phase("loading_libraries")
    device = _device(worker)
    folder = Path(spec["adapter"]["path"])
    worker.phase("loading_model")
    model, tokenizer = _load(_base(spec), device, *_conditions(folder, device))
    before = _digest(model, adapter=False)
    model = _with_adapter(model, folder)
    worker.phase("generating")
    reload = _reload_check(model, tokenizer, folder, device)
    return {"reload": reload, "device": device, "base_weights_sha256": before, "versions": _versions(device)}
