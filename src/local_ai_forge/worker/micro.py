"""Build the MICRO model: a real Qwen2-architecture network, about one million weights, made on this computer.

It exists to exercise the real training stack (Transformers, PEFT, TRL) on any processor, without a
download. It learns the answer format from training prompts paired with shuffled answers, so it knows
how an answer looks but not which one is right. It has no general knowledge and is not useful by itself.
"""

from __future__ import annotations

import random
from typing import Any

from .. import fsio
from ..errors import ForgeError
from .runtime import Worker

TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
PAD, START, END = "<|endoftext|>", "<|im_start|>", "<|im_end|>"


def _tokenizer(texts: list[str], vocabulary: int):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    raw = Tokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    raw.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=vocabulary, special_tokens=[PAD, START, END], initial_alphabet=alphabet, show_progress=False))
    return PreTrainedTokenizerFast(tokenizer_object=raw, pad_token=PAD, eos_token=END, chat_template=TEMPLATE, clean_up_tokenization_spaces=False)


def create(worker: Worker) -> dict[str, Any]:
    spec = worker.spec
    worker.phase("loading_libraries")
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM, set_seed

    rows = worker.input("train")
    if len(rows) < 8:
        raise ForgeError("too_few_examples", "The micro model needs at least 8 training examples.")
    set_seed(spec["seed"])
    worker.phase("building_tokenizer")
    tokenizer = _tokenizer([t for r in rows for t in (*(m["content"] for m in r["prompt"]), r["completion"])], spec.get("vocabulary", 1536))
    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=spec.get("hidden", 128),
        intermediate_size=3 * spec.get("hidden", 128),
        num_hidden_layers=spec.get("layers", 4),
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
        bos_token_id=None,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = Qwen2ForCausalLM(config).train()

    worker.phase("teaching_the_format")
    shuffled = random.Random(spec["seed"])  # noqa: S311 - reproducible, not security
    prompts = [tokenizer.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=False) for r in rows]
    answers = [r["completion"] + END + "\n" for r in rows]
    encoded = [tokenizer(p, add_special_tokens=False).input_ids for p in prompts]
    replies = [tokenizer(a, add_special_tokens=False).input_ids for a in answers]
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    steps, size = spec["steps"], spec.get("batch", 8)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=steps)
    worker.status["total_steps"] = steps
    first = last = None
    for step in range(1, steps + 1):
        worker.check_cancel()
        chosen = [shuffled.randrange(len(rows)) for _ in range(size)]
        pairs = [(encoded[i], replies[shuffled.randrange(len(rows))]) for i in chosen]  # any answer, on purpose
        longest = max(len(p) + len(a) for p, a in pairs)
        ids = torch.full((size, longest), tokenizer.pad_token_id)
        labels = torch.full((size, longest), -100)
        mask = torch.zeros((size, longest), dtype=torch.long)
        for row, (prompt, answer) in enumerate(pairs):
            both = torch.tensor(prompt + answer)
            ids[row, : len(both)], mask[row, : len(both)] = both, 1
            labels[row, len(prompt) : len(both)] = both[len(prompt) :]
        loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad()
        last = loss.item()
        first = first if first is not None else last
        worker.status["step"] = step
        worker.event("metric", step=step, loss=round(last, 6))

    worker.phase("saving")
    folder = worker.path("model", "config.json").parent
    model.eval().save_pretrained(folder, safe_serialization=True)
    tokenizer.save_pretrained(folder)
    fsio.write_text(
        folder / "README.md", "---\nlicense: mit\n---\n\nMICRO model made by Local AI Forge to test the training path. It has no general knowledge.\n"
    )
    worker.declare(*(f"model/{f['path']}" for f in fsio.tree_manifest(folder)))
    return {"parameters": sum(p.numel() for p in model.parameters()), "loss": {"first": first, "last": last}, "vocabulary": len(tokenizer)}
