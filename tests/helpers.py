"""Small builders shared by several test files."""

import json
import struct

TINY_CONFIG = {
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "hidden_size": 8,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "intermediate_size": 16,
    "vocab_size": 32,
    "tie_word_embeddings": True,
    "torch_dtype": "float32",
    "max_position_embeddings": 128,
}


def write_safetensors(path, tensors):
    """`tensors`: name -> (dtype, shape). Content is zeros; only the header matters here."""
    size = {"F32": 4, "BF16": 2, "F16": 2}
    header, offset = {}, 0
    for name, (dtype, shape) in tensors.items():
        length = size[dtype]
        for side in shape:
            length *= side
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + length]}
        offset += length
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * offset)


def tiny_model(folder, config=None, tokenizer=None, tensors=None):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({**TINY_CONFIG, **(config or {})}), encoding="utf-8")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    settings = {"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}", "eos_token": "<end>", **(tokenizer or {})}
    (folder / "tokenizer_config.json").write_text(json.dumps(settings), encoding="utf-8")
    write_safetensors(folder / "model.safetensors", tensors or {"model.embed_tokens.weight": ("F32", (32, 8)), "model.norm.weight": ("F32", (8,))})
    return folder
