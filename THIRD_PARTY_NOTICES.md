# Third-party notices

Local AI Forge is under the MIT licence (`LICENSE`). It contains or uses the following works.

## Included in this repository

| Work | Where | Licence |
|---|---|---|
| Sofia Sans and Sofia Sans Condensed, Copyright 2019 The Sofia Sans Project Authors | `src/local_ai_forge/web/fonts` | SIL Open Font License 1.1, text in `fonts/OFL.txt` |
| Forge Diagnostic corpus 1.1.0, written for this project | `src/local_ai_forge/diagnostic/data` | CC BY 4.0 |

## Installed on request, in a separate environment

Nothing here is included or installed before you agree. Exact versions and hashes: `src/local_ai_forge/environments/locks`.

| Package | Licence |
|---|---|
| PyTorch | BSD-3-Clause |
| Transformers, PEFT, TRL, Accelerate, Datasets, Tokenizers, safetensors | Apache-2.0 |
| bitsandbytes | MIT |
| psutil | BSD-3-Clause |

The CUDA build of PyTorch comes with NVIDIA libraries under the NVIDIA CUDA EULA. Each package brings its own dependencies and
licences, listed in the lock files.

## Downloaded on request

| Model | Licence declared by its authors |
|---|---|
| Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct, Alibaba Cloud | Apache-2.0 |
| SmolLM2-360M-Instruct, Hugging Face | Apache-2.0 |

An adapter is derived from a base model and from data. Check both licences before you share it.
