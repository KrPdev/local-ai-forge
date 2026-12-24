# What already exists

Read on 2026-12-24 in public documentation and source code. Nothing listed here was run by us.
"Not found" means that we did not see it in the pages below. It does not prove absence.

## What we must not present as new

| Idea | Already available in |
|---|---|
| Fine-tuning without code, with a Windows installer | [Unsloth Studio](https://unsloth.ai/docs/new/studio.md) |
| Memory estimate before training | [Unsloth](https://github.com/unslothai/unsloth/blob/main/studio/backend/utils/hardware/VRAM_ESTIMATION.md) |
| Refusing incompatible configurations | [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory/blob/main/src/llamafactory/hparams/parser.py), [Axolotl](https://docs.axolotl.ai/docs/cli.html) |
| Base model and adapter side by side | [Unsloth](https://unsloth.ai/docs/new/studio/chat.md) |
| Evaluation before and after training | [H2O LLM Studio](https://github.com/h2oai/h2o-llmstudio/blob/v1.15.7/llm_studio/train.py) |
| Confidence intervals and paired McNemar test | [Kiln](https://github.com/Kiln-AI/Kiln/blob/v1.3.1/libs/server/kiln_server/statistics_lib.py) |
| Acceptance gates with regression guards | [Kiln Harness Tuner](https://docs.kiln.app/docs/harness-tuner/), for agent configurations |
| Splits that keep a group together | [H2O LLM Studio](https://github.com/h2oai/h2o-llmstudio/blob/v1.15.7/llm_studio/src/utils/data_utils.py), for conversation chains |
| Exact deduplication before the split | [Axolotl](https://github.com/axolotl-ai-cloud/axolotl/blob/main/src/axolotl/utils/data/shared.py) |
| Resume after checking a checkpoint | [Unsloth](https://github.com/unslothai/unsloth/blob/main/studio/backend/core/training/resume.py) |

## What we did not find together in one local tool

1. A paired comparison of base and adapter, inside the trainer itself. An
   [open Unsloth pull request](https://github.com/unslothai/unsloth/pull/19134) compares an adapter with its base model, so this gap may close.
2. Success and regression criteria fixed before the training run.
3. Splits by any family column, followed by an independent leak report that also sees near duplicates.
4. A scan for personal data and credentials before training.
5. Estimated and measured memory shown next to each other, with the Windows commit limit.
6. One hashed manifest that links base model, data, recipe, adapter and evaluation.
7. An export that is reloaded in a new process and must generate the same text.
8. Abstention and forgetting in the default report.

Our contribution is this combination in one path that a beginner can follow, not any single item.

## When another tool is the better choice

- Speed, many model families, GGUF export, larger models: Unsloth.
- Many training methods and models: LLaMA-Factory or Axolotl.
- Human ratings and LLM judges on a hosted provider: Kiln.

## Facts about our own stack

- TRL 1.20: with prompt and completion columns the loss covers the completion only
  ([documentation](https://huggingface.co/docs/trl/sft_trainer)).
- bitsandbytes 0.51 publishes Windows wheels, CUDA 11.8 to 13.5
  ([documentation](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.51.0/docs/source/installation.mdx)).
- llama.cpp converts a PEFT adapter to GGUF with only the configuration and tokenizer of the base model
  ([script](https://github.com/ggml-org/llama.cpp/blob/v1.2.0/convert_lora_to_gguf.py)). Planned, not included here.
- Two of these libraries can contact their hub at start. Local AI Forge runs them offline with telemetry disabled.
