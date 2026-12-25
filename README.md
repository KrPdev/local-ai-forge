# Local AI Forge

**Know what fits. Train locally. Prove what improved.**

Local AI Forge specialises a small language model on your own computer, then tells you whether it really improved. It estimates what
fits in your memory, trains a small LoRA adapter without touching the original model, compares before and after on examples the model
has never seen, and exports the adapter with its measures, its recipe and the fingerprints of everything it was made from.

*Lire en français : [README.fr.md](README.fr.md)*

![Evaluation of Qwen2.5-0.5B on an RTX 4060: verdict, interval and criteria](docs/images/evaluation.jpg)

> **Release candidate 0.1.0rc1.** The whole path works with a published model on two graphics cards: an RTX 4060 on Windows and a Tesla T4 on Linux. One model and one
> task were tried. See [what is proven](#what-is-proven), and what is not.

## Try it in one minute

You need [Python 3.11 or newer](https://www.python.org/downloads/). Nothing else is installed, nothing is downloaded.

| System | Do this |
|---|---|
| Windows | Double-click `start.cmd` |
| Linux, macOS, WSL | `./start.sh` |

Your browser opens. Choose **Start the simulation** and follow the seven stages. The model is a toy that runs without any language model:
its scores are really computed, but they say nothing about language models. In a terminal, `start.cmd demo` does the same and prints the result.

Then read the [tutorial](docs/TUTORIAL.md).

## The path

| Stage | What happens |
|---|---|
| Project | Settings, and the history of every attempt, including the failed ones |
| Dataset | Import JSONL, JSON, CSV or TSV. Repeats, contradictions, credentials and personal data are shown and wait for your decision. Families stay on one side of the split, and leaks are searched independently. The result is sealed and fingerprinted. |
| Model | Exact revision, licence, size and memory need before any download. Local folders are inspected without running their code. |
| Preflight | The need (estimated) next to what is free (measured), including the memory that Windows can still reserve. Three rehearsal steps give the real figures. |
| Training | LoRA or QLoRA in a separate process. Real losses, sealed checkpoints, clean stop, resume. No proof, no success. |
| Evaluation | Base model, careful prompt, adapter, closest training example and hand-written rules on the same unseen questions, with an interval and criteria fixed before the training |
| Export | Adapter in safetensors, exact base model, recipe, versions, results. Verified only after another process reloaded it and wrote the same text. |

## Three levels of evidence

The application writes one of these labels on every result. An adapter that somebody sends you shows what its sender wrote: its files are checked,
its scores are not.

- **SIMULATION**: a toy, to learn the path. Offline, in seconds.
- **MICRO**: the real libraries on a tiny network made on your computer. It proves that the path works, not that the result is useful.
- **REAL**: a published model.

## What is proven

Measured on 2026-12-24 on one computer: Windows 11, Ryzen 5 5500, 17 GB of memory, RTX 4060 with 8.6 GB. Details in the
[test report](docs/reports/test-report-2026-12-24.md).

| Claim | State |
|---|---|
| Complete path in simulation, Windows and Ubuntu 24.04, same adapter to the last bit on both | Tested |
| LoRA training with Transformers, PEFT and TRL on the processor, tiny Qwen2 network | Tested |
| Stop, resume and crash recovery, with the same adapter as an uninterrupted training: simulation and processor | Tested |
| Resume on the graphics card after a brutal stop | Tested once. The adapter is close, not identical: two runs on a card already differ without any stop. |
| Refusal of damaged data, models, checkpoints and exports | Tested |
| LoRA with Qwen2.5-0.5B-Instruct on an RTX 4060: download, training, evaluation, export | Tested once |
| QLoRA (4 bits) with the same model | Tested once: 4 to 21 of 72, two failed safeguards |
| A demonstrated gain on a published model: 5 to 28, 30 and 30 right verdicts of 72 with three seeds | Every interval is above +15 points. One seed of three fails a safeguard. |
| The same recipe on Linux with a Tesla T4 (Google Colab): 3 to 27 of 72 | Tested once, one failed safeguard |
| Other NVIDIA cards | **Not tested** |
| macOS: simulation and interface server | 459 automatic tests pass on a GitHub machine. Never tried by a person. |
| macOS: training | Not available |
| Models other than Qwen2, such as Llama types | **Not tested** |

The bundled dataset, Forge Diagnostic, has 284 examples about broken local AI setups. After five minutes of training, Qwen2.5-0.5B goes from 5 to 28 right
verdicts out of 72, more than a careful prompt (12) and than hand-written rules (21). The verdict is still "improved, with regressions": 5 answers of 72 claim
a proof that does not exist, and the limit, fixed before the training, was one in twenty. On new kinds of situations the hand-written rules remain better (16
against 13 of 44). That is what an honest report looks like: better, and not ready to be used.

## Your files

Everything is written in one folder, `.local-ai-forge` in your user folder, or the one you give with `--home`. Projects, datasets, models and exports
can be deleted from the interface or with `laforge project delete` and similar commands. To remove everything, delete that folder.

## Limits

- Text only, supervised fine-tuning with LoRA and QLoRA. No full training, no reinforcement learning.
- With 8 GB of graphics memory, think of models of 0.5 to 1.5 billion parameters. Three billion is an experiment, thirty is out of reach.
- Merged models and GGUF files are not supported in this version.
- One computer, one person, one operation at a time.
- An adapter can memorise its examples. Do not share one that was trained on private data.

## When another tool is the better choice

We did not invent fine-tuning, and most single features exist elsewhere: see [what already exists](docs/reports/landscape-2026-12-24.md).
[Unsloth](https://github.com/unslothai/unsloth) is built for speed, supports many more models and exports to GGUF.
[LLaMA-Factory](https://github.com/hiyouga/LlamaFactory) and [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) offer many more training
methods. Local AI Forge is for one question: did it really improve, and can somebody else check it?

## Documentation

[Tutorial](docs/TUTORIAL.md), [command line](docs/CLI.md), [architecture](ARCHITECTURE.md), [security](SECURITY.md),
[contributing](CONTRIBUTING.md), [roadmap](ROADMAP.md), [test report](docs/reports/test-report-2026-12-24.md), [handoff](HANDOFF.md).

## Licence

Code: [MIT](LICENSE). Forge Diagnostic dataset: CC BY 4.0. Fonts: SIL OFL 1.1. Models and libraries keep their own licences: see
[third-party notices](THIRD_PARTY_NOTICES.md).
