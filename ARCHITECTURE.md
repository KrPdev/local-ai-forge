# Architecture

## In one picture

```
 browser (static page, no build step)          terminal
        |  http, 127.0.0.1 only, random key       |
        v                                         v
   server.py  ------------------------------>  cli.py
        \                                       /
         \________ app.py : class Forge _______/        the only entry point to the application
                        |
   datasets/   library.py   preflight/   arena/   exports.py + bundle.py   stages.py
                        |
                 jobs/supervisor.py  <---- a folder of plain files per job ---->  worker/ (another process)
                        |                                                          |
                 store.py (SQLite)                                     its own locked Python environment
```

The application is Python standard library only. PyTorch, Transformers, PEFT and TRL are never imported by it. They live in
a separate environment and run in a separate process, so a crash, a leak or a memory shortage of the training cannot take the
interface down, and the application starts in less than a second.

## Options that were considered

| Question | Options | Choice and reason |
|---|---|---|
| Interface | Electron or Tauri, Gradio, a local page | A local page without a build step. Nothing to compile or sign, readable source, works on Windows, Linux and WSL. Gradio would bring many dependencies into the application itself. |
| Training stack | Unsloth, Axolotl, Transformers + PEFT + TRL | Transformers + PEFT + TRL. Same code on a processor and on a graphics card, which allows real tests without CUDA. Unsloth is faster, but its patches would make the "same code everywhere" argument false. A backend is one entry in `worker/main.py`, so another one can be added. |
| Link with the worker | Sockets, a queue, plain files | Plain files. They survive a crash of either side, behave the same on every system and can be read with a text editor. |
| Proof of life | Process identifier, heartbeat, lock | A lock held by the operating system. Identifiers are reused and a heartbeat can be late; a lock disappears with its owner. |
| Records | JSON files, SQLite | SQLite for states, because it offers atomic compare-and-set. Large or shareable things stay in files. |
| First platform | WSL, native Windows | Native Windows first: no Linux driver question, no second memory budget. WSL and Linux run the same code. |

## Levels of evidence

| Level | Model | What it proves |
|---|---|---|
| SIMULATION | A table of 8,192 numbers, no language model | The path of the application, offline, in seconds. Learning is real but says nothing about language models. |
| MICRO | A Qwen2 network of about one million weights, made on the spot | The real libraries: gradients, checkpoints, resume, reload, generation, on any processor. |
| REAL | A published model at an exact revision | The usefulness of an adapter on a given test set. |

The level is stored with every job and shown next to every result. It is never deduced from a name.

## A job

A job is a folder. `spec.json` is written once by the application. The worker appends `events.jsonl`, replaces
`heartbeat.json` every two seconds, holds `worker.lock`, and writes `result.json` last.

```
queued -> running -> succeeded | failed | interrupted
             \-> cancel_requested -> cancelled | succeeded | failed | interrupted
```

- No result file means no success. A success also needs the right job number and nonce, output files that match their declared
  hashes, and, for a training, every proof (`Forge._trained`).
- Final states are final. Resuming creates a new job linked to the old one, from a checkpoint whose files, recipe, model and data
  were verified.
- Nothing is ever relaunched automatically. When the interface opens, or any command runs, it adopts living workers, settles finished ones, and
  marks as interrupted those whose end is unknown. A worker that arrives after its job was given up finds `abandoned.json` and leaves.
- The training job receives the train and validation splits only. The evaluation job receives questions without answers.

## What makes a result believable

1. **Data** are sealed: records and splits are written once and hashed. Whole families go to one side, and an independent check
   searches the evaluation examples for families or near duplicates seen in training.
2. **Criteria** are fixed and hashed before the training. The evaluation uses the ones stored in the training job; there is no way
   to evaluate against others.
3. **Base integrity** is checked on disk before each use, again by the worker just before loading, and in memory before and after
   training.
4. **Same conditions**: one request at a time, greedy decoding, same limit, for the base model, a careful prompt and the adapter.
5. **Scoring** uses fixed rules. For Forge Diagnostic, the expected answer is computed from facts by `diagnostic/policy.py`; no label
   is typed by hand and no model judges another.
6. **Uncertainty** comes from a paired bootstrap that draws whole families. Variants of one scenario are not independent.
7. **A missing measure is never a success.** The verdict is then "incomplete".
8. **An export** counts once another process has loaded the exported files and obtained the same text.

## Where things are

| Path | Role |
|---|---|
| `app.py` | Everything the application can do. The server and the command line call nothing else. |
| `stages.py` | Where a project stands, computed from facts, never stored. |
| `datasets/` | Reading, mapping, cleaning, near duplicates, splits, leak detection, sealing. |
| `library.py`, `models/` | Catalog with exact revisions, inspection of a folder without running its code, integrity. |
| `preflight/` | Measures of the machine, itemised estimate, verdict. |
| `jobs/`, `worker/` | Supervisor, protocol, checkpoints, and what runs in the other process. |
| `diagnostic/` | The Forge Diagnostic corpus, its policy, prompts, rules and scorer. |
| `arena/` | Statistics, criteria, verdict, report. |
| `exports.py`, `bundle.py` | Exported adapters: writing, checking, importing. |
| `environments/` | Locked training environments, hash by hash. |
| `web/` | The interface: plain JavaScript modules, two languages, two themes. |

Everything the application writes is in one folder: `~/.local-ai-forge`, or the one given by `LOCAL_AI_FORGE_HOME` or `--home`.

## Adding a backend

Write a module with `train(worker)`, `evaluate(worker)` and `verify(worker)`, register it in `HANDLERS` of `worker/main.py`, and
return the same facts as `worker/transformers_backend.py`: steps, losses, proofs, memory, versions. The proofs are not optional,
the application refuses a training without them.
