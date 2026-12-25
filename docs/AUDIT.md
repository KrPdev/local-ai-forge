# Final audit, 2026-12-24, version 0.1.0rc1

Written against the project, as an outside developer who wonders whether to install it. PASS means that it was run and observed, on the computer of the
[test report](reports/test-report-2026-12-24.md). PARTIAL says what is missing. NOT TESTED is never a disguised success.

Four independent reviews fed this page: security (Codex), science (a Claude agent), first use (another Claude agent, on a clean copy), and the code that deletes files (Codex). No person outside the
project has used it yet.

## P0, the essential path

| # | Criterion | Result | Evidence |
|---|---|---|---|
| 1 | Offline demonstration, synthetic data, no download, labelled SIMULATION | PASS | `laforge demo` on Windows and Ubuntu. An outside reviewer blocked the network of the main process: nothing was attempted. |
| 2a | Preflight | PASS | Estimated and measured values side by side. Its first estimate of ordinary memory was 18% too low on the card: corrected with the measures. |
| 2b | LoRA pilot on the graphics card, with the agreement of the owner | PASS | Qwen2.5-0.5B on an RTX 4060: 72 steps, 287 s, 1.98 GB of graphics memory |
| 2c | Tiny model on the processor | PASS | `tests/test_training.py`, with the real libraries |
| 2d | QLoRA on the graphics card | PASS | 4 to 21 of 72, two safeguards failed, 1.45 GB of graphics memory. Whole path in 4 bits, export verified. |
| 3 | Finite loss and gradients, adapter changed, base intact, saved, reloaded, generated | PASS | Every proof is mandatory, otherwise the training is a failure |
| 4 | Before and after on unseen examples, with regressions | PASS | 5 to 28 of 72, interval 15.3 to 48.6 points, recomputed by a separate script. One safeguard failed, and the verdict says so. |
| 5 | Cancellation, memory failure, resume, corruption, invalid input, export and import, security | PASS | Tests for each. Memory failure is provoked on the processor; **a real shortage on the card was not provoked**. |
| 6 | Interface connected to the real application, empty states, errors, contrast, keyboard | PASS | axe-core: no violation on 12 pages in two themes. A defect found today hid every button inside tables: corrected and checked in a browser. |

## The seven stages

| Stage | Result | Limits |
|---|---|---|
| Projects | PASS | Creation, copy, settings, history, deletion |
| Dataset | PASS | Sensitive data: patterns only. It does not recognise a name. |
| Model | PASS | Real download of 1 GB checked file by file. Llama types: **not tested**. |
| Preflight | PASS | Calibrated with one model on one card |
| Training | PASS | LoRA and QLoRA. Resume after a brutal stop works on the card. There, the same seed does not give the same adapter to the last bit. |
| Evaluation | PASS | One answer at a time: 18 minutes for 396 answers on the card. Slow. |
| Export | PASS | Safetensors only. Merge and GGUF: absent, and the application says so. |

## Architecture, security, delivery

| Criterion | Result | Evidence |
|---|---|---|
| Core without PyTorch, separate workers, replaceable backends | PASS | Standard library only, two backends (simulation, Transformers) |
| Durable states, atomic writes, no blind restart | PASS | A dead job is now settled by any command, not only by the interface |
| Local by default, no telemetry, no implicit cloud | PASS | Hub access off for training. The first run on the card showed that Transformers wanted to fetch and run compiled code: now off too. |
| Forge Diagnostic: 100 to 300 cases, families separated, frozen splits, out-of-distribution test | PASS | 284 cases, 102 families. One author: see the limits in `DATASET.md`. |
| Criteria fixed before the training | PASS | Hashed with the training job |
| MIT code, separate notices, English and French README, tutorials, screenshots | PASS | Screenshots come from the running application |
| Continuous integration | PARTIAL | Windows and Ubuntu green with Python 3.11 and 3.14. macOS green with 3.11; with 3.14, GitHub had no machine available at the first attempt. |
| Other graphics cards, other computers | PARTIAL | A Tesla T4 on Linux gives 3 to 27 of 72, after the correction of a defect that stopped every card without BF16. Training on macOS does not exist and is refused with a message |
| Portable Windows package | FAIL | Not done (P1). Python must be installed. |
| Comparison with Unsloth, Axolotl or LLaMA-Factory on speed or quality | NOT TESTED | No claim is made |

## Would I install it?

To learn how fine-tuning is measured, or to check whether a narrow task is worth an adapter: yes. The numbers can be recomputed from plain files, and the tool said "with
regressions" about its own flagship example.

To produce a model for real users: not yet. The best results so far are right 42% of the time, for one task and one model, and are beaten by 78 lines
of rules on new situations. The interest is the measure, not this model.

## Weak points, by order of importance

1. **One recipe, one task, one model.** Three seeds and a second card agree on the gain (28, 30, 30 and 27 of 72), but two of these four runs fail the safeguard on false proofs.
2. The corpus, the policy and the rules come from the same author. A second author would find missing situations.
3. Contradictory evidence is almost never recognised (0, 0 and 1 of 9 with the three seeds), and false proofs stay close to the limit, on both sides of it.
4. The evaluation is slow, because it asks one question at a time.
5. On the graphics card, two trainings with the same seed differ slightly: the recipe alone does not give the adapter back.
6. The interface has no automatic test in a browser. That is how invisible buttons went unnoticed.
7. Something on the development computer disturbs local HTTP traffic. The application now works around it, the cause is not identified.

## Functions that really exist

Command line and interface: projects (create, copy, change, delete), datasets (import JSONL, JSON, CSV, TSV, map, check, clean, split, seal, verify, delete), bundled corpus, models
(catalog of three, verified download, local folder, micro, simulation, delete), environments (processor, NVIDIA), preflight, rehearsal, LoRA and QLoRA training, stop,
resume, evaluation against prompt, rules and closest example, report, export, import, check, journal, history. Interface only: accept a split column by column, preview examples.

## Next missions to delegate

| Mission | Done when | Suggested to |
|---|---|---|
| Browser tests of the seven stages (Playwright), in the continuous integration | A hidden button makes a test fail | Codex |
| Show several seeds together in the application | The report shows the spread between trainings, now done by hand | Codex |
| Evaluation in batches, with proof that the texts are identical | Same texts, at least 3 times faster | Codex |
| 60 new test families written by another author | Corpus 1.2.0, new fingerprint, rules unchanged | A person, or Gemini with a human check |
| GGUF export with a new evaluation after conversion | The converted file is evaluated like the adapter | Codex |
| Llama-type models | One model trained, reloaded, evaluated | Codex |
| Portable Windows package | Runs on a computer without Python | Codex |
| Five developers who try it without help | Their notes, and the corrections | Owner |
