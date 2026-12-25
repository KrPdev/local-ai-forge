# Test report, 2026-12-24, version 0.1.0rc1

One computer: Windows 11, Ryzen 5 5500, 17 GB of memory, RTX 4060 with 8.6 GB, Python 3.13. Ubuntu 24.04 in WSL with Python 3.12.

## Automatic tests

| Run | Result | State of the code |
|---|---|---|
| Windows, Python 3.13, everything except real trainings | 470 passed, 1 skipped, browser tests included | current |
| Windows, real trainings on the processor (`tests/test_training.py`) | 11 passed in 147 s | current |
| Ubuntu 24.04, everything except real trainings | 457 passed, 4 skipped | before the test of the launcher was added |
| Windows, Python 3.11.18 and 3.14.11, everything except real trainings | 459 passed, 1 skipped with each | before the test of the launcher was added |
| GitHub machines: Windows and Ubuntu with Python 3.11 and 3.14, macOS with 3.11 | passed | current |

## Simulation, corpus 1.1.0 (toy, not a language model)

| Contender | Test | Out of distribution |
|---|---|---|
| Base | 6 of 72 | 5 of 44 |
| With adapter | 29 of 72 | 18 of 44 |
| Closest training example | 12 of 72 | 5 of 44 |
| Hand-written rules | 21 of 72 | 16 of 44 |

Difference 31.9 points, 95% interval 8.3 to 52.8, 24 families. False proofs 25.0%, limit 5.0%: "improved, with regressions".
Adapter SHA-256 `a527e1e7a227bc6e602324359e1965f9a65bfe6172fcbc9d0ce5632217fc7e7a`. Windows and Ubuntu give this same adapter to the last bit. An outside
reviewer recomputed the scores from the raw answers with a scorer written from the documents: same counts.

## MICRO (real libraries, network of 981,888 parameters, processor, corpus 1.1.0)

Whole path with the command line, current code. Other tests were running at the same time, so the durations are upper values.

| Stage | Result |
|---|---|
| Micro model | made in 259 s |
| Rehearsal | 1.14 s per step, 20 s in all |
| Training | 72 steps, 73 s in all, loss 0.245 to 0.228, adapter changed, base model unchanged |
| Evaluation | test: 0 of 72 for base, prompt and adapter. Out of distribution: 1, 0 and 0 of 44. "Not demonstrated", 62 s |
| Export | verified, 3 of 3 texts identical in another process |

The path works. The network is too small to understand the questions or even to write a well-formed answer, and the report says so.
Peak memory, measured with corpus 1.0.0: 0.48 GB.

## REAL: Qwen2.5-0.5B-Instruct on an RTX 4060 (first run, corpus 1.1.0)

Recipe and criteria were fixed before anything was seen: LoRA, conservative profile (rank 8, attention layers, bf16, 4 passes, 72 steps), default criteria. One training, one
evaluation, nothing tuned afterwards. Revision `7ae557604adf67be50417f59c2c2f167def9a775`, downloaded by the application and checked file by file in 110 s.

| Contender | Test, right verdicts | Out of distribution | General questions |
|---|---|---|---|
| Base model | 5 of 72 | 1 of 44 | 22 of 24 |
| Base model + long prompt | 12 of 72 | 7 of 44 | not measured |
| **Base model + adapter** | **28 of 72** | **13 of 44** | 22 of 24 |
| Closest training example | 12 of 72 | 5 of 44 | not measured |
| Hand-written rules | 21 of 72 | 16 of 44 | not measured |

**Difference 31.9 points, 95% interval 15.3 to 48.6, 24 families. Verdict: "improved, with regressions".** Seven criteria pass. One fails: 5 answers of 72 (6.9%) claim a proof that
does not exist, for a limit of 5.0%. The base model did it 36 times.

What this does not say: 28 of 72 is still wrong six times out of ten. No contradictory case was recognised (0 of 9). On new situations the hand-written rules remain better than the
adapter. This adapter is a demonstration, not a tool to rely on. The difference equals the one of the simulation by coincidence: 23 more right answers out of 72 in both.

Six answers of the base model were cut at 256 tokens and count as wrong. Had all six been right, the difference would still be 23.6 points.

A separate script, which shares no code with the application, recomputed the counts and the interval from the raw answers: identical.

| Measure | Estimated before | Measured |
|---|---|---|
| Graphics memory | 2.24 GB | 1.72 GB in the rehearsal, 1.98 GB in the training (reserved peak) |
| Memory of the process | 2.20 GB | 2.61 GB (peak) |
| Memory that Windows must promise | 4.84 GB | 5.73 GB (peak) |
| Time per step | not estimated | 2.97 s in the rehearsal, 287 s for the whole training job |

The two estimates of ordinary memory were **too low** by about 19% (peak of the process) and 18% (promised memory). The estimate was corrected with these measures the same evening (`preflight/estimate.py`), and a
test keeps them.

Loss 0.549 to 0.045, validation 0.059 at the last step. Adapter of 4.35 MB for a base model of 988 MB. The evaluation took 1,061 s for 396 answers, one at a time, while other
programs were working: its times per answer are upper values. Export: 3 of 3 texts identical in another process.

### The same with QLoRA (4 bits, NF4)

Made to check the technical path, with the same recipe apart from the method. Everything is measured in 4 bits. It was the second use of the test set, and the report says so.

| Contender | Test | Out of distribution | General questions |
|---|---|---|---|
| Base model | 4 of 72 | 1 of 44 | 22 of 24 |
| Base model + long prompt | 10 of 72 | 16 of 44 | not measured |
| Base model + adapter | 21 of 72 | 14 of 44 | 22 of 24 |

Difference 23.6 points, 95% interval 11.1 to 36.1. "Improved, with regressions": two criteria fail, false proofs (9.7%, limit 5.0%) and unjustified conclusions (54.2%, limit 40.3%,
the rate of the base model). The adapter only equals the hand-written rules. 20 of the 72 answers to the long prompt were cut at 256 tokens and count as wrong: here the comparison with
the prompt is fragile.

Graphics memory: 1.71 GB estimated, 1.45 GB measured. Training 356 s, evaluation 1,879 s, export verified 3 of 3. For a model this small on this card, QLoRA saves 0.5 GB that was not
needed, is slower, and gives a lower score. One run of each does not prove that this is always so.

### A second seed

Same recipe and criteria, seed 1, chosen before any result. Third use of the test set.

| Contender | Test | Out of distribution | General questions |
|---|---|---|---|
| Base model | 5 of 72 | 1 of 44 | 22 of 24 |
| Base model + long prompt | 12 of 72 | 7 of 44 | not measured |
| Base model + adapter | 30 of 72 | 9 of 44 | 23 of 24 |

Difference 34.7 points, 95% interval 19.4 to 48.6. Verdict: `improved`. Failed criteria: none. False proofs: 2 of 72. Uses of the test set: 3.

### Three seeds together

Seeds 1 and 2 were chosen before any result. The first training with seed 2 was cut by the computer being switched off; it was started again from zero on 2026-12-25. Every run is here.

| Seed | Base | Adapter, test | 95% interval of the gain | False proofs | Out of distribution | General | Verdict |
|---|---|---|---|---|---|---|---|
| 20261224 | 5 of 72 | 28 of 72 | 15.3 to 48.6 | 5 of 72 | 13 of 44 | 22 of 24 | improved, with regressions |
| 1 | 5 of 72 | 30 of 72 | 19.4 to 48.6 | 2 of 72 | 9 of 44 | 23 of 24 | improved |
| 2 | 5 of 72 | 30 of 72 | 19.4 to 50.0 | 3 of 72 | 12 of 44 | 22 of 24 | improved |

The gain on the test set does not depend on one lucky seed. The safeguard on false proofs is close to its limit of 5%: it fails once in three. On new situations every seed stays below
the hand-written rules (16 of 44). The test set was used four times in all, QLoRA included; no recipe was changed after a result. A separate script found the same counts for every run.

## Another card and Linux: Tesla T4 on Google Colab, 2026-12-25

Everything ran with the command line, from the public repository: automatic tests (all passed, 3 skipped), environment (3.32 GB, 80 s), verified download of the model, and the recipe of
the first run with its seed.

**The first attempt failed, and it was our defect.** PyTorch says that this card supports BF16, but it only emulates it, and the training stopped at its first step. The same would
probably happen on most NVIDIA cards older than the RTX 30 series. FP16 is now used on them, with a test. The rest was measured after this correction.

| Contender | Test | Out of distribution | General questions |
|---|---|---|---|
| Base model | 3 of 72 | 1 of 44 | 22 of 24 |
| Base model + long prompt | 11 of 72 | 7 of 44 | not measured |
| Base model + adapter | 27 of 72 | 14 of 44 | 22 of 24 |

Difference 33.3 points, 95% interval 19.4 to 48.6. "Improved, with regressions": 5 false proofs of 72, above the limit. The base model does not answer exactly like on the RTX 4060,
because the precision is not the same. A separate script found the same counts from the raw answers.

Also checked there: a clean stop asked from a second terminal (checkpoint saved at step 32), its resume, and the export (3 of 3 texts identical). QLoRA: training in 282 s and export
verified, not evaluated. Peak graphics memory 1.07 GB with LoRA and 0.55 GB with QLoRA, for estimates of 1.85 and 1.32 GB: on Linux the estimate is clearly too high.

## Interface

axe-core on 12 pages in two themes, and on the deletion dialog, after the last changes: no violation of WCAG 2.2 A or AA, nor of its good practices. No horizontal overflow at
375 pixels. Keyboard navigation checked by hand on the rail of stages. In a browser: import of a file of 605 KB, choice of a model, deletion of a dataset and of a project.

### Automatic tests in a browser, 2026-12-25

`tests/test_browser.py` drives Google Chrome with a mouse: the seven stages of a project whose dataset and model are chosen by hand, up to the downloaded export and the deletion; a file
with defects, settled and sealed; every page in both languages at 375 pixels, without a missing text, an overflow or a script error; a page without its key.

To check the tests themselves, five defects were put back in copies of the code: erased buttons in tables, a hidden main button, a missing text, an overflow, a script error. Each one
made at least one test fail, and the healthy copy passed.

## From a clone

A new clone, started with `start.cmd` on Windows and `./start.sh` on Ubuntu: demonstration complete, same adapter as above. This check found that `start.sh` had lost the right to run
in Git: corrected, with a test.

## A graphics card that is really full

Another program held the card (0.45 GB free) and Windows could promise 1.85 GB only. The preflight blocked both, named the two reasons, and `train` started nothing. A shortage
*during* a training on the card was not provoked.

## Resume on the graphics card

The training of the first run was started again with the same seed, then stopped at step 31 from a second terminal. That revealed a defect: both programs recorded the cancellation,
the supervising one failed, and its worker was stopped without saving. Corrected, with a test. So the resume started from the checkpoint of step 20, as after a crash, and
finished at step 72 with every proof: loss 0.549 to 0.045, validation 0.058.

The adapter is **not identical** to the one of the first run: largest difference between two weights 0.0023. The stop is not the cause. The losses of the two runs already differed at
step 11, before it (0.2632 and 0.2645): on this card, the same seed does not give the same numbers twice. On the processor and in simulation it does.

## Continuous integration

First run on GitHub, 2026-12-24: Windows and Ubuntu passed with Python 3.11 and 3.14. macOS failed, because the free memory was read from a file that only Linux has: the application
could not even start its simulation there. Corrected. Second run: 459 passed on
macOS, and 2 failed because they did not expect the new refusal to train there. The tests were corrected, and the
following run passed with Python 3.11.

## Not tested

A memory shortage during a training on a card, a model other than Qwen2, a graphics card on Linux outside a rented machine, cards other than the RTX 4060 and the Tesla T4.
