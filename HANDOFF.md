# Handoff

Read this first if you take over. Updated on 2026-12-24, in the evening.

## Goal

Let a developer with an ordinary PC specialise a small language model, then prove whether it improved. The promise is the proof.
The complete brief of the owner is summed up in `ARCHITECTURE.md`, `docs/decisions/README.md` and `ROADMAP.md`.

## State

Everything of the first priority exists and works: application, command line, local server, bilingual interface, simulation, verified export, and since the evening of
2026-12-24 a complete run on the owner's RTX 4060 with Qwen2.5-0.5B-Instruct (LoRA: 5 to 28 right verdicts of 72; QLoRA: 4 to 21; both "improved, with regressions").

Read `docs/AUDIT.md` for PASS or FAIL by criterion, and `docs/reports/test-report-2026-12-24.md` for the numbers. Four independent reviews were done and corrected:
`docs/checkpoints/08-reviews.md` and `09-first-use.md`.

The repository `KrPdev/local-ai-forge` is on GitHub and public since 2026-12-25, with the agreement of the owner.

## Workspaces on this computer

| Folder | Content |
|---|---|
| `D:\LocalAIForge` | CUDA environment, Qwen2.5-0.5B, projects "Pilot LoRA" and "Pilot QLoRA" |
| `%USERPROFILE%\.local-ai-forge` | Processor environment, one simulation, one micro project |

## To do next

1. The missions listed at the end of `docs/AUDIT.md`.
2. Do not train again to pass the failed safeguard and keep the best result: the test set would lose its value. Change the recipe if there is a reason, and count the attempts.
3. Three seeds are recorded in the test report. The next real progress needs new test families, not more runs on the same test set.

The interface is tested in Google Chrome by `tests/test_browser.py`: `pip install playwright`, then `pytest tests/test_browser.py`. Without them, these tests are skipped.

## Decisions that shape the code

1. The application is pure standard library. Training runs in another process, in a locked environment.
2. A job is a folder of plain files. A success needs a result, matching hashes and every proof. Nothing is relaunched automatically.
3. Levels of evidence: SIMULATION, MICRO, REAL, LOCAL MODEL. Always displayed.
4. Labels are computed from facts by `diagnostic/policy.py`. Test splits and criteria are never changed after a result.
5. The training job never receives the test split. The evaluation job never receives the expected answers.
6. A missing measurement is never a success. No verdict below 20 test families.

## Commands

```
start.cmd                                                       the application
.venv\Scripts\python.exe -m pytest -m "not worker" -n 3 --dist loadfile     about one minute
.venv\Scripts\python.exe -m pytest tests\test_training.py -n 3  real trainings, about 90 seconds, needs: laforge env install cpu
.venv\Scripts\ruff.exe check .
```

On this machine `python` is the empty Microsoft Store placeholder: use `py -3` or the project environment.

## Rules from the owner

- Nothing is published, pushed or sent without an explicit agreement. Heavy downloads and real trainings on the card need one too.
- Never invent a number. Write "not tested" when something was not tested.

## Last complete run

Windows, Python 3.13, everything except real trainings, 2026-12-25: 470 passed, 1 skipped, browser tests included.
