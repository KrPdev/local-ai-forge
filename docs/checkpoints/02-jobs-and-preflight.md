# Checkpoint 2: durable jobs and preflight

**Goal.** Never call something a success without a proof, and never start something that does not fit.

**Choices.** One folder per job, a lock as the only proof of life, final states that stay final, resume as a new job. The estimate is
itemised and always displayed next to a measure. On Windows the limit is often the memory that the system can still promise, so it is
measured too.

**Files.** `jobs/*`, `worker/runtime.py`, `worker/main.py`, `worker/drill.py`, `preflight/*`, `models/*`.

**Results.** `tests/test_jobs.py` starts real processes: crash, forced stop, lost application, damaged output. `tests/test_preflight.py`
compares the parameter formula with the published count of the three catalog models.

**Commands run.** `python -m pytest tests/test_jobs.py tests/test_preflight.py tests/test_models.py`

**Blockers.** None. The estimate for a graphics card has not been compared with a measure.

**Next.** Checkpoint 3.
