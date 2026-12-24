# Checkpoint 5: evaluation and export

**Goal.** One verdict that can be checked line by line, and an adapter that travels with its proof.

**Choices.** The worker receives questions without answers. Scoring happens in the application. The criteria are those of the training job.
Two contenders need no model: the closest training example and the rules. An export is sealed after another process obtained the same text.

**Files.** `arena/report.py`, `bundle.py`, `exports.py`, `stages.py`.

**Results.** `tests/test_report.py`, `tests/test_bundle.py`, `tests/test_app.py`. Two privacy faults were found and fixed: a local path in the
report, then training examples inside the prompt of the report.

**Commands run.** `laforge demo`, on Windows with a folder name that contains spaces, accents and `&`, and on Ubuntu 24.04. Both give the adapter
`a527e1e7a227bc6e602324359e1965f9a65bfe6172fcbc9d0ce5632217fc7e7a`.

**Next.** Checkpoint 6.
