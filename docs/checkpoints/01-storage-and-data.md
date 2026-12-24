# Checkpoint 1: storage and Dataset Studio

**Goal.** A workspace that cannot lose or mix data, and a dataset that can be trusted for a test.

**Choices.** SQLite for states, plain files for the rest. Atomic writes, refusal of links and device names. Raw rows are kept until the
dataset is sealed; every removal is a decision of the person. Families move together, and an independent check looks for leaks.

**Files.** `fsio.py`, `ids.py`, `store.py`, `workspace.py`, `datasets/*`.

**Results.** `tests/test_ids_fsio.py`, `test_state_store.py`, `test_datasets.py`, `test_studio.py` pass on Windows and Linux.

**Commands run.** `python -m pytest tests/test_datasets.py tests/test_studio.py`

**Met on the way.** `python` on Windows can be the empty placeholder of the Microsoft Store. SQLite answers "locked" when two programs
create the file at the same moment. A stray `h2.py` in a temporary folder was imported by a library: workers now run with `-I`.

**Next.** Checkpoint 2.
