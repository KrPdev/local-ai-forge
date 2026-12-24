# Checkpoint 3: Forge Diagnostic, policy and scorers

**Goal.** An original dataset whose answers are right by construction, and scorers that no model can flatter.

**Choices.** A case is a list of facts. `policy.py` computes the verdict, the evidence and the useful checks. Sentences are written by
hand, 80 families for the main distribution and 22 for the out-of-distribution test. Splits are frozen in the file. HTTP 200 alone never
proves a generation.

**Files.** `diagnostic/*`, `arena/stats.py`, `arena/contract.py`, `arena/judge.py`, `arena/text_scorer.py`.

**Results.** 284 cases: 144 train, 24 validation, 72 test, 44 out of distribution. No leak found between splits.

**A lesson.** The hand-written rules of the first version found 44 of the 72 test cases. A reviewer showed that 16 of their phrases matched test
sentences and no training sentence: the author had them in mind. Rewritten with training sentences only, which a test now enforces, they find 21 of 72.
The corpus itself became version 1.1.0, see [the dataset card](../DATASET.md).

**Commands run.** `python -m pytest tests/test_diagnostic.py tests/test_arena.py`

**Known limit.** One author for scenarios, policy and rules. A second author would make the test harder.

**Next.** Checkpoint 4.
