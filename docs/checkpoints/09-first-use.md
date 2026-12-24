# Checkpoint 9: first use by an outside developer

**Goal.** Let somebody who has never seen the project install it, follow the README literally, and try to break it.

Done by a Claude agent on 2026-12-24, on a clean copy, without access to the working folder. It wrote its own scorer from the documents and compared.

## What it confirmed

Runs without installation. The printed scores are the ones it recomputed from the raw answers (6 to 29 of 72, 5 to 18 of 44, 18 false proofs of 72). The base model
does not change. Same seed, same adapter, also after an interruption. The training folder holds no test example. Damaged exports are refused. Nothing is downloaded
without a yes. The local server refuses strangers.

## What it found, and what was done

Each defect has a test in `tests/test_first_use.py`, written first and seen failing.

| Finding | Correction |
|---|---|
| **High.** After a crash of the session and of its worker, the command line showed "running" for ever and refused to resume | Every command settles dead jobs first (`Supervisor.settle`). It starts nothing and leaves living and waiting jobs alone. |
| **High.** An export rewritten with invented scores and new hashes was "verified" without a word | No tool can detect a careful lie. Contradictions and relabelled simulations are refused, and every imported export says that its scores are what its sender wrote. |
| **High.** `start.cmd` returned 0 after an error | It returns the code of the application |
| `dataset verify` succeeded on a damaged dataset | Exit code 1 |
| Seven ordinary mistakes ended in a Python traceback | Each one says what is missing |
| Defective data could not be settled from a terminal | Rows, reasons and options are shown; `dataset change` applies them |
| Nothing could be deleted, and a failed import left a copy of the data | Projects, datasets, models and exports can be deleted, in the interface and in the terminal. A failed import leaves nothing. |
| A damaged toy model blocked the demonstration | It is made again, identical |
| An unusable output path was noticed after the work | Checked before |
| Several sentences of the documents were wrong or overstated | Corrected |

Deleting a project does not reset the number of times a test set was used: otherwise the warning about repeated attempts would be easy to escape.

## Found at the same time

- **On a graphics card, Transformers wanted to download compiled code from the hub and run it.** The first rehearsal stopped because the worker is offline. The function is
  now switched off (`USE_HUB_KERNELS=NO`), with a test.
- **On the development computer, something holds local HTTP requests of 256 KB or more** about one time in two. A ten-line server without any code of this project shows the
  same. Importing an adapter through the interface would often have failed. Files are now sent in pieces of 128 KB that can be repeated.
- **Every button inside a table was invisible**, among them "Choose" for a dataset or a model: a button has a `value`, and the table took it for the description of a cell.
  No automatic test and no reviewer had seen it, because the simulation chooses both by itself. Corrected, then checked in a browser: choose a model, delete a project,
  import a file of 605 KB, delete it.

## Review of the corrections themselves

The code written that evening deletes files, so Codex (GPT) reviewed it, read-only. 25 findings. What was wrong, and is corrected with tests:

| Finding | Correction |
|---|---|
| A second window could empty the trash while a deletion was still able to fail: nothing could be put back | Deletions are exclusive, and the database decides after a cut: what it still knows is put back, the rest is erased |
| A yes covered things added after the list was shown | The yes is bound to the exact list. If it changed, the question is asked again. |
| A project could choose a dataset while it was being deleted | Both checks are inside the same database transaction |
| Repairing the toy model erased a file of the user placed next to it | Only its two files are written again |
| A link put in place of a folder could lead a deletion outside the workspace | Paths are rebuilt and links refused |
| A worker that was just starting could be declared dead | It counts as dead only if it had begun to work, or after 30 seconds |
| An export verified once, then failing a new check, went away with its project | It stays, as "not checked" |
| Two simultaneous ends of one upload imported it twice | It is taken once, under a lock. On Windows, two simultaneous moves of one file can both succeed. |
| Forgotten uploads could fill the disk; a truncated download was saved without a word | One hour of life and a reserve of 500 MB; every piece is measured |
| In the terminal: a name saved although the rest was refused, conversations impossible to map, large files read before their limit | Corrected |

Not done: writing a large export to the disk piece by piece in the browser. It is assembled in memory, which is enough for adapters of a few megabytes.
