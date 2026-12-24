# Checkpoint 8: independent reviews

**Goal.** Let somebody who did not write the code try to prove it wrong.

## Security and robustness

Done by Codex (GPT), read-only, on 2026-12-24. 23 findings: 10 high, 10 medium, 3 low. Each one was first reproduced by a test that failed, then fixed.

| Finding | Correction |
|---|---|
| The prompt with examples, so training data, was copied into exported reports | Exported reports are an allow-list of fields |
| Transformers replaces an invalid loss by an average before it is logged | The filter is off, and an invalid loss or gradient stops the training |
| A training could be a success although one of its proofs was false | Proofs decide, whatever the backend |
| A file added to a model folder changed what was loaded, without a word | New loadable files are refused, and the worker checks again just before loading |
| A rewritten manifest kept the "verified" status of an export | Its digest is kept outside the bundle and compared |
| A small crafted file could fill the memory | Strict safetensors layout, exact shapes, limits before parsing |
| Settings changed in another tab could slip into a training that had been agreed | One snapshot for the measure and the start |
| A worker that started late could work in secret after the application gave the job up | A marker that late workers find |
| On Linux, cancelling an installation stopped the worker that had to report it | Its own process group |
| The key of the interface was visible in the command line of the browser | A ticket that works once |

The others are in `tests/test_hardening.py`. Not done, on purpose: protection against a program that already runs under the same account.

## Science and training

Done by a Claude agent that had not seen the code before, on 2026-12-24. 28 findings: 2 critical, 5 high, 10 medium, 11 low. It ran the code of the project with
its own scripts and read the sources of Transformers, PEFT and TRL.

| Finding | Correction |
|---|---|
| On ordinary data, an adapter with a better style and every fact wrong was "improved" | Exact answers by default when answers are short. Shared words only lead to "closer to the expected wording". |
| One test example was enough for a verdict | No verdict below 20 test families, announced in the preflight |
| A repetition penalty hidden in the files of Qwen2.5 was applied | Options of the model files are ignored, the ones used are written in the report |
| After QLoRA, the base model was reloaded in full precision and would not have fitted | Reload, evaluation and check in 4 bits |
| A failure after the last step could never be repaired | Checkpoints carry the proofs. While fixing it we found that the Hugging Face Trainer adds a step when none is left. |
| Answers of the base model were cut at 80 tokens | At least 256, and the share of cut answers is shown |
| Some labels contradicted the doctrine, and a central situation was missing from the test | Corpus 1.1.0 |
| Intervals ignored that variants of a scenario go together | Intervals by family, with a test of their coverage |
| Rules contained phrases that only exist in the test | Every phrase must match a training sentence |

One remark was not followed: TRL does pad sequences to multiples of 128 on every card, according to its source.
