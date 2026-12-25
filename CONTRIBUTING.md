# Contributing

## Set up

Python 3.11 or newer. The application itself has no dependency; the tests need pytest, the style needs ruff.

```
uv venv .venv
uv pip install --python .venv pytest pytest-xdist ruff
```

Run the application from the source with `start.cmd` or `./start.sh`.

## Test

```
python -m pytest -m "not worker" -n 3 --dist loadfile      everything that needs no training library, about 30 seconds
python -m pytest tests/test_browser.py                       the interface in Google Chrome, needs: pip install playwright
laforge env install cpu                                    once, 0.23 GB on Windows, 0.36 GB on Linux
python -m pytest -m worker -n 2                            real trainings of a tiny network on the processor, about 2 minutes
ruff check . && ruff format --check .
```

Tests start real processes, write real files and talk to a real local server. Mocks are the last resort.

## Rules

1. **Never invent a number.** A value on a screen or in a document was measured, computed from measures, or is called an estimate.
   What was not tested is written "not tested".
2. **A test first**, and see it fail.
3. The application imports the standard library only. Training libraries are imported inside functions of `worker/`.
4. No shell, no pickle, no `trust_remote_code`, no text inserted as HTML. Tests check all four.
5. Success criteria and test splits are never changed after seeing a result. Settings are chosen on the validation split.
6. No personal path, address or secret in the repository, including in tests and screenshots.
7. A new text of the interface exists in English and French. `tests/test_interface.py` checks it.

## Common changes

**A model in the catalog**: `tools/build_catalog.py` reads the exact revision, sizes, checksums and licence from the hub. Do not edit
`catalog.json` by hand.

**An architecture**: add it to `FAMILIES` in `models/architecture.py` as "untested". It becomes "tested" when a training, a reload and
a generation were run.

**A diagnostic scenario**: add a family to `diagnostic/families.py` with its facts. Labels are computed. Any change of the corpus is
a new version, because results with another corpus are not comparable.

**A package version**: change `environments/locks/*.in`, build the four locks again with `uv pip compile --generate-hashes`, run
`tools/lock_sizes.py`, then all the worker tests.
