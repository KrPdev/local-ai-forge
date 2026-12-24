# Roadmap

Nothing below exists yet. An item is done when it has tests and, where it concerns quality or speed, a measure.

## Next (P1)

1. **GGUF export**, with the converter of llama.cpp, a new evaluation after conversion, and a clear difference between the 4 bits of
   the training (NF4) and those of the inference format.
2. **Merged model**, with a check of the disk space and the same comparison of texts after reloading.
3. **More architectures** beyond Qwen2, each one trained, saved, reloaded and evaluated before it is called supported.
4. **Portable Windows package** that needs no Python.
5. **Comparison of several trainings** on one page, with a warning when a test set is used too often.
6. Optional links with Local AI Doctor and Bridge Next, without any dependency on them.
7. Measured budgets shared by users, to correct the memory estimate for other graphics cards.

## Later (P2)

- Community recipes and datasets, with provenance and licences.
- Plugins for scorers and backends.
- Training on another computer, chosen explicitly and never by default.
- Help to improve a dataset from the errors of an evaluation.
- Preference training, once the evaluation can show what it brings.

## Not planned

- Training a model from scratch or in full.
- A model that judges the answers of another model without a human-checked reference.
- Any default that sends data outside the computer.
