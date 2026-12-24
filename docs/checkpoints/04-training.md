# Checkpoint 4: training, three times

**Goal.** A training that is real at every level of evidence, with proofs.

**Choices.** The simulation is a low-rank correction learned in plain Python. The micro model is a Qwen2 network of 985,216 parameters made
on the spot. The real backend uses TRL with prompt and completion columns. All three return the same facts and proofs.

**Files.** `worker/simulation.py`, `worker/micro.py`, `worker/transformers_backend.py`, `environments/*`, `worker/install.py`, `worker/fetch.py`.

**Results.** `tests/test_simulation.py`, `tests/test_training.py`, `tests/test_environments.py`. A stopped or killed training that is resumed gives the
same adapter, byte for byte, as one that was never stopped, with the simulation and with the real libraries on the processor.

**Commands run.** `laforge env install cpu --yes`, `python -m pytest tests/test_training.py -n 2` (8 passed in 122 s)

**Blockers.** CUDA is not tested: it needs 2.40 GB of packages, 1.00 GB of model and a free graphics card, so the agreement of the owner.

**Next.** Checkpoint 5.
