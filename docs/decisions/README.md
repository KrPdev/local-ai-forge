# Decisions

Each entry says what was decided, why, and what would make us change our mind.

| # | Decision | Reason | We would reconsider if |
|---|---|---|---|
| 1 | The application uses the Python standard library only | It starts at once, has nothing to install, and cannot be broken by a training library | A needed function could not be written safely in a few lines |
| 2 | Training runs in another process, in a locked environment | A memory shortage or a crash of PyTorch must not take the application down | Never |
| 3 | Files between the application and the worker | They survive both sides and can be read by a person | Several computers had to work together |
| 4 | Native Windows first | The target computer runs Windows; WSL adds a memory limit and a driver question | A needed library stopped publishing Windows wheels |
| 5 | Transformers, PEFT and TRL, not Unsloth | The same code runs on a processor, so it can be tested without a graphics card | A measured gain on 8 GB justified a second backend |
| 6 | Labels are computed from facts, never typed | 284 hand-typed labels would contain errors that nobody finds | Never |
| 7 | Criteria are fixed and hashed before the training, and the evaluation cannot use others | Otherwise one can always find a criterion that is met | Never |
| 8 | Default goal: 10 points, with a 95% interval above zero | Below 10 points, 72 examples from 24 families cannot tell progress from chance | The test set became larger |
| 9 | The interval draws whole families | Three variants of one scenario succeed or fail together | Never |
| 10 | A loss of more than 5 points against a careful prompt must be ruled out | A prompt costs nothing to train. A simple average would let an adapter that is 5 points worse pass in 38% of cases | Never |
| 10a | No verdict below 20 test families | With one family, chance alone gives "improved" in 40% of cases, with ten in 5% | A better method for small samples was proven |
| 10b | Shared words never lead to "improved", only to "closer to the expected wording" | An adapter can copy the style and get every fact wrong | A reference checked by a person existed for facts |
| 10c | The options stored in the files of a model are ignored during generation | Qwen2.5 asks for a repetition penalty that Transformers applies silently, and that hits the base model harder than the adapter | Never |
| 10d | After QLoRA, everything is measured in 4 bits | The base model in full precision may not fit, and is another model | A measure in full precision was added next to it |
| 10e | LoRA by default for small models, QLoRA when memory requires it | On the one pair of runs made, QLoRA was slower and scored lower | Several seeds showed the opposite |
| 11 | No automatic restart of a job | After a crash the truth is unknown; the person decides | Never |
| 12 | A training without all its proofs is a failure | A finished progress bar is not a result | Never |
| 13 | Exports hold aggregates only, and neutral sentences for private data | An adapter is meant to be shared, its test examples are not | The owner of the data chose otherwise explicitly |
| 14 | No merged model and no GGUF yet | Both change the behaviour, so both need a new evaluation | The evaluation of a converted model was ready (P1) |
| 15 | The workspace is a visible folder in the user profile | Packaged Windows applications see a private copy of AppData, so two programs could disagree | Never |
| 16 | A ticket that works once for the browser | The command line of a browser can be read by other accounts | Browsers offered a better channel |
| 17 | Visual identity: hallmarks | An assay office strikes a mark only after testing the metal, which is the promise of this tool | Users did not understand it |

## Known compromises

- The author of the corpus also wrote the rules and the test scenarios. A test makes sure that every phrase of the rules exists in the training split, but the
  score of the rules stays optimistic, and the report says so.
- With 24 test families, real but moderate gains are often reported as "not demonstrated". We prefer this error to the opposite one.
- The micro model proves the path, not a benefit: it is too small to understand the questions.
- The memory estimate is a formula, corrected with measures of one model (0.5 billion parameters) on one card. For anything else, trust the rehearsal.
