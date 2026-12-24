# Dataset card: Forge Diagnostic 1.1.0

A small, original and synthetic dataset about broken local AI setups. It teaches a model to conclude only what the observations prove.

| | |
|---|---|
| Examples | 284: 144 train, 24 validation, 72 test, 44 out of distribution |
| Language | English |
| Licence | CC BY 4.0 |
| Seed | 20261224 |
| File | `src/local_ai_forge/diagnostic/data/forge-diagnostic-1.1.0.jsonl` |
| SHA-256 | `1874866f5f3c7e6df06dd686955c5f9db89a9bbc48b192defd94f32a8198ea89` |
| Origin | Written for this project on 2026-12-23 and 2026-12-24. No real log, person or machine, no text taken from another corpus. |

## The task

The model receives an engine, a target address, an expected model and a few numbered observations. It answers with one JSON object
([schema](../src/local_ai_forge/diagnostic/data/diagnostic.schema.json)):

```json
{"evidence": ["o2"], "verdict": "server_unreachable", "generation_proven": false, "next_checks": ["start_server", "confirm_port"]}
```

| Verdict | Meaning |
|---|---|
| `server_unreachable` | Nothing accepts the connection at this address |
| `wrong_endpoint` | Something answers, but on a wrong path or protocol, or it is another program |
| `model_not_found` | The exact identifier is absent or unknown |
| `timeout` | The request was accepted, no answer came in time |
| `generation_unverified` | The model is listed or loaded, but no text was obtained from it |
| `contradictory_evidence` | Two current measurements exclude each other |
| `insufficient_evidence` | None of the other verdicts is proven, also when the cause has no name in this list |
| `generation_confirmed` | The expected model really wrote a text |

An HTTP 200, an empty text or a text from another model never prove a generation. What a person says proves nothing. A newer measurement replaces an older one.

## How it was made

1. Each case is a list of facts, such as `connect:refused` or `gen:empty`.
2. `diagnostic/policy.py` computes the expected answer from the facts. No label is typed by hand.
3. The sentences of 102 families were written by hand: 80 for the main distribution (three variants each) and 22 for the out-of-distribution test (two
   variants each), with other situations, a different style and engines that training never names.
4. Whole families go to one split. The draw makes sure that every kind of proof found in the test also exists in the training. The splits are
   written in the file and never drawn again.

## Scoring

Fixed rules, no model as a judge (`diagnostic/scorer.py`): well-formed answer, right verdict, right evidence cited, useful next checks, unjustified
conclusion, false proof, abstention when it was due, invented elements.

The main score, *right verdicts*, counts an answer when its verdict is the expected one **and** it does not claim a proof that does not exist.

## Limits

- One author wrote the scenarios, the policy and the hand-written rules. Another author would find situations that are missing here.
- 24 test families give wide intervals. In a simulation by an independent reviewer, a real gain of 20 points was recognised about one time in three, and
  a gain of 30 points two times in three. "Not demonstrated" therefore often means "not enough examples to know".
- 16 of the 24 test families rest on the same facts as a training family, told in other words. The test measures new wording more than new situations.
  The out-of-distribution part measures new situations better.
- English only, short observations, one problem at a time.
- It measures a narrow skill. A good score does not make a model a good assistant.

## Versions

| Version | Change |
|---|---|
| 1.1.0, 2026-12-24 | After an independent review: three contradictions that were not real ones were rewritten, a stopped engine, a container and another program behind the port got their own facts and better checks, unrealistic pairs of engine and route were removed, the instruction says what to do when no verdict fits, and the splits were drawn again so that no kind of proof is tested without being taught. |
| 1.0.0, 2026-12-24 | First version, never published |

No training of a language model had taken place when 1.1.0 replaced 1.0.0, so no result was made obsolete.

## Rebuild it

```
python -m local_ai_forge.diagnostic.corpus
```

The result is identical to the last byte. Any change of content is a new version with a new file name.
