# Command line

`laforge` covers every stage, from the import to the export. Without installing anything, use `start.cmd` on Windows or `./start.sh` elsewhere: they
accept the same arguments. Examples below write `laforge` for both.

```
laforge                      open the interface
laforge demo                 run every stage offline with the simulation
laforge status               machine, environments, running job
```

## Options for every command

| Option | Effect |
|---|---|
| `--home FOLDER` | Workspace to use. Default: `~/.local-ai-forge`, or `LOCAL_AI_FORGE_HOME`. |
| `--json` | Print the result as JSON. Progress goes to the error output, so the result can be piped. |
| `--yes` | Agree in advance to the cost that is shown. Without it, a download or a real training asks first. |

Identifiers can be shortened to the first characters of their last part: `w7e5` for `project-20261224-w7e5s1gyjy`. A project can also be
given by its exact name.

These options can be written before or after the command.

Exit codes: 0 success, 1 error with its explanation (also a damaged dataset for `dataset verify`), 2 wrong usage, 3 an agreement is needed and nothing was started, 130 stopped.

## Prepare

```
laforge env list
laforge env install cpu                          0.23 GB on Windows, enough for the micro model
laforge env install cuda                         2.40 GB on Windows, for an NVIDIA card

laforge dataset diagnostic                       add the bundled dataset
laforge dataset import support.csv --source "our help desk, 2026" --license private
laforge dataset import qa.jsonl --column prompt=question --column completion=reply --column group=topic --drop duplicates
laforge dataset show ID                          what must be settled, on which rows, and with which option
laforge dataset change ID --drop invalid --redact --shares 70/10/20 --license CC0-1.0
laforge dataset seal ID
laforge dataset verify ID                        compare the files with their fingerprints

laforge model catalog                            exact revisions, sizes and estimated needs
laforge model download qwen2.5-0.5b-instruct     asks before it downloads 1.00 GB
laforge model add "D:\models\my-model"           register a folder that is already there, without copying it
laforge model micro                              make the tiny network used for tests
laforge model list
```

Roles for `--column`: `prompt`, `context`, `completion`, `system`, `group`, `label`, `split`, `id`, or `messages` for conversations.

A draft is sealed once every point is settled. `dataset import` and `dataset change` take the same options: `--drop` with `invalid`,
`duplicates`, `conflicts`, `sensitive` or `nothing`, `--redact` or `--accept-sensitive`, `--shares`, `--column`, `--source` and `--license`.

## Work

```
laforge project new "Help desk" --dataset ID --model ID --profile conservative
laforge project set ID epochs=6 learning_rate=1e-4 context=768 minimum_gain=0.05
laforge project show ID

laforge preflight ID                             need and means, measured now
laforge rehearse ID                              three real steps: true memory and speed
laforge train ID                                 Ctrl+C stops cleanly and keeps a checkpoint
laforge resume JOB
laforge evaluate ID
laforge report ID
laforge export ID --output helpdesk.zip          written only if another process obtains the same text
```

`project set` accepts any setting of the recipe, any success criterion, and `profile`, `device`, `dataset` or `model`. The recipe and the criteria
used by a training are stored with it. The criteria depend on the dataset and the model: choose both first.

## Exchange

```
laforge import helpdesk.zip                      check every file, then reload with the base model if it is here
laforge check EXPORT                             check again
laforge exports                                  list them
```

An import proves that the files are intact and that the adapter writes the same text here. The scores inside are what the sender wrote.

## Delete

```
laforge project delete ID                        its trainings, evaluations and unverified exports go with it
laforge dataset delete ID                        refused while a project uses it
laforge model delete ID                          a folder added with `model add` is only forgotten
laforge exports delete ID
```

Each one shows what goes and asks first. With `--yes`, it does not ask. The number of times a test set was used is kept after a deletion.

## Follow

```
laforge jobs --project ID
laforge log JOB
laforge cancel JOB                               clean stop with a checkpoint
laforge cancel JOB --force                       immediate stop
```

One session at a time drives a workspace. When the interface is open, a command started in a terminal hands its job over to it and waits.

## In a script

```
laforge --json --yes train ID > training.json
laforge --json evaluate ID > report.json
python -c "import json; r = json.load(open('report.json')); raise SystemExit(r['verdict'] != 'improved')"
```
