# Security

Local AI Forge runs on one computer, for one person. It has no account, no telemetry and no cloud service.

## What it protects against

| Threat | Protection |
|---|---|
| Another web page in your browser talks to the local server | Listens on 127.0.0.1 only. Unknown `Host` and `Origin` values are refused, no CORS header is sent, every call needs a random key. |
| Another account of the computer uses the interface | The browser is opened with a ticket that works once. On Linux the workspace is readable by its owner only. |
| A hostile model folder | No code of a model is ever run (`trust_remote_code` is always off). Pickled weights are refused, only safetensors are read, headers are validated first. |
| A model that changes after it was checked | Exact revision and checksums at download, fingerprints checked before each use and again just before loading. |
| A hostile export or archive | Fixed list of file names, size limits, no link, no nested folder, every file compared with the manifest, plain LoRA configurations only. |
| A hostile dataset file | Size and row limits. Text is always inserted as text, never as HTML, under a strict Content Security Policy. |
| Command injection, path traversal | Processes are started with argument lists, never a shell. Identifiers are generated here and checked. Links are refused, not followed. |
| Leaks through journals | Workers receive an allow-list of environment variables, without your tokens. Credentials and the name of your user folder are masked. |
| An export that lies about its scores | Not detectable in general. Contradictions between its files are refused, a simulation cannot be relabelled, and every imported export says that its scores come from its sender. |
| Leaks through exports | Results without any example, prompt, identifier or local path. For your own data, the reload check uses neutral sentences. |
| Supply chain | Every package is pinned with its SHA-256 and installed as a wheel, in an environment that belongs to the application. |

The network is used in two cases only, each after your agreement to an exact size: installing a training environment and
downloading a model. Everything else runs offline, including the training libraries, which are started with their hub access
disabled. On a graphics card, recent versions of Transformers fetch compiled code from the hub and run it: that is switched off too.

## What it does not protect against

- **An adapter can memorise its training examples.** Do not share one that was trained on private data. The detection of sensitive
  values recognises keys, passwords, addresses, phone and bank numbers. It does not recognise a name or a story.
- A program that already runs under your account can read the workspace, like all your files.
- On Windows, a workspace placed outside your user folder (`--home D:\forge`) inherits the permissions of that place, which often
  lets other accounts read it.
- The declared licence of a model or of data is copied, not verified.
- Deleting a project, a dataset or a model erases its files. It does not overwrite the disk, and it does not touch your backups.
- Model output is text from a statistical model. Do not run what it writes.

## Verified

Each protection above has a test: `tests/test_server.py`, `tests/test_hardening.py`, `tests/test_bundle.py`,
`tests/test_ids_fsio.py`, `tests/test_environments.py`. An independent review on 2026-12-24 found 23 weaknesses, 10 of them serious. They were fixed
and each one that can be tested has its test in `tests/test_hardening.py`. No professional audit was done.

## Known behaviour with some antivirus filters

During development, local HTTP replies above 64 KB were sometimes held for about twenty seconds, then cut. It happened on a
computer with Avast and came and went. The same day, a ten-line server without any code of this project lost about half of the HTTP requests of
256 KB or more, while the same bytes outside HTTP always arrived. So something on that computer holds local HTTP traffic; which program it is was
not proven. The files of the interface are kept small, long reports are compressed, files travel in pieces of 128 KB in both directions, and pieces
and reading requests can be repeated. Downloads from the hub continue where they stopped.

## Reporting a problem

Use [private vulnerability reporting](https://github.com/KrPdev/local-ai-forge/security/advisories/new) on GitHub. Please do not open a public issue for a
vulnerability.
