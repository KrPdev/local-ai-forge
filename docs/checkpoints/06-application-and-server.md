# Checkpoint 6: application layer, command line, local server

**Goal.** One entry point for everything, reachable by a person, a script and a page, and by nobody else.

**Choices.** `Forge` in `app.py` is the only door. The command line shows the cost and asks. The server listens on 127.0.0.1, checks Host, Origin
and a random key, and opens the browser with a ticket that works once.

**Files.** `app.py`, `library.py`, `cli.py`, `server.py`, `start.cmd`, `start.sh`.

**Results.** `tests/test_cli.py`, `tests/test_server.py`, `tests/test_hardening.py`.

**Met on the way.** On Windows the empty device presents itself as a terminal, so a question could crash instead of being refused. Local HTTP replies
were sometimes held for twenty seconds, probably by an antivirus filter; the interface and the downloads now survive that.

**Next.** Checkpoint 7.
