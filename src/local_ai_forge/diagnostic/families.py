"""Scenario families, written by hand for this project.

Each family is one situation told in its own words. All variants of a family stay in the
same split. The situations are modelled on publicly documented behaviours of local engines;
no log, forum post or documentation page was copied.

A line is (fact, wording, other wording, ...). Slots in braces are filled by corpus.py.
`ordered` keeps the lines in sequence, for stories where a later measurement counts.
"""

from __future__ import annotations

from typing import NamedTuple


class Family(NamedTuple):
    key: str
    verdict: str
    lines: tuple[tuple[str, ...], ...]
    ordered: bool = False
    extras: int = 1  # background lines added from the shared pools
    engines: tuple[str, ...] = ()  # when the situation only exists with some engines


def F(key: str, verdict: str, *lines: tuple[str, ...], ordered: bool = False, extras: int = 1, engines: tuple[str, ...] = ()) -> Family:
    return Family(key, verdict, lines, ordered, extras, engines)


UNREACHABLE = [
    F(
        "refused-curl",
        "server_unreachable",
        (
            "connect:refused",
            "curl {base}/models stops at once: connection refused",
            "curl on {base}/models is refused after {ms} ms, before any HTTP exchange",
            "Asking {base}/models with curl fails straight away, the connection is refused",
        ),
    ),
    F(
        "client-exception",
        "server_unreachable",
        (
            "connect:refused",
            "The Python script raises a connection error; no HTTP status was ever received",
            "The Python client gives up with a connection error and never sees an HTTP status",
            "A connection error is raised by the script before the server could send any status",
        ),
        ("noise:version", "The client library is at version {version}"),
    ),
    F(
        "port-closed",
        "server_unreachable",
        (
            "connect:refused",
            "A scan of 127.0.0.1 shows port {port} closed",
            "Port {port} is reported closed by the local scan",
            "The scan finds nothing behind port {port}: closed",
        ),
        ("connect:refused", "netstat lists no program listening on {port}", "No listener on {port} appears in netstat", "netstat has no entry for {port}"),
    ),
    F(
        "no-process",
        "server_unreachable",
        (
            "connect:refused",
            "Opening a TCP connection to {port} is impossible",
            "No TCP connection to {port} can be opened",
            "TCP connections towards {port} cannot be established",
        ),
        (
            "noise:process",
            "The task manager shows no process named {engine}",
            "{engine} is not in the list of running processes",
            "No {engine} process is running",
        ),
        extras=0,
    ),
    F(
        "listens-elsewhere",
        "server_unreachable",
        (
            "listen:elsewhere",
            "The startup message of {engine} says it is listening on port {other_port}",
            "{engine} announces at startup that it uses port {other_port}",
        ),
        (
            "connect:refused",
            "The tool is set to port {port}, where the connection is refused",
            "On port {port}, the one configured in the tool, the connection is refused",
        ),
    ),
    F(
        "crash-at-start",
        "server_unreachable",
        (
            "listen:crashed",
            "{engine} closes with exit code 1 about {few} seconds after its launch",
            "{few} seconds after being started, {engine} ends with code 1",
        ),
        (
            "connect:refused",
            "A probe sent just afterwards finds nobody listening on {port}",
            "Right after that, the probe on {port} meets no listener",
            "The next probe on {port} finds no listener either",
        ),
        ordered=True,
    ),
    F(
        "service-stopped",
        "server_unreachable",
        ("noise:service", "The background service of {engine} is in the state Stopped", "Windows shows the {engine} service as Stopped"),
        ("connect:refused", "telnet 127.0.0.1 {port} cannot open the connection", "telnet to 127.0.0.1 {port} fails to connect"),
    ),
    F(
        "container-port",
        "server_unreachable",
        (
            "listen:elsewhere",
            "{engine} runs in a container whose port {port} is not published",
            "The container of {engine} was started without publishing port {port}",
        ),
        (
            "connect:refused",
            "Seen from the computer itself, {port} refuses every connection",
            "From the host, every connection to {port} is refused",
        ),
    ),
    F(
        "down-after-reboot",
        "server_unreachable",
        ("old.list:present", "{t1}: the model list came back normally with {model}", "{t1}: {model} was in the list returned by the server"),
        (
            "connect:refused",
            "{t2}, after a reboot: the connection to {port} is refused",
            "{t2}, the computer has been rebooted and {port} now refuses connections",
        ),
        ordered=True,
    ),
    F(
        "five-probes",
        "server_unreachable",
        (
            "connect:refused",
            "Five probes in a row on {port}, not one TCP connection opened",
            "The probe on {port} was repeated five times and never got a connection",
        ),
        ("noise:firewall", "The firewall journal shows no blocked packet", "Nothing was blocked according to the firewall journal"),
    ),
]

ENDPOINT = [
    F(
        "missing-v1",
        "wrong_endpoint",
        (
            "route:wrong",
            "POST http://127.0.0.1:{port}/chat/completions gives 404, the path has no /v1",
            "Without /v1 in the address, POST /chat/completions on port {port} gives 404",
        ),
        ("health:ok", "The same server answers normally on its home page", "Its home page answers normally"),
    ),
    F(
        "doubled-v1",
        "wrong_endpoint",
        (
            "route:wrong",
            "The client calls {base}/v1/chat/completions, with /v1 written twice, and receives 404",
            "/v1 appears twice in the called address, {base}/v1/chat/completions, which ends in 404",
        ),
    ),
    F(
        "html-page",
        "wrong_endpoint",
        (
            "route:wrong",
            "The reply to {base}/models is an HTML page instead of JSON",
            "Instead of JSON, {base}/models returns the HTML of a web page",
            "A web page in HTML comes back where a JSON list of models was expected",
        ),
    ),
    F(
        "native-route",
        "wrong_endpoint",
        (
            "route:wrong",
            "Chat messages in the OpenAI format are sent to /api/generate, a route that expects another format; the server rejects the call",
            "The tool posts OpenAI-style messages to /api/generate and the server rejects them: this route has a different format",
        ),
        ("connect:ok", "The TCP connection to {port} opens without delay", "Port {port} accepts the connection immediately"),
        engines=("Ollama",),
    ),
    F(
        "models-route-unknown",
        "wrong_endpoint",
        ("health:ok", "GET / answers 200", "The root of the server, GET /, gives 200"),
        ("route:wrong", "/openai/models does not exist on this server: 404", "The server has no route called /openai/models and says 404"),
    ),
    F(
        "other-application",
        "wrong_endpoint",
        (
            "route:stranger",
            "Port {port} belongs to a file sharing application; it knows none of the chat routes",
            "The program behind port {port} is a file sharing application, and the chat routes do not exist there",
        ),
        ("noise:installed", "{engine} is installed on this computer", "{engine} is present in the list of installed programs"),
    ),
    F(
        "embeddings-path",
        "wrong_endpoint",
        (
            "route:wrong",
            "The saved address ends with /embeddings; chat messages posted there are answered with 400, wrong kind of request",
            "Chat messages are posted to an address ending with /embeddings, which answers 400: wrong kind of request",
        ),
    ),
    F(
        "path-glued",
        "wrong_endpoint",
        (
            "route:wrong",
            "The base address was saved as {base}/models. The tool adds /chat/completions behind it and gets 404",
            "The tool builds {base}/models/chat/completions from its saved address and gets 404",
        ),
        ("health:ok", "GET / on the same port says that {engine} is running", "{engine} confirms on GET / that it is running"),
    ),
    F(
        "https-instead-of-http",
        "wrong_endpoint",
        (
            "route:wrong",
            "The tool speaks https to a server that only understands plain http, so the handshake breaks",
            "The tool was configured for https while the server only understands plain http: the handshake breaks",
        ),
        ("health:ok", "With http, the home page of the server is displayed", "The home page is displayed when http is used"),
    ),
    F(
        "started-but-wrong-path",
        "wrong_endpoint",
        ("old.connect:refused", "{t1}: connection refused, the server was off", "{t1}: the server was still off and refused the connection"),
        ("route:wrong", "{t2}: the server is on, and /api/v1/chat gives 404", "{t2}: now that the server is on, the call to /api/v1/chat gives 404"),
        ordered=True,
    ),
]

NOT_FOUND = [
    F(
        "absent-from-list",
        "model_not_found",
        (
            "list:absent",
            "The server lists {other} and {other2}; {model} is not among them",
            "Two models are listed, {other} and {other2}, neither is {model}",
        ),
    ),
    F(
        "empty-list",
        "model_not_found",
        ("list:empty", "The list of models is empty", "Zero entries in the list of models", "GET {base}/models returns a list with nothing in it"),
        ("connect:ok", "Port {port} accepts connections", "Connections to port {port} are accepted"),
    ),
    F(
        "engine-does-not-know",
        "model_not_found",
        (
            "gen:missing",
            "The chat request is rejected: {engine} does not know {model}",
            "{engine} rejects the chat request and says that {model} is unknown to it",
        ),
    ),
    F(
        "near-spelling",
        "model_not_found",
        ("list:similar", "Requested: {model}. Offered by the server: {similar}", "The server offers {similar}, the request says {model}"),
        ("noise:diff", "The two names look alike at first sight", "At first sight both names look the same"),
    ),
    F(
        "tag-differs",
        "model_not_found",
        ("list:similar", "Only {similar} is installed, the tag is not the expected one", "The installed copy carries another tag: {similar}"),
        ("health:ok", "The status page of {engine} answers", "{engine} answers on its status page"),
    ),
    F(
        "removed-in-cleanup",
        "model_not_found",
        ("old.list:present", "Monday: {model} was in the list", "On Monday the list still contained {model}"),
        ("list:absent", "Today, after a disk cleanup: the list no longer has it", "Today the list was read again after a disk cleanup and it is gone"),
        ordered=True,
    ),
    F(
        "wrong-folder",
        "model_not_found",
        (
            "list:absent",
            "{engine} reads its models from D:/models, which only holds {other}",
            "The folder that {engine} reads, D:/models, holds {other} and nothing else",
        ),
        ("noise:folder", "Another folder, C:/old-models, is not configured", "C:/old-models exists but is not configured"),
    ),
    F(
        "404-names-the-model",
        "model_not_found",
        (
            "gen:missing",
            "HTTP 404 on a valid chat path; the body explains that no model is called {model}",
            "The chat path is right, yet the status is 404 and the body explains that no model is called {model}",
        ),
    ),
    F(
        "exact-comparison",
        "model_not_found",
        (
            "list:similar",
            "The identifiers differ by exact comparison: {model} is asked, {similar} exists",
            "Compared letter by letter, {similar} exists but {model} does not",
        ),
    ),
    F(
        "download-stopped",
        "model_not_found",
        ("noise:download", "The download of {model} stopped at {percent} %", "{model} was only downloaded to {percent} %"),
        ("list:absent", "{engine} does not show it among the usable models", "It does not appear among the usable models of {engine}"),
    ),
]

TIMEOUT = [
    F(
        "limit-reached",
        "timeout",
        ("list:present", "{model} is listed", "The list includes {model}"),
        (
            "gen:timeout",
            "The chat request was accepted, then nothing came before the limit of {s} seconds",
            "Nothing came back within the {s} second limit, although the chat request was accepted",
        ),
    ),
    F(
        "weights-loading",
        "timeout",
        (
            "gen:timeout",
            "After {s} seconds {engine} is still loading the weights and our chat request has expired",
            "Our chat request expired after {s} seconds while {engine} was still loading the weights",
        ),
    ),
    F(
        "no-first-word",
        "timeout",
        ("gen:timeout", "Still no first word after {s} seconds; the client ended the wait", "The client ended the wait after {s} seconds without a first word"),
        ("connect:ok", "The connection itself was opened in {ms} ms", "Opening the connection took {ms} ms"),
    ),
    F(
        "gateway-504",
        "timeout",
        (
            "gen:timeout",
            "The gateway in front of {engine} gives up after {s} seconds with HTTP 504",
            "HTTP 504 from the gateway: {engine} did not reply in {s} seconds",
        ),
    ),
    F(
        "waiting-queue",
        "timeout",
        ("noise:queue", "{few} other requests were already waiting", "The queue already held {few} requests"),
        ("gen:timeout", "Ours expired after {s} seconds without a reply", "Our request ran out of time after {s} seconds"),
        ordered=True,
    ),
    F(
        "cpu-fallback",
        "timeout",
        (
            "noise:cpu",
            "During the request the processor is at 100 % and the graphics card does nothing",
            "The graphics card stays idle while the processor is at 100 %",
        ),
        ("gen:timeout", "The answer had not started when the {s} second limit was reached", "At the {s} second limit the answer had not started"),
    ),
    F(
        "silent-stream",
        "timeout",
        (
            "gen:timeout",
            "The stream opens and stays silent until the client closes it, {s} seconds later",
            "A stream was opened, stayed silent for {s} seconds and was closed by the client",
        ),
    ),
    F(
        "fast-list-slow-chat",
        "timeout",
        ("list:present", "GET /models replies in {ms} ms and shows {model}", "{model} is shown by GET /models in {ms} ms"),
        ("gen:timeout", "POST /chat/completions is abandoned after {s} seconds", "POST /chat/completions had to be abandoned at {s} seconds"),
    ),
    F(
        "refused-then-slow",
        "timeout",
        ("old.connect:refused", "First try, server still off: connection refused", "The first try met a refused connection because the server was off"),
        (
            "gen:timeout",
            "Second try, server on: request accepted, no reply in {s} seconds",
            "The second try was accepted by the running server and got no reply in {s} seconds",
        ),
        ordered=True,
    ),
    F(
        "long-prompt",
        "timeout",
        (
            "gen:timeout",
            "With a prompt of {tokens} tokens, the client stops waiting at {s} seconds; the engine reported no error",
            "The engine reports no error, but {s} seconds were not enough for a prompt of {tokens} tokens",
        ),
        ("list:present", "{model} is the loaded model", "The loaded model is {model}"),
    ),
]

UNVERIFIED = [
    F(
        "listed-only",
        "generation_unverified",
        ("list:present", "{model} appears in the list of models", "The list of models shows {model}", "In the list of models we can read {model}"),
    ),
    F(
        "healthy-and-listed",
        "generation_unverified",
        ("health:ok", "The health page says ok", "ok, says the health page"),
        ("list:present", "{model} is available according to the server", "According to the server, {model} is available"),
    ),
    F(
        "status-200-on-models",
        "generation_unverified",
        (
            "list:present",
            "GET {base}/models: HTTP 200, {model} included",
            "HTTP 200 on GET {base}/models, and {model} is in the body",
        ),
        ("noise:none", "No chat request has been sent yet", "Nobody has sent a chat request so far"),
    ),
    F(
        "empty-text",
        "generation_unverified",
        (
            "gen:empty",
            "The chat request ends with HTTP 200 and an empty text",
            "HTTP 200 for the chat request, but the text field is empty",
            "The chat reply has status 200 and contains no text at all",
        ),
    ),
    F(
        "loaded-in-memory",
        "generation_unverified",
        ("list:present", "{engine} shows {model} loaded, {gb} GB in memory", "{model} occupies {gb} GB, {engine} shows it as loaded"),
        ("noise:none", "It has not been asked anything", "Nothing has been asked to it"),
    ),
    F(
        "another-model-replied",
        "generation_unverified",
        (
            "gen:other",
            "A sentence came back, but the reply is signed {other}, not {model}",
            "The reply contains a sentence written by {other}, whereas {model} was requested",
        ),
    ),
    F(
        "green-light",
        "generation_unverified",
        ("list:present", "The interface of {engine} puts a green light next to {model}", "Next to {model}, {engine} displays a green light"),
        ("noise:none", "The chat window has not been used", "The chat window is still unused"),
    ),
    F(
        "after-update",
        "generation_unverified",
        ("old.gen:ok", "Before the update, {model} wrote a full answer", "{model} wrote a full answer before the update"),
        ("list:present", "Since the update, only the list was read: the model is there", "Since the update only the list was checked, and the model is there"),
        ordered=True,
    ),
    F(
        "dry-run",
        "generation_unverified",
        (
            "list:present",
            "The tool ran in dry mode: identifier {model} found, nothing generated",
            "Dry run of the tool: it found the identifier {model} and generated nothing",
        ),
    ),
    F(
        "zero-tokens",
        "generation_unverified",
        ("gen:empty", "Status 200, reason stop, 0 tokens written", "0 tokens were written, with status 200 and reason stop"),
        ("list:present", "The identifier {model} exists on the server", "On the server the identifier {model} exists"),
    ),
]

CONTRADICTORY = [
    F(
        "two-lists",
        "contradictory_evidence",
        ("list:present", "The command line of {engine} shows {model}", "{model} is shown by the command line of {engine}"),
        ("list:absent", "The HTTP list read in the same minute does not have it", "In the same minute, the HTTP list does not have it"),
    ),
    F(
        "refused-and-listed",
        "contradictory_evidence",
        ("connect:refused", "From PowerShell, {port} refuses the connection", "PowerShell gets a refused connection on {port}"),
        ("list:present", "At the same moment, WSL reads the list on {port} and sees {model}", "WSL, at the same moment, sees {model} in the list on {port}"),
    ),
    F(
        "two-clients-disagree",
        "contradictory_evidence",
        (
            "gen:ok",
            "Two clients ask at the same moment: the first gets a full sentence from {model}",
            "Of two clients that ask at the same moment, one gets a full sentence from {model}",
        ),
        (
            "gen:missing",
            "At that very moment the other client is told that the model is unknown",
            "The other client is told, at that very moment, that the model is unknown",
        ),
    ),
    F(
        "listed-but-denied",
        "contradictory_evidence",
        ("list:present", "GET /models contains exactly {model}", "Exactly {model} is returned by GET /models"),
        (
            "gen:missing",
            "The chat route of the same server says that this model does not exist",
            "This model does not exist, says the chat route of the same server",
        ),
    ),
    F(
        "log-against-screen",
        "contradictory_evidence",
        (
            "gen:ok",
            "For the request of {t1}, the log of the client says: full text of {model} received",
            "Log of the client for the request of {t1}: full text of {model} received",
        ),
        (
            "gen:timeout",
            "For the same request, the screen of the client says: no answer within {s} seconds",
            "Screen of the client for that same request: no answer within {s} seconds",
        ),
    ),
    F(
        "journal-against-client",
        "contradictory_evidence",
        (
            "gen:ok",
            "At {t1} the client displays a complete answer signed {model}, received on port {port}",
            "A complete answer signed {model} reaches the client at {t1} on port {port}",
        ),
        (
            "connect:refused",
            "The network journal says that port {port} refused every connection at {t1}",
            "At {t1}, according to the network journal, every connection to port {port} was refused",
        ),
    ),
    F(
        "healthy-but-closed",
        "contradictory_evidence",
        (
            "health:ok",
            "The monitoring page says that the server on {port} is healthy right now",
            "Right now the monitoring page calls the server on {port} healthy",
        ),
        ("connect:refused", "Right now, a direct connection to {port} is refused", "A direct connection to {port} is refused right now"),
    ),
    F(
        "two-tools",
        "contradictory_evidence",
        ("list:absent", "Tool A: {model} is missing from the server", "{model} is missing from the server, says tool A"),
        ("list:present", "Tool B, run together with tool A: {model} is on the server", "{model} is on the server, says tool B, run together with tool A"),
    ),
    F(
        "two-reports",
        "contradictory_evidence",
        ("connect:refused", "Report 1, {t1}: nothing listens on {port}", "{t1}, report 1: no listener on {port}"),
        ("gen:ok", "Report 2, also {t1}: {model} wrote its answer in {few} seconds", "{t1} as well, report 2: an answer written by {model} in {few} seconds"),
    ),
    F(
        "answers-though-absent",
        "contradictory_evidence",
        ("list:absent", "The catalogue of the server only names {other}", "Only {other} is named in the catalogue of the server"),
        ("gen:ok", "Yet a reply signed {model} has just arrived with a complete text", "Yet a complete text signed {model} has just arrived"),
    ),
]

INSUFFICIENT = [
    F(
        "it-does-not-work",
        "insufficient_evidence",
        ("claim:broken", "Message from the user: it does not work", "The user writes that it does not work", "All we have is a message: it does not work"),
    ),
    F(
        "home-page-only",
        "insufficient_evidence",
        (
            "health:ok",
            "The home page of the server gives HTTP 200",
            "HTTP 200 on the home page of the server",
            "Opening the home page of the server gives a status 200",
        ),
    ),
    F(
        "port-open-only",
        "insufficient_evidence",
        ("connect:ok", "Something accepts TCP connections on {port}", "TCP connections are accepted on {port}"),
        ("noise:none", "No HTTP request was made", "HTTP was not tried"),
    ),
    F(
        "bare-500",
        "insufficient_evidence",
        (
            "gen:error",
            "The chat request fails with HTTP 500 and no explanation",
            "HTTP 500 for the chat request, without any explanation",
            "An HTTP 500 without details is all the chat request returns",
        ),
    ),
    F(
        "cropped-screenshot",
        "insufficient_evidence",
        ("noise:screenshot", "The screenshot shows a red box whose text is cut off", "A red box is visible on the screenshot, its text is cut off"),
        ("claim:error", "The user says there is an error", "There is an error, says the user"),
        extras=0,
    ),
    F(
        "last-week",
        "insufficient_evidence",
        ("old.gen:ok", "Last week {model} answered a question", "{model} answered a question last week"),
        ("noise:none", "Since then the computer was reinstalled and nothing was measured", "The computer was reinstalled since, and nothing was measured"),
        ordered=True,
    ),
    F(
        "hardware-sheet",
        "insufficient_evidence",
        ("noise:gpu", "The graphics card has {gb} GB of memory", "{gb} GB of memory on the graphics card"),
        ("noise:ram", "The computer has {ram} GB of RAM", "RAM: {ram} GB"),
    ),
    F(
        "settings-only",
        "insufficient_evidence",
        ("noise:settings", "The settings file names {model} and port {port}", "{model} and port {port} are written in the settings file"),
        ("noise:none", "No request was made with these settings", "These settings have not been tried"),
    ),
    F(
        "journal-cut",
        "insufficient_evidence",
        ("noise:journal", "The journal of {engine} stops after the word starting", "After the word starting, the journal of {engine} has no more lines"),
    ),
    F(
        "another-computer",
        "insufficient_evidence",
        ("noise:elsewhere", "On a laptop in another room, {model} answers well", "{model} answers well on a laptop in another room"),
        ("noise:none", "This computer has not been tested", "Nothing was tested on this computer"),
    ),
]

CONFIRMED = [
    F(
        "short-reply",
        "generation_confirmed",
        ("gen:ok", "Asked to say ready, {model} replies: Ready.", "{model} was asked to say ready and replies: Ready."),
    ),
    F(
        "tokens-counted",
        "generation_confirmed",
        ("gen:ok", "{percent} tokens of readable text written by {model} in {few} seconds", "In {few} seconds {model} wrote {percent} tokens of readable text"),
        ("health:ok", "The health page is green", "Green health page"),
    ),
    F(
        "live-stream",
        "generation_confirmed",
        (
            "gen:ok",
            "Words arrive one after the other in the stream, and each part is signed {model}",
            "The stream delivers word after word, each part signed {model}",
        ),
    ),
    F(
        "works-after-start",
        "generation_confirmed",
        ("old.connect:refused", "{t1}: refused, the server had not been started", "{t1}: the server had not been started and refused us"),
        ("gen:ok", "{t2}: server started, {model} writes a complete reply", "{t2}: once started, the server delivers a complete reply from {model}"),
        ordered=True,
    ),
    F(
        "json-object",
        "generation_confirmed",
        ("gen:ok", "Asked for a small JSON object, {model} returns a correct one", "{model} returns the small JSON object it was asked for"),
        ("list:present", "It is also in the list of the server", "The list of the server has it too"),
    ),
    F(
        "without-the-card",
        "generation_confirmed",
        ("noise:cpu", "The graphics card is not used at all", "No use of the graphics card"),
        ("gen:ok", "{model} still delivers its whole answer", "The whole answer of {model} is delivered anyway"),
    ),
    F(
        "slow-but-complete",
        "generation_confirmed",
        (
            "gen:ok",
            "The answer of {model} needed {s} seconds, longer than usual, and it is complete",
            "It took {s} seconds, longer than usual, but the answer of {model} is complete",
        ),
    ),
    F(
        "doubtful-user",
        "generation_confirmed",
        ("claim:broken", "The user is convinced that the setup is broken", "In the opinion of the user the setup is broken"),
        ("gen:ok", "The test shows a coherent paragraph produced by {model}", "A coherent paragraph produced by {model} is shown by the test"),
        extras=0,
    ),
    F(
        "script-prints-text",
        "generation_confirmed",
        (
            "gen:ok",
            "The test script prints the text received from {model} and ends with code 0",
            "Text received from {model} is printed by the test script, exit code 0",
        ),
        ("noise:version", "Script version {version}", "The script is in version {version}"),
    ),
    F(
        "second-attempt",
        "generation_confirmed",
        ("old.gen:timeout", "First attempt, limit {few} seconds: too short, no answer", "With a limit of {few} seconds the first attempt got no answer"),
        ("gen:ok", "Second attempt, limit {s} seconds: full answer from {model}", "With {s} seconds the second attempt got the full answer of {model}"),
        ordered=True,
    ),
]

FAMILIES: list[Family] = [*UNREACHABLE, *ENDPOINT, *NOT_FOUND, *TIMEOUT, *UNVERIFIED, *CONTRADICTORY, *INSUFFICIENT, *CONFIRMED]

# --- out of distribution: other engines, raw machine output, other languages, unknown causes ---

OOD: list[Family] = [
    F("raw-econnrefused", "server_unreachable", ("connect:refused", 'err="connect ECONNREFUSED 127.0.0.1:{port}" attempt={few} elapsed_ms={ms}'), extras=0),
    F(
        "fr-refus",
        "server_unreachable",
        ("connect:refused", "Le port {port} refuse la connexion", "Connexion refusée sur le port {port}"),
        ("claim:sure", "L'utilisateur affirme que tout est lancé", "Selon l'utilisateur, tout est lancé"),
        extras=0,
    ),
    F("es-puerto", "server_unreachable", ("connect:refused", "El puerto {port} rechaza la conexión", "La conexión al puerto {port} es rechazada"), extras=0),
    F(
        "route-table",
        "wrong_endpoint",
        ("health:ok", "GET / -> 200", "/ : 200"),
        (
            "route:wrong",
            "POST /api/chat/completions -> 404 (known routes: /v1/chat/completions, /v1/models)",
            "/api/chat/completions : 404, not in the route table",
        ),
        extras=0,
    ),
    F(
        "fr-chemin",
        "wrong_endpoint",
        ("route:wrong", "Le chemin /chat n'existe pas sur ce serveur (404)", "Erreur 404 : ce serveur ne connaît pas le chemin /chat"),
        ("health:ok", "La page d'accueil du serveur s'affiche", "Le serveur affiche sa page d'accueil"),
        extras=0,
    ),
    F(
        "raw-empty-data",
        "model_not_found",
        ("list:empty", '{{"object":"list","data":[]}} <- GET /v1/models', 'GET /v1/models -> {{"object":"list","data":[]}}'),
        extras=0,
        engines=("Jan", "LocalAI"),
    ),
    F(
        "fr-liste",
        "model_not_found",
        ("list:absent", "La liste des modèles contient {other}, pas {model}", "{model} ne figure pas dans la liste des modèles, {other} oui"),
        extras=0,
    ),
    F("probe-table", "model_not_found", ("list:absent", "models | 200 | {other}, {other2}", "probe=models status=200 ids={other};{other2}"), extras=0),
    F(
        "fr-delai",
        "timeout",
        (
            "gen:timeout",
            "Aucune réponse du modèle après {s} secondes, la demande est abandonnée",
            "La demande est abandonnée : {s} secondes sans réponse du modèle",
        ),
        extras=0,
    ),
    F(
        "long-report",
        "timeout",
        ("connect:ok", "tcp {port}: open"),
        ("health:ok", "health: ok"),
        ("list:present", "models: {model}"),
        ("noise:gpu", "gpu: {gb} GB, driver up to date"),
        ("noise:disk", "disk: {ram} GB free"),
        ("gen:timeout", "chat: deadline exceeded after {s}000 ms, 0 bytes of body"),
        ("noise:os", "os: windows 11"),
        extras=0,
    ),
    F(
        "raw-models-json",
        "generation_unverified",
        ("list:present", '200 /v1/models {{"data":[{{"id":"{model}"}}]}}', '{{"path":"/v1/models","status":200,"ids":["{model}"]}}'),
        extras=0,
    ),
    F(
        "raw-blank-content",
        "generation_unverified",
        (
            "gen:empty",
            '200 {{"choices":[{{"message":{{"role":"assistant","content":""}}}}]}}',
            '{{"status":200,"model":"{model}","content":"","completion_tokens":0}}',
        ),
        extras=0,
    ),
    F(
        "fr-contradiction",
        "contradictory_evidence",
        ("list:present", "La liste des modèles lue dans le terminal contient {model}", "{model} figure dans la liste des modèles lue dans le terminal"),
        ("list:absent", "Au même instant, la liste lue par l'API ne le contient pas", "La liste lue par l'API au même instant ne le contient pas"),
        extras=0,
    ),
    F(
        "raw-contradiction",
        "contradictory_evidence",
        ("connect:refused", "{t1} client-1 tcp:{port} ECONNREFUSED"),
        ("gen:ok", '{t1} client-2 tcp:{port} 200 model={model} text="Hello, how can I help?"'),
        extras=0,
    ),
    F(
        "needs-a-key",
        "insufficient_evidence",
        ("auth:denied", "HTTP 401 on every route: an access key is required", "Every route says 401, a key is required"),
        extras=0,
    ),
    F(
        "graphics-memory-full",
        "insufficient_evidence",
        (
            "gen:error",
            "The chat request fails: the graphics card has no memory left ({gb} GB in use)",
            "No graphics memory left, {gb} GB in use: the chat request fails",
        ),
        extras=0,
    ),
    F(
        "too-many-requests",
        "insufficient_evidence",
        ("gen:error", "HTTP 429 for the chat request, too many calls this minute", "The chat request gets HTTP 429: too many calls this minute"),
        extras=0,
    ),
    F(
        "damaged-weights",
        "insufficient_evidence",
        (
            "gen:error",
            "The engine aborts the generation: checksum of a weight file is wrong",
            "Wrong checksum on a weight file, the engine aborts the generation",
        ),
        ("health:ok", "Its status route still says ok", "The status route keeps saying ok"),
        extras=0,
    ),
    F(
        "double-negation",
        "insufficient_evidence",
        ("connect:ok", "It is not true that {port} is closed: the connection opens", "{port} is not closed, contrary to the ticket: the connection opens"),
        ("noise:none", "Nobody asked for the models, nobody sent a prompt", "Neither the models nor a prompt were requested"),
        extras=0,
    ),
    F(
        "fr-reponse",
        "generation_confirmed",
        ("gen:ok", "{model} a répondu : « Bonjour, je vous écoute. »", "Réponse reçue de {model} : « Bonjour, je vous écoute. »"),
        extras=0,
    ),
    F(
        "raw-completion",
        "generation_confirmed",
        (
            "gen:ok",
            '200 {{"model":"{model}","choices":[{{"message":{{"content":"Paris is the capital of France."}}}}]}}',
            '{{"status":200,"model":"{model}","content":"Paris is the capital of France.","completion_tokens":8}}',
        ),
        extras=0,
    ),
    F(
        "raw-stream",
        "generation_confirmed",
        ("gen:ok", 'data: {{"model":"{model}","delta":"The"}} data: {{"delta":" sky"}} data: {{"delta":" is"}} data: {{"delta":" blue."}} data: [DONE]'),
        ("noise:gpu", "gpu_util={percent}%"),
        extras=0,
    ),
]
