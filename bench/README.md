# Benchmark scripts

## replay.py

Sends recorded chat requests (OpenAI format, with their tools) to the server exactly as an
application sent them, streams the replies and checks them:

- `finish_reason` is `stop` or `tool_calls`, not `length`;
- the reply has an answer or at least one tool call;
- each tool call names an offered tool and its arguments are a JSON object with the tool's
  required parameters.

It also measures the time to the first token (the prefill of a long prompt) and the decode speed.

```bash
HB_API_KEY=... python3 bench/replay.py --url http://127.0.0.1:8001 --parallel 4 \
  --out results.jsonl requests/*.json
```

Each request file is JSON with `messages` and, optionally, `tools`. Record them from your own
application: our numbers come from the requests our agent system sent, which contain our private
code and are therefore not in this repository. Standard library only; Python 3.10 or newer.

`--parallel N` sends N at once, `--repeat N` sends every file N times, so several samples of the
same request show how often a reply fails rather than whether one did.

## How the coding benchmark in results.md works

Five coding tasks taken from a real run of our agent system: each asks the model to write one
function or class of a Python project. Each answer is put into a copy of the project at the place
it belongs, and then the project's linter and its 464 tests run. A task counts as passed when
every test passes. The same five tasks ran on every configuration, one at a time and four at
once, several times each, all at temperature 1.0.
