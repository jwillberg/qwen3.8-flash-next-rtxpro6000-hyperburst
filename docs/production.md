# Running it in production

How we run it: two RTX PRO 6000 cards, one server each, behind a LiteLLM proxy that spreads
requests over both and serves an agent system, chat users and other tools. What we learned on
the way applies to any setup.

## What a proxy or a monitor can rely on

| Need | What the server gives |
|---|---|
| Liveness | `GET /health` returns 200 once the server can answer. It needs no API key. |
| Load and drain | `GET /metrics` (Prometheus text): `sglang:num_running_reqs` and `sglang:num_queue_reqs`. Wait for both to reach 0 before you stop a server. |
| Smoke test | One short chat request with thinking off (`"chat_template_kwargs": {"enable_thinking": false}`), and one tool call; both are in [install.md](install.md#6-check-that-it-works). |
| Model name | `HB_SERVED_MODEL_NAME`, the same on every server, so the proxy can treat them as one model. |
| OpenAI compatibility | `/v1/chat/completions` with streaming, tools (`qwen3_coder` parser), `reasoning_content`, `usage.reasoning_tokens`. |

Measured through the proxy on both GPUs: 16 recorded agent requests at once (8 per server,
14k–201k tokens of context, tool calls) all succeeded in 55 s, 1,034 tokens per second together,
every tool call valid. See [results.md](results.md).

## Replacing a running server

We replaced two pennyroyal servers with this image without changing a client:

1. Keep the **port, model name and API key** of the old server, so the proxy needs no change.
2. Run the new containers as a **separate Compose project** (`docker compose -p <name>`). A
   project that shares the old one's service names would recreate, which means remove, the old
   containers. Kept stopped, they are the rollback.
3. One GPU at a time: take it out of the proxy's pool, wait for its requests to drain
   (`/metrics`), stop the old container, start the new one, wait for `/health`, run the smoke
   test, put it back in the pool. The other GPU serves meanwhile.
4. Copy a warm `/cache` folder from a test run of the same image, so the switch takes a minute
   instead of a cold compile.

Rollback is the same steps the other way: stop the new container, start the old one.

## Retrying failed answers

A request picks its own thinking level, so one server can serve a ladder:

1. First try at `medium`, the default: fast, and good enough for most calls.
2. If the answer fails its checks (tests, linter, an empty answer, `finish_reason=length`),
   retry at `xhigh` with the failure in the prompt.
3. If that fails too, send it to a larger model.

Retries need no second server or container. What a retry can fix depends on what the model can
see: in our tests most failed answers failed on a fact the prompt did not give (the type of one
field), and no level and no larger model could guess it. Give the retry the error output and the
missing context, not only "try again".

## Things that went wrong

- **Out of memory under load.** Upstream's memory fraction (0.96), and 0.94, crashed the server on
  long prompts; 0.93 held. A crash takes down every open request. See
  [settings.md](settings.md#memory).
- **Other processes on the GPU.** A process that allocates GPU memory next to the server (another
  service, a job that runs while the GPU is idle) takes the working memory a long prefill needs.
  Keep the GPU to the server, or lower `WA_MEM_FRACTION` by what the other process needs.
- **A rebuilt image starts cold** even with a full cache (about 16 minutes): plan for it.
- **Zombie processes** without `--init`; the compose file sets `init: true`.
