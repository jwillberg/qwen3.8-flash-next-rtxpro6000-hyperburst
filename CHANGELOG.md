# Changelog

## v1.1.0 — 2026-12-19

- Reuses the tokens of the conversation so far: an agent turn tokenizes only its new part. Time to first token on a
  120k-token cached history 0.47 s → 0.21 s; tokens unchanged. `SGLANG_PREFIX_TOKENIZE=0` turns it off.
  See [results](docs/results.md#agent-turns-reusing-the-conversation-s-tokens-v1-1-0).
- Image tag is the release version (`qwen3.8-flash-next-hyperburst:v1.1.0`).

## v1.0.0 — 2026-12-15

First release: Hyperburst `31d982ca5` (`normal` edition) on the pennyroyal base image, with API key, fixed model name,
per-request thinking level (default `medium`), 131,072-token thinking budget, 524,288-token context, memory fraction
0.93, prefill in 4,096-token chunks (8,192 per batch), 8 requests at once and a working `/v1/responses` for text-only
requests.
