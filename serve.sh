#!/usr/bin/env bash
# Image entrypoint: start Hyperburst's own launcher (serve-fast.sh) as a network service.
#
# serve-fast.sh binds 127.0.0.1, serves the model as "flash-next", has no API key and sets the
# reasoning effort to medium. SGLang takes the last value of a repeated flag, so the flags below,
# appended after the launcher's own, make it a drop-in OpenAI-compatible server:
#   - listen on 0.0.0.0:HB_PORT (default 8001) inside the container; publish it with `docker run -p`;
#   - serve under HB_SERVED_MODEL_NAME (default qwen3.8-flash-next);
#   - require HB_API_KEY when it is set;
#   - think at HB_REASONING_EFFORT (default medium) unless the request names its own level
#     (`reasoning_effort` or `chat_template_kwargs.reasoning_effort`), which wins; the image
#     patches SGLang for that (Dockerfile step 5). Empty: the chat template's own default, xhigh;
#   - end the thinking after HB_MAX_THINK_TOKENS tokens (default 131072; 0 turns the limit off):
#     SGLang's strict thinking masks every token but </think> once the budget is spent, and the
#     model goes on with its answer.
# Extra arguments to `docker run IMAGE ...` are passed on to SGLang after these.
set -euo pipefail

profile="${HB_PROFILE:-wa}"
effort="${HB_REASONING_EFFORT-medium}"
case "$effort" in
  "") template_kwargs='{"enable_thinking":true,"preserve_thinking":true}' ;;
  xhigh|medium|low) template_kwargs="{\"enable_thinking\":true,\"preserve_thinking\":true,\"reasoning_effort\":\"$effort\"}" ;;
  *) echo "HB_REASONING_EFFORT must be empty, xhigh, medium or low (the model's chat template knows no other)" >&2; exit 2 ;;
esac

args=(
  --host 0.0.0.0 --port "${HB_PORT:-8001}"
  --served-model-name "${HB_SERVED_MODEL_NAME:-qwen3.8-flash-next}"
  --default-chat-template-kwargs "$template_kwargs"
  --max-prefill-tokens "${HB_MAX_PREFILL_TOKENS:-8192}"
)
if [ -n "${HB_API_KEY:-}" ]; then
  args+=(--api-key "$HB_API_KEY")
fi
think_budget="${HB_MAX_THINK_TOKENS:-131072}"
if ! [[ "$think_budget" =~ ^[0-9]+$ ]]; then
  echo "HB_MAX_THINK_TOKENS must be a whole number of tokens (0 turns the limit off)" >&2; exit 2
fi
if [ "$think_budget" -gt 0 ]; then
  export SGLANG_MAX_THINK_TOKENS="$think_budget"
  args+=(--enable-strict-thinking)
fi

exec bash /opt/hyperburst/serve-fast.sh "$profile" "${args[@]}" "$@"
