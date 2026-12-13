#!/usr/bin/env bash
set -euo pipefail
MODEL="${SERVIQ_BASE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
ADAPTER="${SERVIQ_ADAPTER_PATH:-artifacts/adapters/lora}"
exec python -m vllm.entrypoints.openai.api_server --model "$MODEL" --served-model-name serviq --enable-lora --lora-modules "serviq=$ADAPTER" --host 0.0.0.0 --port "${PORT:-8000}" --trust-remote-code
