#!/usr/bin/env bash
# Запускает Qwen2.5-VL в vLLM в фоне и ждёт готовности. Запускать раньше приложения: vLLM резервирует память первым.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME:-/workspace/hf}
mkdir -p logs

nohup /workspace/venvs/vllm/bin/vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --port 8000 \
  --gpu-memory-utilization 0.45 \
  --max-model-len 8192 \
  > logs/vllm.log 2>&1 &

echo "vLLM запускается, лог: logs/vllm.log"
until curl -s localhost:8000/v1/models > /dev/null; do sleep 5; done
echo "vLLM готов"
