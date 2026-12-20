#!/usr/bin/env bash
# Однократная настройка инстанса vast.ai: два окружения, потому что vLLM и diffusers требуют разные версии torch.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m venv /workspace/venvs/vllm
/workspace/venvs/vllm/bin/pip install --upgrade pip vllm

python -m venv /workspace/venvs/app
/workspace/venvs/app/bin/pip install --upgrade pip
/workspace/venvs/app/bin/pip install -r requirements.txt
/workspace/venvs/app/bin/pip install -e .

echo "Готово. Дальше: bash scripts/start_vllm.sh, затем bash scripts/start_app.sh"
