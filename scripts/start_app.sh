#!/usr/bin/env bash
# Запускает Gradio-приложение. Аргументы передаются дальше, например: bash scripts/start_app.sh --share
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME:-/workspace/hf}

/workspace/venvs/app/bin/python scripts/run_app.py "$@"
