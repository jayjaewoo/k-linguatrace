#!/usr/bin/env bash
# Kanana-1.5-8B-instruct 원본 가중치를 WSL HF 캐시로 받기만 한다(변환은 kanana_convert.sh, GPU 작업 뒤).
set -uo pipefail
SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="$SELF_DIR/kanana_download.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== $(date '+%H:%M:%S') download start"
"$HOME/kl_convert/.venv/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("kakaocorp/kanana-1.5-8b-instruct-2505", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*"])
print("done", p)
PY
echo "=== $(date '+%H:%M:%S') download exit=$?"
