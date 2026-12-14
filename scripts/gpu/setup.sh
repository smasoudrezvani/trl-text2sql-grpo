#!/usr/bin/env bash
# Prepare a fresh vast.ai GPU machine (Linux, NVIDIA, CUDA driver >= 13.0) in ~15 minutes.
# Run from the repo root on the machine:   bash scripts/gpu/setup.sh
# Needs: the repo (from the git bundle) and .env.gpu (HF_TOKEN only) in the repo root.
# See docs/gpu_runbook.md. Nothing here prints the token.
set -euo pipefail
cd "$(dirname "$0")/../.."
T0=$(date +%s)
log() { echo "[setup $(( $(date +%s) - T0 ))s] $*"; }

log "1/7 GPU and driver"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
CUDA_VER=$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | awk '{print $3}')
log "driver supports CUDA ${CUDA_VER}"
if ! awk -v v="$CUDA_VER" 'BEGIN { split(v, a, "."); exit !(a[1] > 13 || (a[1] == 13 && a[2] >= 0)) }'; then
  echo "driver CUDA ${CUDA_VER} < 13.0: torch 2.14 wheels need CUDA 13. Pick another host."
  exit 1
fi
df -h . | tail -1

log "2/7 uv + locked packages (incl. vLLM)"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/0.11.26/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv sync --locked --group gpu

log "3/7 Hugging Face token (from .env.gpu)"
[ -f .env.gpu ] || { echo "missing .env.gpu (make it on the laptop: scripts/make_gpu_env.py)"; exit 1; }
set -a; . ./.env.gpu; set +a
uv run python -c "from huggingface_hub import whoami; import os; print('HF user:', whoami(token=os.environ['HF_TOKEN'])['name'])"

log "4/7 our private data repo: datasets, schema cache and ALL databases (~12 GB, from the Hub)"
# Since 2026-12-14 nothing comes from BIRD's server (bird-bench.oss-cn-beijing.aliyuncs.com):
# it was unreachable from one host and slow from another. The data repo holds the 61 train,
# 11 mini-dev and 11 BIRD dev databases (scripts/hf_sync.py docstring).
uv run python scripts/hf_sync.py pull-data

log "5/7 verify databases (mini-dev + dev: sha256 vs the laptop's checksums; train: all present)"
uv run python scripts/verify_dbs.py

log "6/7 model weights (7.7 GB)"
uv run python -c "from huggingface_hub import snapshot_download; print(snapshot_download('mistralai/Ministral-3-3B-Instruct-2512-BF16'))"
log "6b/7 text-only model (Ministral3ForCausalLM) -> models/ministral3-3b-text"
uv run python scripts/make_text_model.py

log "7/7 checks"
uv run pytest -q
uv run python -c "import torch, vllm; assert torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', torch.version.cuda, '| vllm', vllm.__version__, '|', torch.cuda.get_device_name(0))"
df -h . | tail -1
log "READY"
