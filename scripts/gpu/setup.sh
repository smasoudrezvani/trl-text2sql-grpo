#!/usr/bin/env bash
# Prepare a fresh vast.ai GPU machine (Linux, NVIDIA, CUDA driver >= 13.0) in ~15 minutes.
# Run from the repo root on the machine:   bash scripts/gpu/setup.sh          (full)
#                                          bash scripts/gpu/setup.sh --smoke  (GPU step 1: no
#   8.9 GB train.zip; the 3 smoke databases come with our private data repo)
# Needs: the repo (from the git bundle) and .env.gpu (HF_TOKEN only) in the repo root.
# See docs/gpu_runbook.md. Nothing here prints the token.
set -euo pipefail
cd "$(dirname "$0")/../.."
SMOKE=0
if [ "${1:-}" = "--smoke" ]; then SMOKE=1; fi
T0=$(date +%s)
log() { echo "[setup $(( $(date +%s) - T0 ))s] $*"; }

log "1/8 GPU and driver"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
CUDA_VER=$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | awk '{print $3}')
log "driver supports CUDA ${CUDA_VER}"
if ! awk -v v="$CUDA_VER" 'BEGIN { split(v, a, "."); exit !(a[1] > 13 || (a[1] == 13 && a[2] >= 0)) }'; then
  echo "driver CUDA ${CUDA_VER} < 13.0: torch 2.14 wheels need CUDA 13. Pick another host."
  exit 1
fi
df -h . | tail -1

log "2/8 uv + locked packages (incl. vLLM)"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/0.11.26/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv sync --locked --group gpu

log "3/8 Hugging Face token (from .env.gpu)"
[ -f .env.gpu ] || { echo "missing .env.gpu (make it on the laptop: scripts/make_gpu_env.py)"; exit 1; }
set -a; . ./.env.gpu; set +a
uv run python -c "from huggingface_hub import whoami; import os; print('HF user:', whoami(token=os.environ['HF_TOKEN'])['name'])"

log "4/8 our private data (datasets, schema cache, mini-dev questions, checksums)"
uv run python scripts/hf_sync.py pull-data

log "5/8 mini-dev databases (official zip, verified against laptop checksums)"
uv run python scripts/download_minidev.py

if [ "$SMOKE" = 1 ]; then
  log "6/8 smoke mode: databases come from the data repo; measuring train.zip speed (60 s)"
  ls -la data/dbs/train/
  curl -L -s --max-time 60 -o /dev/null -w 'train.zip download speed: %{speed_download} bytes/s\n' \
    https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip || true
else
  log "6/8 BIRD train.zip (8.9 GB, official link) + the 61 databases we use"
  mkdir -p data/raw
  # 16 parallel connections + resume: one connection to BIRD's server can be slow (2026-12-02:
  # 2.8 MB/s from Turkiye, then dropped); curl -s also hid the error.
  command -v aria2c >/dev/null 2>&1 || apt-get install -y -qq aria2
  aria2c -x 16 -s 16 -c --console-log-level=warn --summary-interval=60 \
    -d data/raw -o train.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip
  EXPECTED=$(uv run python -c "import json; print(json.load(open('data/checksums.json'))['train_zip_bytes'])")
  ACTUAL=$(stat -c %s data/raw/train.zip)
  [ "$EXPECTED" = "$ACTUAL" ] || { echo "train.zip size $ACTUAL != $EXPECTED"; exit 1; }
  uv run python scripts/extract_dbs.py --splits grpo val
fi

log "7/8 model weights (7.7 GB)"
uv run python -c "from huggingface_hub import snapshot_download; print(snapshot_download('mistralai/Ministral-3-3B-Instruct-2512-BF16'))"
log "7b/8 text-only model (Ministral3ForCausalLM) -> models/ministral3-3b-text"
uv run python scripts/make_text_model.py

log "8/8 checks"
uv run pytest -q
uv run python -c "import torch, vllm; assert torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', torch.version.cuda, '| vllm', vllm.__version__, '|', torch.cuda.get_device_name(0))"
df -h . | tail -1
log "READY"
