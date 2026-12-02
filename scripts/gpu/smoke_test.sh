#!/usr/bin/env bash
# GPU STEP 1: smoke test of the real pipeline on the real model. Run inside tmux, after
#   bash scripts/gpu/setup.sh --smoke
# Stages (each timed, with peak GPU memory):
#   A base model, vLLM, 50 test questions  -> vLLM backend, speed, answers cut at 512 tokens
#   B SFT 5 steps (16 sequences each)      -> memory, seconds per step, adapter + Hub upload
#   C SFT adapter, vLLM, 20 test questions -> adapter merge path
#   D GRPO 10 steps (vLLM colocate)        -> memory, seconds per step, rollouts, Hub upload
#   E GRPO resume 10 -> 12                 -> resume on the GPU
# Report: results/summary/smoke_report.json (pushed with the results).
set -uo pipefail
cd "$(dirname "$0")/../.."
set -a; . ./.env.gpu; set +a
mkdir -p logs results/summary
MEM=logs/gpu_mem.csv
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -l 2 > "$MEM" &
MEMPID=$!
trap 'kill $MEMPID 2>/dev/null' EXIT
REPORT=logs/stages.tsv
: > "$REPORT"

stage() {  # stage NAME COMMAND...
  local name=$1; shift
  local start_line; start_line=$(wc -l < "$MEM")
  local t0; t0=$(date +%s)
  echo "===== [$name] $* ====="
  "$@" 2>&1 | tee "logs/$name.log"
  local rc=${PIPESTATUS[0]}
  local secs=$(( $(date +%s) - t0 ))
  local peak; peak=$(tail -n +"$((start_line + 1))" "$MEM" | cut -d, -f1 | sort -n | tail -1)
  printf '%s\t%s\t%s\t%s\n' "$name" "$rc" "$secs" "${peak:-0}" >> "$REPORT"
  echo "===== [$name] exit $rc, ${secs}s, peak GPU memory ${peak:-?} MiB ====="
  return "$rc"
}

if [ "${1:-}" != "--skip-base" ]; then  # --skip-base: re-run B-E only (A already done)
  stage A_base_eval uv run python scripts/evaluate.py --run smoke_base_test50 \
    --dataset data/datasets/test.jsonl --limit 50 --backend vllm || true
fi
# A2: the same 50 questions with the TEXT-ONLY model (must give the same answers as A)
stage A2_text_eval uv run python scripts/evaluate.py --run smoke_base_text_test50   --dataset data/datasets/test.jsonl --limit 50 --backend vllm || true
uv run python - <<'EOF' | tee logs/A2_compare.txt
from text2sql_grpo.records import RESULTS_RAW, read_eval_run
a = read_eval_run(RESULTS_RAW / "smoke_base_test50.jsonl")
b = read_eval_run(RESULTS_RAW / "smoke_base_text_test50.jsonl")
keys = a.keys() & b.keys()
same = sum(a[k].raw_output == b[k].raw_output for k in keys)
same_score = sum(a[k].bird == b[k].bird for k in keys)
print(f"A vs A2 (full vs text-only model): {len(keys)} questions, identical answers {same}, "
      f"same verdict {same_score}; accuracy {sum(a[k].bird for k in keys)} vs {sum(b[k].bird for k in keys)}")
EOF
stage B_sft uv run python scripts/train_sft.py --config configs/smoke_sft.yaml || true
stage C_sft_eval uv run python scripts/evaluate.py --run smoke_sft_test20 \
  --dataset data/datasets/test.jsonl --limit 20 --backend vllm \
  --adapter experiments/smoke-sft/final || true
stage D_grpo uv run python scripts/train_grpo.py --config configs/smoke_grpo.yaml || true
stage E_grpo_resume uv run python scripts/train_grpo.py --config configs/smoke_grpo.yaml \
  --resume --max-steps 12 || true

uv run python - <<'EOF'
import json
from pathlib import Path

rows = [line.split("\t") for line in Path("logs/stages.tsv").read_text().splitlines()]
stages = {n: {"exit": int(rc), "seconds": int(s), "peak_gpu_mib": int(p or 0)} for n, rc, s, p in rows}
total = int(open("logs/gpu_mem.csv").readline().split(",")[1])
for run in ("smoke-sft", "smoke-grpo"):
    hist = Path(f"experiments/{run}/manifest.json")
    if hist.exists():
        stages[run + "_manifest"] = json.loads(hist.read_text()).get("train_metrics")
report = {"gpu_total_mib": total, "stages": stages}
Path("results/summary/smoke_report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
EOF
uv run python scripts/hf_sync.py push-results
echo "SMOKE TEST FINISHED: check the exit codes above, then push-results is done -> destroy the machine"
