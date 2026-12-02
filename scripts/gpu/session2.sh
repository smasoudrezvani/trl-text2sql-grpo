#!/usr/bin/env bash
# GPU SESSION 2 = Phase 3 steps 2 + 3, on one machine. Run inside tmux.
#   bash scripts/gpu/session2.sh [TAG]   (TAG defaults to today's date, e.g. 2026-12-03)
# Needs: the text model (models/ministral3-3b-text) and the mini-dev databases. The stages that
# need the TRAIN databases (val + GRPO questions) WAIT until scripts/extract_dbs.py has written
# data/dbs/train/.complete, so the BIRD download can run in parallel in another tmux window.
# Stages (each timed, with peak GPU memory):
#   S2_base_test    base model, all 500 test questions          -> results row 1
#   S3_sft          full LoRA SFT on the SFT half (dated run folder + private Hub repo)
#   S3_sft_test     SFT model, all 500 test questions           -> results row 2
#   (wait for the train databases)
#   S2_base_val200  base model, 200 validation questions
#   S3_sft_val200   SFT model, 200 validation questions
#   S3_temps        decision 9-3: 100 GRPO questions x 8 samples at T=0.8 and T=1.0
# If SFT fails, the SFT stages after it are skipped. At the end: report + push everything.
set -uo pipefail
cd "$(dirname "$0")/../.."
set -a; . ./.env.gpu; set +a
if [ ! -f models/ministral3-3b-text/config.json ]; then
  echo "models/ministral3-3b-text is missing: finish setup.sh (stage 7b) first"; exit 1
fi
TAG=${1:-$(date +%F)}
SFT_DIR=experiments/${TAG}-sft
LOGS=logs/session2-${TAG}
mkdir -p "$LOGS" results/summary
MEM=$LOGS/gpu_mem.csv
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -l 2 > "$MEM" &
MEMPID=$!
trap 'kill $MEMPID 2>/dev/null' EXIT
touch "$LOGS/stages.tsv"

stage() {  # stage NAME COMMAND...
  local name=$1; shift
  local start_line; start_line=$(wc -l < "$MEM")
  local t0; t0=$(date +%s)
  echo "===== [$name] $* ====="
  "$@" 2>&1 | tee "$LOGS/$name.log"
  local rc=${PIPESTATUS[0]}
  local secs=$(( $(date +%s) - t0 ))
  local peak; peak=$(tail -n +"$((start_line + 1))" "$MEM" | cut -d, -f1 | sort -n | tail -1)
  printf '%s\t%s\t%s\t%s\n' "$name" "$rc" "$secs" "${peak:-0}" >> "$LOGS/stages.tsv"
  echo "===== [$name] exit $rc, ${secs}s, peak GPU memory ${peak:-?} MiB ====="
  return "$rc"
}

wait_for_dbs() {
  local t0; t0=$(date +%s)
  until [ -f data/dbs/train/.complete ]; do
    echo "waiting for the train databases (data/dbs/train/.complete) ... $(( $(date +%s) - t0 ))s"
    sleep 60
  done
  echo "train databases ready after waiting $(( $(date +%s) - t0 ))s"
}

EVAL="uv run python scripts/evaluate.py --backend vllm"
SFT_OK=0
stage S2_base_test $EVAL --run base_test --dataset data/datasets/test.jsonl
if stage S3_sft uv run python scripts/train_sft.py --config configs/sft.yaml \
     --output-dir "$SFT_DIR" --hub-model-id "text2sql-grpo-sft-${TAG}"; then
  SFT_OK=1
  stage S3_sft_test $EVAL --run sft_test --dataset data/datasets/test.jsonl \
    --adapter "$SFT_DIR/final"
else
  echo "SFT FAILED: skipping the SFT evaluations and the temperature measurement"
fi
wait_for_dbs
stage S2_base_val200 $EVAL --run base_val200 --dataset data/datasets/val200.jsonl
if [ "$SFT_OK" = 1 ]; then
  stage S3_sft_val200 $EVAL --run sft_val200 --dataset data/datasets/val200.jsonl \
    --adapter "$SFT_DIR/final"
  stage S3_temps uv run python scripts/measure_groups.py --run sft --adapter "$SFT_DIR/final" \
    --n-questions 100 --g 8 --temps 0.8 1.0 --backend vllm
fi

TAG="$TAG" LOGS="$LOGS" uv run python - <<'EOF'
import json, os
from pathlib import Path

logs = Path(os.environ["LOGS"])
rows = [line.split("\t") for line in (logs / "stages.tsv").read_text().splitlines()]
report = {
    "tag": os.environ["TAG"],
    "stages": {n: {"exit": int(rc), "seconds": int(s), "peak_gpu_mib": int(p or 0)} for n, rc, s, p in rows},
}
for run in ("base_test", "base_val200", "sft_test", "sft_val200"):
    f = Path(f"results/summary/{run}.json")
    if f.exists():
        s = json.loads(f.read_text())
        report[run] = {k: s.get(k) for k in ("n", "ex_bird", "ex_bird_ci95", "ex_strict", "status_counts", "truncated_this_call")}
g = Path("results/summary/groups_sft.json")
if g.exists():
    report["temperatures"] = json.loads(g.read_text())["temperatures"]
Path(f"results/summary/session2_{os.environ['TAG']}.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
EOF

uv run python scripts/hf_sync.py push-results
LOGS="$LOGS" uv run python - <<'EOF'
import os
from huggingface_hub import HfApi, whoami

tok = os.environ["HF_TOKEN"]
rid = f"{whoami(token=tok)['name']}/text2sql-grpo-runs"
api = HfApi(token=tok)
api.upload_folder(folder_path=os.environ["LOGS"], path_in_repo=os.environ["LOGS"], repo_id=rid)
api.upload_folder(folder_path="experiments", path_in_repo="experiments", repo_id=rid,
                  allow_patterns=["groups_*/rollouts.jsonl", "*-sft/manifest.json"])
print("logs, measured groups and the SFT manifest pushed ->", rid)
EOF
echo "SESSION 2 FINISHED: check the exit codes above; everything is pushed -> destroy the machine"
