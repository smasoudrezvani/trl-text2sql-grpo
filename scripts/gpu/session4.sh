#!/usr/bin/env bash
# GPU SESSION 4 = THE FINAL PAID RUN (decision 2026-12-14, option A):
#   BIRD dev for base / SFT / GRPO-from-base (on dev.zip's OWN databases), then GRPO FROM SFT
#   (configs/grpo_from_sft.yaml: same settings as GRPO-from-base, 3.5 h cap) and its evaluations.
# Run inside tmux AFTER the full setup has printed READY:
#   bash scripts/gpu/setup.sh 2>&1 | tee setup.log      # then check: tail -1 setup.log == READY
#   bash scripts/gpu/session4.sh [TAG] 2>&1 | tee session4.log
# Stages (each timed, with peak GPU memory; results are pushed to the Hub after EVERY
# evaluation, so a machine that dies mid-run loses at most one stage; we do not rerun):
#   S1_pull_sft / S1_pull_grpo_base   adapters from the private run repos
#   S2_base_dev / S2_sft_dev / S2_grpo_base_dev   BIRD dev (1,534 q)          -> table rows
#   S3_grpo_sft    GRPO from the SFT adapter, time-capped
#   S4_val_<step>  every checkpoint on val200 -> best checkpoint (highest BIRD-rule accuracy)
#   S5_grpo_sft_test / S5_grpo_sft_dev   best checkpoint on mini-dev 2026 and BIRD dev
# Merged copies of adapters (7 GB each) are deleted after use to keep the disk free.
set -uo pipefail
cd "$(dirname "$0")/../.."
set -a; . ./.env.gpu; set +a
[ -f models/ministral3-3b-text/config.json ] || { echo "text model missing: run setup.sh first"; exit 1; }
uv run python scripts/verify_dbs.py || { echo "databases not verified: run setup.sh first"; exit 1; }
TAG=${1:-$(date +%F)}
TEMP=1.0                                   # measured on the SFT model in session 2 (T=1.0 more useful groups)
RUN=experiments/${TAG}-grpo-sft
SFT=experiments/2026-12-02-sft             # SFT run repo text2sql-grpo-sft-2026-12-02
GRPO_BASE=experiments/2026-12-13-grpo-base # run repo text2sql-grpo-grpo-base-2026-12-13
LOGS=logs/session4-${TAG}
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
push() {  # results + logs + this run's rollouts/manifest -> private runs repo (never fatal)
  uv run python scripts/hf_sync.py push-results || echo "WARNING: push-results failed"
  LOGS="$LOGS" uv run python - <<'EOF' || echo "WARNING: log upload failed"
import os
from huggingface_hub import HfApi, whoami
tok = os.environ["HF_TOKEN"]
rid = f"{whoami(token=tok)['name']}/text2sql-grpo-runs"
api = HfApi(token=tok)
api.upload_folder(folder_path=os.environ["LOGS"], path_in_repo=os.environ["LOGS"], repo_id=rid)
api.upload_folder(folder_path="experiments", path_in_repo="experiments", repo_id=rid,
                  allow_patterns=["*-grpo-sft/rollouts.jsonl", "*-grpo-sft/manifest.json"])
EOF
}
EVAL="uv run python scripts/evaluate.py --backend vllm"
DEV=data/datasets/dev.jsonl

# ---- BIRD dev for the three models we already have ---------------------------------------
stage S1_pull_sft uv run python scripts/hf_sync.py pull-run --repo text2sql-grpo-sft-2026-12-02 --dir "$SFT"
stage S1_pull_grpo_base uv run python scripts/hf_sync.py pull-run \
  --repo text2sql-grpo-grpo-base-2026-12-13 --dir "$GRPO_BASE"
stage S2_base_dev $EVAL --run base_dev --dataset "$DEV"; push
if [ -f "$SFT/final/adapter_config.json" ]; then
  stage S2_sft_dev $EVAL --run sft_dev --dataset "$DEV" --adapter "$SFT/final"; push
  rm -rf "$SFT/final_merged"
fi
# the GRPO-from-base run's best checkpoint (step 296) is its last one -> 'last-checkpoint'
if [ -f "$GRPO_BASE/last-checkpoint/adapter_config.json" ]; then
  stage S2_grpo_base_dev $EVAL --run grpo_base_dev --dataset "$DEV" \
    --adapter "$GRPO_BASE/last-checkpoint"; push
  rm -rf "$GRPO_BASE/last-checkpoint_merged"
fi

# ---- GRPO from SFT -------------------------------------------------------------------------
if [ ! -f "$SFT/final/adapter_config.json" ]; then
  echo "STOP: SFT adapter missing, cannot train GRPO from SFT"; push; exit 1
fi
stage S3_grpo_sft uv run python scripts/train_grpo.py --config configs/grpo_from_sft.yaml \
  --output-dir "$RUN" --hub-model-id "text2sql-grpo-grpo-sft-${TAG}" --temperature "$TEMP" \
  --sft-adapter "$SFT/final"
push

for CKPT in $(ls -d "$RUN"/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
  STEP=${CKPT##*-}
  stage "S4_val_${STEP}" $EVAL --run "grpo_sft_s${STEP}_val200" --dataset data/datasets/val200.jsonl \
    --adapter "$CKPT"
  rm -rf "${CKPT}_merged"
done
BEST=$(RUN="$RUN" uv run python - <<'EOF'
import json, os, re
from pathlib import Path
scores = {}
for f in Path("results/summary").glob("grpo_sft_s*_val200.json"):
    step = int(re.search(r"_s(\d+)_", f.name).group(1))
    scores[step] = json.loads(f.read_text())["ex_bird"]
best = max(sorted(scores), key=lambda s: scores[s]) if scores else None  # ties -> earliest step
Path("results/summary/grpo_sft_checkpoints.json").write_text(json.dumps({"val200_ex_bird": scores, "best_step": best}, indent=1))
print(f"{os.environ['RUN']}/checkpoint-{best}" if best is not None else "")
EOF
)
echo "best checkpoint on val200: ${BEST:-none}"
push
if [ -n "$BEST" ]; then
  stage S5_grpo_sft_test $EVAL --run grpo_sft_test --dataset data/datasets/test.jsonl --adapter "$BEST"; push
  stage S5_grpo_sft_dev $EVAL --run grpo_sft_dev --dataset "$DEV" --adapter "$BEST"; push
  rm -rf "${BEST}_merged"
fi

TAG="$TAG" LOGS="$LOGS" TEMP="$TEMP" BEST="$BEST" uv run python - <<'EOF'
import json, os
from pathlib import Path
logs = Path(os.environ["LOGS"])
rows = [line.split("\t") for line in (logs / "stages.tsv").read_text().splitlines()]
report = {"tag": os.environ["TAG"], "temperature": os.environ["TEMP"], "best_checkpoint": os.environ["BEST"],
          "stages": {n: {"exit": int(rc), "seconds": int(s), "peak_gpu_mib": int(p or 0)} for n, rc, s, p in rows}}
for run in ("base_dev", "sft_dev", "grpo_base_dev", "grpo_sft_test", "grpo_sft_dev"):
    f = Path(f"results/summary/{run}.json")
    if f.exists():
        s = json.loads(f.read_text())
        report[run] = {k: s.get(k) for k in ("n", "ex_bird", "ex_bird_ci95", "ex_strict", "status_counts", "truncated_this_call")}
f = Path("results/summary/grpo_sft_checkpoints.json")
if f.exists():
    report["grpo_sft_checkpoints"] = json.loads(f.read_text())
Path(f"results/summary/session4_{os.environ['TAG']}.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
EOF
push
echo "SESSION 4 FINISHED: check the exit codes above; everything is pushed -> destroy the machine"
