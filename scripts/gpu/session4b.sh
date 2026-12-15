#!/usr/bin/env bash
# GPU SESSION 4b = finish session 4 after the host restarted mid-training (2026-12-14).
# Session 4 got this far: S1 pulls OK; S2 dev evaluations all crashed on dev:701, whose gold query
# never finishes (fixed: such questions are now 'unscorable' and count as wrong, like BIRD's
# script); S3 GRPO-from-SFT reached step 232 of 400 when the machine restarted, with
# checkpoints 25..225 on disk. Decision 2026-12-14: no more training (final-run rule), evaluate
# what we have.
#   bash scripts/gpu/session4b.sh [TAG] 2>&1 | tee session4b.log
# Stages:
#   B0_backup      checkpoints + logs of the interrupted run -> private runs repo (before anything)
#   S2_*_dev       BIRD dev for base / SFT / GRPO-from-base (the stages that crashed)
#   S4_val_<step>  every GRPO-from-SFT checkpoint on val200 -> best checkpoint
#   S5_*           best checkpoint on mini-dev 2026 and BIRD dev
set -uo pipefail
cd "$(dirname "$0")/../.."
set -a; . ./.env.gpu; set +a
[ -f models/ministral3-3b-text/config.json ] || { echo "text model missing: run setup.sh first"; exit 1; }
uv run python scripts/verify_dbs.py || { echo "databases not verified: run setup.sh first"; exit 1; }
TAG=${1:-2026-12-14}
RUN=experiments/${TAG}-grpo-sft
SFT=experiments/2026-12-02-sft
GRPO_BASE=experiments/2026-12-13-grpo-base
LOGS=logs/session4-${TAG}
[ -d "$RUN/checkpoint-25" ] || { echo "no checkpoints in $RUN"; exit 1; }
mkdir -p "$LOGS" results/summary
MEM=$LOGS/gpu_mem_4b.csv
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
upload() {  # upload WHAT (logs | run): never fatal
  WHAT=$1 LOGS="$LOGS" RUN="$RUN" uv run python - <<'EOF' || echo "WARNING: upload failed"
import os
from pathlib import Path
from huggingface_hub import HfApi, whoami
tok = os.environ["HF_TOKEN"]
rid = f"{whoami(token=tok)['name']}/text2sql-grpo-runs"
api = HfApi(token=tok)
if not api.model_info(rid).private:
    raise SystemExit(f"{rid} is not private: refusing to upload")
logs = os.environ["LOGS"]
api.upload_folder(folder_path=logs, path_in_repo=logs, repo_id=rid)
for f in ("session4.log", "session4b.log"):
    if Path(f).is_file():
        api.upload_file(path_or_fileobj=f, path_in_repo=f"{logs}/{f}", repo_id=rid)
if os.environ["WHAT"] == "run":
    run = os.environ["RUN"]
    api.upload_folder(folder_path=run, path_in_repo=run, repo_id=rid, ignore_patterns=["*_merged/*"])
print("uploaded", os.environ["WHAT"])
EOF
}
push() {
  uv run python scripts/hf_sync.py push-results || echo "WARNING: push-results failed"
  upload logs
}
EVAL="uv run python scripts/evaluate.py --backend vllm"
DEV=data/datasets/dev.jsonl

stage B0_backup upload run

# ---- BIRD dev for the three models we already have (crashed in session 4) ------------------
stage S2_base_dev $EVAL --run base_dev --dataset "$DEV"; push
if [ -f "$SFT/final/adapter_config.json" ]; then
  stage S2_sft_dev $EVAL --run sft_dev --dataset "$DEV" --adapter "$SFT/final"; push
  rm -rf "$SFT/final_merged"
fi
if [ -f "$GRPO_BASE/last-checkpoint/adapter_config.json" ]; then
  stage S2_grpo_base_dev $EVAL --run grpo_base_dev --dataset "$DEV" \
    --adapter "$GRPO_BASE/last-checkpoint"; push
  rm -rf "$GRPO_BASE/last-checkpoint_merged"
fi

# ---- GRPO from SFT: checkpoints on val200, best on test + dev ------------------------------
for CKPT in $(ls -d "$RUN"/checkpoint-* 2>/dev/null | grep -v _merged | sort -t- -k2 -n); do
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

TAG="$TAG" LOGS="$LOGS" BEST="$BEST" uv run python - <<'EOF'
import json, os
from pathlib import Path
logs = Path(os.environ["LOGS"])
rows = [line.split("\t") for line in (logs / "stages.tsv").read_text().splitlines()]
report = {"tag": os.environ["TAG"], "temperature": "1.0", "best_checkpoint": os.environ["BEST"],
          "note": "GRPO-from-SFT stopped at step 232/400 (host restart); evaluated checkpoints 25..225",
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
echo "SESSION 4b FINISHED: check the exit codes above; everything is pushed -> destroy the machine"
