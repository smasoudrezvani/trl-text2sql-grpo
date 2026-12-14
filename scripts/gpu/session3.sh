#!/usr/bin/env bash
# GPU SESSION 3 = GRPO FROM THE BASE MODEL (decision 2026-12-10) + the BIRD dev evaluations.
# Run inside tmux AFTER the full setup has printed READY:
#   bash scripts/gpu/setup.sh 2>&1 | tee setup.log      # then check: tail -1 setup.log == READY
#   bash scripts/gpu/session3.sh [TAG] 2>&1 | tee session3.log
# Stages (each timed, with peak GPU memory):
#   S3_dev_dbs     dev.zip databases == our mini-dev copies (sha256)      [stops if not]
#   S3_base_dev    base model on BIRD dev (1,534 q)                        -> table row
#   S3_sft_dev     SFT model (pulled from the Hub) on BIRD dev             -> table row
#   S4_temps_base  base model: 100 GRPO q x 8 at T=0.8 / 1.0 -> GRPO temperature (more useful groups)
#   S4_grpo_base   GRPO from base, new LoRA, time-capped (configs/grpo_from_base.yaml: max_hours)
#   S5_val_<step>  every checkpoint on val200 -> best checkpoint (highest BIRD-rule accuracy)
#   S6_grpo_dev / S6_grpo_test   best checkpoint on BIRD dev and mini-dev 2026 -> table rows
# Merged copies of adapters (7 GB each) are deleted after use to keep the disk free.
set -uo pipefail
cd "$(dirname "$0")/../.."
set -a; . ./.env.gpu; set +a
[ -f models/ministral3-3b-text/config.json ] || { echo "text model missing: run setup.sh first"; exit 1; }
[ -f data/dbs/train/.complete ] || { echo "train databases missing: run setup.sh first"; exit 1; }
TAG=${1:-$(date +%F)}
RUN=experiments/${TAG}-grpo-base
SFT=experiments/2026-12-02-sft
LOGS=logs/session3-${TAG}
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
EVAL="uv run python scripts/evaluate.py --backend vllm"

# SKIP_DEV=1: skip every BIRD dev stage (2026-12-13: 5 of dev.zip's 11 databases differ from the
# mini-dev copies, so dev needs its own databases; done in a later session).
SKIP_DEV=${SKIP_DEV:-0}
if [ "$SKIP_DEV" != 1 ]; then
  # (historical) check_dev_dbs.py was replaced 2026-12-14 by dev's own databases; see session4.sh
  echo "session 3 is historical: run dev evaluations with session4.sh"; exit 1
  stage S3_base_dev $EVAL --run base_dev --dataset data/datasets/dev.jsonl
  if stage S3_pull_sft uv run python scripts/hf_sync.py pull-run --repo text2sql-grpo-sft-2026-12-02 --dir "$SFT"; then
    stage S3_sft_dev $EVAL --run sft_dev --dataset data/datasets/dev.jsonl --adapter "$SFT/final"
    rm -rf "$SFT/final_merged"
  fi
else
  echo "SKIP_DEV=1: skipping the BIRD dev stages"
fi

# TEMP=<t> skips the measurement (2026-12-13: already measured, T=1.0)
if [ -z "${TEMP:-}" ]; then
  stage S4_temps_base uv run python scripts/measure_groups.py --run base --n-questions 100 --g 8 \
    --temps 0.8 1.0 --backend vllm
  TEMP=$(uv run python -c "import json; print(json.load(open('results/summary/groups_base.json'))['best_temperature_by_useful_groups'])" 2>/dev/null || echo 1.0)
fi
echo "GRPO temperature (more useful groups on the base model): $TEMP"

stage S4_grpo_base uv run python scripts/train_grpo.py --config configs/grpo_from_base.yaml \
  --output-dir "$RUN" --hub-model-id "text2sql-grpo-grpo-base-${TAG}" --temperature "$TEMP"

for CKPT in $(ls -d "$RUN"/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
  STEP=${CKPT##*-}
  stage "S5_val_${STEP}" $EVAL --run "grpo_base_s${STEP}_val200" --dataset data/datasets/val200.jsonl \
    --adapter "$CKPT"
  rm -rf "${CKPT}_merged"
done
BEST=$(RUN="$RUN" uv run python - <<'EOF'
import json, os, re
from pathlib import Path
scores = {}
for f in Path("results/summary").glob("grpo_base_s*_val200.json"):
    step = int(re.search(r"_s(\d+)_", f.name).group(1))
    scores[step] = json.loads(f.read_text())["ex_bird"]
best = max(sorted(scores), key=lambda s: scores[s]) if scores else None  # ties -> earliest step
Path("results/summary/grpo_base_checkpoints.json").write_text(json.dumps({"val200_ex_bird": scores, "best_step": best}, indent=1))
print(f"{os.environ['RUN']}/checkpoint-{best}" if best is not None else "")
EOF
)
echo "best checkpoint on val200: ${BEST:-none}"
if [ -n "$BEST" ]; then
  if [ "$SKIP_DEV" != 1 ]; then
    stage S6_grpo_dev $EVAL --run grpo_base_dev --dataset data/datasets/dev.jsonl --adapter "$BEST"
  fi
  stage S6_grpo_test $EVAL --run grpo_base_test --dataset data/datasets/test.jsonl --adapter "$BEST"
fi

TAG="$TAG" LOGS="$LOGS" TEMP="$TEMP" BEST="$BEST" uv run python - <<'EOF'
import json, os
from pathlib import Path
logs = Path(os.environ["LOGS"])
rows = [line.split("\t") for line in (logs / "stages.tsv").read_text().splitlines()]
report = {"tag": os.environ["TAG"], "temperature": os.environ["TEMP"], "best_checkpoint": os.environ["BEST"],
          "stages": {n: {"exit": int(rc), "seconds": int(s), "peak_gpu_mib": int(p or 0)} for n, rc, s, p in rows}}
for run in ("base_dev", "sft_dev", "grpo_base_dev", "grpo_base_test"):
    f = Path(f"results/summary/{run}.json")
    if f.exists():
        s = json.loads(f.read_text())
        report[run] = {k: s.get(k) for k in ("n", "ex_bird", "ex_bird_ci95", "ex_strict", "status_counts", "truncated_this_call")}
for name in ("groups_base.json", "grpo_base_checkpoints.json"):
    f = Path("results/summary") / name
    if f.exists():
        report[name.removesuffix(".json")] = json.loads(f.read_text())
Path(f"results/summary/session3_{os.environ['TAG']}.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
EOF

uv run python scripts/hf_sync.py push-results
LOGS="$LOGS" RUN="$RUN" uv run python - <<'EOF'
import os
from huggingface_hub import HfApi, whoami
tok = os.environ["HF_TOKEN"]
rid = f"{whoami(token=tok)['name']}/text2sql-grpo-runs"
api = HfApi(token=tok)
api.upload_folder(folder_path=os.environ["LOGS"], path_in_repo=os.environ["LOGS"], repo_id=rid)
api.upload_folder(folder_path="experiments", path_in_repo="experiments", repo_id=rid,
                  allow_patterns=["groups_*/rollouts.jsonl", "*-grpo-base/rollouts.jsonl", "*-grpo-base/manifest.json"])
print("logs, groups, GRPO rollouts + manifest pushed ->", rid)
EOF
echo "SESSION 3 FINISHED: check the exit codes above; everything is pushed -> destroy the machine"
