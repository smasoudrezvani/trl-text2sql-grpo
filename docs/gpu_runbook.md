# GPU runbook (vast.ai)

Every paid step: estimate first, Masoud's OK, ledger line in PROGRESS.md afterwards.
Destroy the machine as soon as no job is running (a stopped machine still bills for disk).

## Once, on the laptop

```bash
uv run python scripts/hf_sync.py checksums    # data/checksums.json (mini-dev + dev sha256, train.zip size)
uv run python scripts/hf_sync.py push-data    # private HF dataset repo <user>/text2sql-grpo-data
uv run python scripts/hf_sync.py push-dbs     # dev.zip's 11 databases (train + mini-dev dbs are there since 2026-12-13)
uv run python scripts/make_gpu_env.py         # .env.gpu = HF_TOKEN only (never copy .env!)
```

## Each machine

1. **Pick an offer** (vast.ai console or `vastai search offers`):
   RTX 6000 Ada or RTX A6000, 48 GB (fallback L40S), 1 GPU, verified, reliability >= 0.98,
   **driver CUDA >= 13.0** (torch 2.14 wheels use CUDA 13), upload >= 100 Mbps, disk >= 120 GB,
   on-demand (interruptible only for the long GRPO run, after the resume test passed).
   Image: any recent Ubuntu + NVIDIA image with Python 3 and SSH (uv installs Python 3.12).
2. **Copy the code and the token file** (from the repo root on the laptop):
   ```bash
   git bundle create ../trl-text2sql-grpo.bundle --all
   scp -P <port> ../trl-text2sql-grpo.bundle .env.gpu root@<host>:~/
   ssh -p <port> root@<host>
   apt-get update -qq && apt-get install -y -qq git tmux curl   # if the image lacks them
   git clone ~/trl-text2sql-grpo.bundle trl-text2sql-grpo
   cd trl-text2sql-grpo && git checkout feat/scaffold && mv ~/.env.gpu .
   ```
3. **Set up** (~15 min): `bash scripts/gpu/setup.sh` -> ends with `READY`. All databases come
   from the private data repo and are verified (scripts/verify_dbs.py); BIRD's server is not used.
   Run long jobs inside `tmux` so an SSH drop does not kill them.
4. **Run the step** (commands per step in ROADMAP.md / PROGRESS.md), e.g.
   ```bash
   set -a; . ./.env.gpu; set +a
   uv run python scripts/evaluate.py --run base_test --dataset data/datasets/test.jsonl --backend vllm
   uv run python scripts/hf_sync.py push-results
   ```
   Training runs push their run folder to a private repo at every save (push_to_hub,
   hub_strategy=checkpoint): set a dated `run.output_dir` and `training.hub_model_id` first.
5. **Before destroying**: `uv run python scripts/hf_sync.py push-results`, and check the run repo
   on huggingface.co has the newest checkpoint, `rollouts.jsonl` and `manifest.json`.
6. **Destroy** the machine. Laptop: `uv run python scripts/hf_sync.py pull-results`, then
   inspect with show_case / show_flips / show_rollouts. Ledger line in PROGRESS.md.

## Resume on a new machine

```bash
uv run python scripts/hf_sync.py pull-run --repo <run-repo> --dir experiments/<run>
# rename experiments/<run>/last-checkpoint to checkpoint-<N> (N from its trainer_state.json)
uv run python scripts/train_grpo.py --config configs/grpo_from_sft.yaml --resume
```

## To check in GPU step 1 (could not be tested on the laptop)

- the real 3B model loads and generates; vLLM backend of evaluate.py (adapter merge path);
- GRPO with vLLM colocate on one card: memory, seconds per step;
- push_to_hub uploads rollouts.jsonl + manifest.json with the checkpoint;
- answers hitting the 512-token limit (> 5% -> raise it).
