"""Move data and results between the laptop, the GPU machine and PRIVATE Hugging Face repos.

Repos (private, owner = the HF_TOKEN's user):
* <user>/text2sql-grpo-data  (dataset): datasets, schema cache, mini-dev questions, checksums,
  and ALL databases: data/dbs/train (61 + .complete, uploaded from the GPU machine 2026-12-13),
  data/raw/minidev (11, same day), data/raw/bird_dev/dev_databases (11, push-dbs). Since then
  setup.sh needs no download from BIRD's server.
* <user>/text2sql-grpo-runs  (model):   results/raw + results/summary of evaluation runs
Training runs push themselves (transformers push_to_hub, hub_strategy="checkpoint"), one
private repo per run; ``pull-run`` fetches one back (to inspect it, or to resume on a new
machine).

The token is read from the environment (HF_TOKEN; on the GPU machine from .env.gpu) or from
.env on the laptop, and is never printed.

Usage:
    uv run python scripts/hf_sync.py checksums       # laptop: write data/checksums.json
    uv run python scripts/hf_sync.py push-data       # laptop, once
    uv run python scripts/hf_sync.py push-smoke      # laptop, once (GPU step 1 data)
    uv run python scripts/hf_sync.py push-dbs        # laptop, once: dev.zip's 11 databases
    uv run python scripts/hf_sync.py pull-data       # GPU machine
    uv run python scripts/hf_sync.py push-results    # GPU machine, after each evaluation
    uv run python scripts/hf_sync.py pull-results    # laptop
    uv run python scripts/hf_sync.py pull-run --repo <run-repo> --dir experiments/<run>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
DATA_REPO = "text2sql-grpo-data"
RUNS_REPO = "text2sql-grpo-runs"
DATA_FILES = (
    "data/datasets/sft.jsonl",
    "data/datasets/grpo.jsonl",
    "data/datasets/val.jsonl",
    "data/datasets/val200.jsonl",
    "data/datasets/test.jsonl",
    "data/datasets/dev.jsonl",
    "data/raw/bird_dev/dev.json",
    "data/raw/minidev/mini_dev_sqlite.jsonl",
    "data/raw/minidev/manifest.json",
    "data/checksums.json",
)
logger = logging.getLogger("hf_sync")


def token() -> str:
    """The Hugging Face token (environment first, then the laptop's .env)."""
    tok = os.environ.get("HF_TOKEN") or dotenv_values(ROOT / ".env").get("HF_TOKEN")
    if not tok:
        raise SystemExit("HF_TOKEN not set (environment or .env)")
    return tok


def repo_id(name: str, tok: str) -> str:
    """``<user>/<name>`` for the token's user."""
    from huggingface_hub import whoami

    return f"{whoami(token=tok)['name']}/{name}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checksums() -> None:
    """Laptop: sha256 of the mini-dev and dev databases (+ train.zip size), to verify downloads."""
    raw = ROOT / "data/raw"
    out = ROOT / "data/checksums.json"
    old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    mini = sorted((raw / "minidev/MINIDEV/dev_databases").glob("*/*.sqlite"))
    dev = sorted((raw / "bird_dev/dev_databases").glob("*/*.sqlite"))
    zip_path = raw / "train.zip"
    doc = {
        "minidev_sqlite": {p.relative_to(raw).as_posix(): _sha256(p) for p in mini},
        "dev_sqlite": {p.relative_to(raw).as_posix(): _sha256(p) for p in dev},
        "train_zip_bytes": (
            zip_path.stat().st_size if zip_path.exists() else old.get("train_zip_bytes")
        ),
    }
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8", newline="\n")
    logger.info("checksums: %d mini-dev + %d dev databases -> %s", len(mini), len(dev), out.name)


def push_data() -> None:
    """Laptop: upload datasets, schema cache, mini-dev questions and checksums (private)."""
    from huggingface_hub import HfApi

    tok = token()
    api = HfApi(token=tok)
    rid = repo_id(DATA_REPO, tok)
    api.create_repo(rid, repo_type="dataset", private=True, exist_ok=True)
    for rel in DATA_FILES:
        api.upload_file(
            path_or_fileobj=ROOT / rel, path_in_repo=rel, repo_id=rid, repo_type="dataset"
        )
        logger.info("uploaded %s", rel)
    api.upload_folder(
        folder_path=ROOT / "data/cache/schemas",
        path_in_repo="data/cache/schemas",
        repo_id=rid,
        repo_type="dataset",
    )
    logger.info("uploaded schema cache -> %s (private)", rid)


def push_smoke() -> None:
    """Laptop: upload the GPU step-1 smoke data (dataset + 3 small train databases)."""
    from huggingface_hub import HfApi

    tok = token()
    api = HfApi(token=tok)
    rid = repo_id(DATA_REPO, tok)
    rel = "data/datasets/smoke_grpo.jsonl"
    api.upload_file(path_or_fileobj=ROOT / rel, path_in_repo=rel, repo_id=rid, repo_type="dataset")
    for db in ("music_tracker", "mental_health_survey", "restaurant"):
        rel = f"data/dbs/train/{db}.sqlite"
        api.upload_file(
            path_or_fileobj=ROOT / rel, path_in_repo=rel, repo_id=rid, repo_type="dataset"
        )
    logger.info("smoke data pushed -> %s (private)", rid)


def push_dbs() -> None:
    """Laptop: upload dev.zip's 11 databases (+ database_description CSVs) to the data repo."""
    from huggingface_hub import HfApi

    tok = token()
    api = HfApi(token=tok)
    rid = repo_id(DATA_REPO, tok)
    if not api.repo_info(rid, repo_type="dataset").private:
        raise SystemExit(f"{rid} is not private: refusing to upload BIRD databases")
    rel = "data/raw/bird_dev/dev_databases"
    api.upload_folder(
        folder_path=ROOT / rel,
        path_in_repo=rel,
        repo_id=rid,
        repo_type="dataset",
        allow_patterns=["*.sqlite", "*.csv"],
    )
    logger.info("dev databases pushed -> %s (private)", rid)


def pull_data() -> None:
    """GPU machine: download everything push_data uploaded into the same paths."""
    from huggingface_hub import snapshot_download

    tok = token()
    # only data/*: the repo also holds its own .gitattributes, which must not overwrite ours
    snapshot_download(
        repo_id(DATA_REPO, tok),
        repo_type="dataset",
        local_dir=ROOT,
        token=tok,
        allow_patterns=["data/*"],
    )
    logger.info("data pulled into %s", ROOT)


def push_results() -> None:
    """GPU machine: upload results/raw and results/summary (private)."""
    from huggingface_hub import HfApi

    tok = token()
    api = HfApi(token=tok)
    rid = repo_id(RUNS_REPO, tok)
    api.create_repo(rid, private=True, exist_ok=True)
    api.upload_folder(
        folder_path=ROOT / "results",
        path_in_repo="results",
        repo_id=rid,
        allow_patterns=["raw/*.jsonl", "summary/*.json"],
    )
    logger.info("results pushed -> %s", rid)


def pull_results() -> None:
    """Laptop: download results/raw and results/summary."""
    from huggingface_hub import snapshot_download

    tok = token()
    snapshot_download(
        repo_id(RUNS_REPO, tok), local_dir=ROOT, token=tok, allow_patterns=["results/*"]
    )
    logger.info("results pulled")


def pull_run(name: str, out_dir: Path) -> None:
    """Download a training run repo (adapters, rollouts, manifest, last checkpoint).

    Args:
        name: Repo name (without the user).
        out_dir: Local run folder.
    """
    from huggingface_hub import snapshot_download

    tok = token()
    snapshot_download(repo_id(name, tok), local_dir=ROOT / out_dir, token=tok)
    logger.info("run %s pulled into %s", name, out_dir)


def main() -> None:
    """Dispatch the sub-command."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument(
        "command",
        choices=(
            "checksums",
            "push-data",
            "push-smoke",
            "push-dbs",
            "pull-data",
            "push-results",
            "pull-results",
            "pull-run",
        ),
    )
    p.add_argument("--repo", help="pull-run: run repo name")
    p.add_argument("--dir", type=Path, help="pull-run: local run folder")
    args = p.parse_args()
    if args.command == "pull-run":
        if not (args.repo and args.dir):
            raise SystemExit("pull-run needs --repo and --dir")
        pull_run(args.repo, args.dir)
        return
    {
        "checksums": write_checksums,
        "push-data": push_data,
        "push-smoke": push_smoke,
        "push-dbs": push_dbs,
        "pull-data": pull_data,
        "push-results": push_results,
        "pull-results": pull_results,
    }[args.command]()


if __name__ == "__main__":
    main()
