"""LoRA SFT on the SFT half (PHASE 1 DESIGN item 5): learn to answer with the gold SQL.

Loss on the answer only (prompt + completion dataset). Saves checkpoints; ``--resume``
continues from the newest one. The final adapter goes to <output_dir>/final.

Usage:
    uv run python scripts/train_sft.py --config configs/sft.yaml
    uv run python scripts/train_sft.py --config configs/sft.yaml --resume
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from text2sql_grpo.datasets import read_rows
from text2sql_grpo.prompt import MODEL_ID, load_tokenizer
from text2sql_grpo.records import ROOT
from text2sql_grpo.training import (
    finish_manifest,
    last_checkpoint,
    load_config,
    load_model,
    lora_config,
    write_manifest,
)

logger = logging.getLogger("train_sft")


def main() -> None:
    """Train."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--resume", action="store_true", help="continue from the newest checkpoint")
    p.add_argument("--output-dir", help="override run.output_dir (dated run folders)")
    p.add_argument("--hub-model-id", help="override training.hub_model_id (dated Hub repos)")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.output_dir:
        cfg["run"]["output_dir"] = args.output_dir
    if args.hub_model_id:
        cfg["training"]["hub_model_id"] = args.hub_model_id
    out_dir = ROOT / cfg["run"]["output_dir"]
    rows = list(read_rows(ROOT / cfg["data"]["train"]))[: cfg["data"].get("limit")]
    train = Dataset.from_list(
        [{"prompt": r["prompt"], "completion": r["completion"]} for r in rows]
    )
    tok = load_tokenizer(cfg["model"].get("tokenizer", MODEL_ID))
    model = load_model(cfg["model"]["id"], cfg["model"].get("dtype", "bfloat16"))
    sft_args = SFTConfig(output_dir=str(out_dir), **cfg["training"])
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train,
        processing_class=tok,
        peft_config=lora_config(cfg["lora"]),
    )
    resume = last_checkpoint(out_dir) if args.resume else None
    write_manifest(out_dir, cfg, stage="sft", n_train=len(train), resumed_from=str(resume))
    logger.info("SFT on %d rows -> %s (resume from %s)", len(train), out_dir, resume)
    result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    trainer.save_model(str(out_dir / "final"))
    finish_manifest(out_dir, train_metrics=result.metrics)
    trainer.end()
    logger.info("done: %s", result.metrics)


if __name__ == "__main__":
    main()
