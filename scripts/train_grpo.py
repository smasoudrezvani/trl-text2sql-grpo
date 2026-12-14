"""GRPO on the GRPO half with the execution reward (PHASE 1 DESIGN items 3 + 5).

Continues training the SFT LoRA adapter (decision 9-1, option A). The reward runs each
completion's SQL on the question's database and logs groups to
experiments/<run>/rollouts.jsonl for scripts/show_rollouts.py. ``--resume`` continues from the
newest checkpoint and drops rollout groups sampled after it, so nothing is duplicated.

Usage:
    uv run python scripts/train_grpo.py --config configs/grpo_from_sft.yaml
    uv run python scripts/train_grpo.py --config configs/grpo_from_sft.yaml --resume
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

from text2sql_grpo.datasets import db_path, filter_by_prompt_tokens, read_rows
from text2sql_grpo.prompt import MODEL_ID, load_tokenizer
from text2sql_grpo.records import ROOT
from text2sql_grpo.reward import ExecutionReward
from text2sql_grpo.rollout_log import RolloutLogger
from text2sql_grpo.training import (
    TimeLimit,
    finish_manifest,
    last_checkpoint,
    load_config,
    load_model,
    lora_config,
    write_manifest,
)

logger = logging.getLogger("train_grpo")

COLUMNS = ("prompt", "gold_sql", "db_id", "qid", "split")


def main() -> None:
    """Train."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--resume", action="store_true", help="continue from the newest checkpoint")
    p.add_argument("--output-dir", help="override run.output_dir (dated run folders)")
    p.add_argument("--hub-model-id", help="override training.hub_model_id (dated Hub repos)")
    p.add_argument("--max-steps", type=int, help="override training.max_steps (resume test)")
    p.add_argument("--temperature", type=float, help="override training.temperature (measured)")
    p.add_argument("--max-hours", type=float, help="override run.max_hours (time cap)")
    p.add_argument(
        "--sft-adapter", help="override model.sft_adapter (where the SFT run was pulled)"
    )
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.output_dir:
        cfg["run"]["output_dir"] = args.output_dir
    if args.hub_model_id:
        cfg["training"]["hub_model_id"] = args.hub_model_id
    if args.max_steps is not None:
        cfg["training"]["max_steps"] = args.max_steps
    if args.temperature is not None:
        cfg["training"]["temperature"] = args.temperature
    if args.max_hours is not None:
        cfg["run"]["max_hours"] = args.max_hours
    if args.sft_adapter:
        cfg["model"]["sft_adapter"] = args.sft_adapter
    run = cfg["run"]["name"]
    out_dir = ROOT / cfg["run"]["output_dir"]
    tok = load_tokenizer(cfg["model"].get("tokenizer", MODEL_ID))
    rows = list(read_rows(ROOT / cfg["data"]["train"]))[: cfg["data"].get("limit")]
    max_prompt = cfg["data"].get("max_prompt_tokens")
    if max_prompt:
        before = len(rows)
        rows = filter_by_prompt_tokens(rows, tok, int(max_prompt))
        logger.info("prompts <= %s tokens: kept %d of %d questions", max_prompt, len(rows), before)
    train = Dataset.from_list([{k: r[k] for k in COLUMNS} for r in rows])

    db_paths = {r["db_id"]: db_path(r["db_id"], r["split"]) for r in rows}
    missing = sorted(d for d, path in db_paths.items() if not path.is_file())
    if missing:
        raise SystemExit(f"missing databases (run scripts/extract_dbs.py): {missing}")

    resume = last_checkpoint(out_dir) if args.resume else None
    logs = cfg.get("rollout_log", {})
    rollout_logger = RolloutLogger(
        out_dir / "rollouts.jsonl",
        run,
        int(cfg["training"]["num_generations"]),
        first_steps=int(logs.get("first_steps", 20)),
        every=int(logs.get("every", 10)),
    )
    if resume:
        step = int(resume.name.split("-")[-1])
        logger.info(
            "resume: dropped %d rollout groups sampled after step %d",
            rollout_logger.truncate_from(step),
            step,
        )
    rcfg = cfg.get("reward", {})
    reward = ExecutionReward(
        db_paths,
        timeout_s=float(rcfg.get("timeout_s", 5.0)),
        workers=int(rcfg.get("workers", 8)),
        rollout_logger=rollout_logger,
    )

    model = load_model(cfg["model"]["id"], cfg["model"].get("dtype", "bfloat16"))
    sft_adapter = cfg["model"].get("sft_adapter")
    peft_config = None
    if sft_adapter:
        from peft import LoraConfig, PeftModel

        # Same LoRA dropout as the GRPO-from-base run (0.0), not the SFT run's saved 0.05, so
        # the two GRPO runs differ only in their starting point.
        adapter_cfg = LoraConfig.from_pretrained(str(ROOT / sft_adapter))
        adapter_cfg.lora_dropout = float(cfg["lora"]["dropout"])
        model = PeftModel.from_pretrained(
            model, str(ROOT / sft_adapter), is_trainable=True, config=adapter_cfg
        )
    else:
        peft_config = lora_config(cfg["lora"])

    grpo_args = GRPOConfig(output_dir=str(out_dir), **cfg["training"])
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward],
        args=grpo_args,
        train_dataset=train,
        processing_class=tok,
        peft_config=peft_config,
    )
    max_hours = cfg["run"].get("max_hours")
    if max_hours:
        trainer.add_callback(TimeLimit(float(max_hours)))
    write_manifest(out_dir, cfg, stage="grpo", n_train=len(train), resumed_from=str(resume))
    logger.info("GRPO on %d rows -> %s (resume from %s)", len(train), out_dir, resume)
    result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    trainer.save_model(str(out_dir / "final"))
    finish_manifest(out_dir, train_metrics=result.metrics)
    trainer.end()
    logger.info("done: %s", result.metrics)


if __name__ == "__main__":
    main()
