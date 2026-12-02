"""Decision 9-3: which GRPO sampling temperature gives more useful groups?

Samples G answers for N GRPO questions (fixed seed) at each temperature, scores them with the
same reward as training, and reports the useful-group share (groups that mix rewards), mean
reward and status shares. Groups are saved in the rollout format, so they can be inspected:
    uv run python scripts/show_rollouts.py --run groups_<run>_T0.8 --step 0 --prompt 3

Writes results/summary/groups_<run>.json and experiments/groups_<run>_T<t>/rollouts.jsonl.

Usage:
    uv run python scripts/measure_groups.py --run sft --adapter experiments/<date>-sft/final \
        --n-questions 100 --g 8 --temps 0.8 1.0 --backend vllm
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

from text2sql_grpo.datasets import DATASETS, db_path, read_rows
from text2sql_grpo.generation import generate
from text2sql_grpo.groups import group_stats
from text2sql_grpo.prompt import MODEL_ID
from text2sql_grpo.records import EXPERIMENTS, ROOT, RolloutGroup, RolloutSample, write_jsonl
from text2sql_grpo.reward import ExecutionReward

logger = logging.getLogger("measure_groups")


def main() -> None:
    """Sample, score, summarise."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="name, e.g. 'sft'")
    p.add_argument("--dataset", type=Path, default=DATASETS / "grpo.jsonl")
    p.add_argument("--model", default="models/ministral3-3b-text")
    p.add_argument("--tokenizer", default=MODEL_ID)
    p.add_argument("--adapter")
    p.add_argument("--backend", choices=("hf", "vllm"), default="vllm")
    p.add_argument("--n-questions", type=int, default=100)
    p.add_argument("--g", type=int, default=8, help="samples per question (GRPO group size)")
    p.add_argument("--temps", type=float, nargs="+", default=[0.8, 1.0])
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rows = list(read_rows(args.dataset))
    rows = random.Random(args.seed).sample(rows, min(args.n_questions, len(rows)))
    reward = ExecutionReward({r["db_id"]: db_path(r["db_id"], r["split"]) for r in rows})
    summary: dict = {
        "run": args.run,
        "adapter": args.adapter,
        "n_questions": len(rows),
        "g": args.g,
        "seed": args.seed,
        "temperatures": {},
    }
    for temp in args.temps:
        answers = generate(
            args.backend,
            args.model,
            args.adapter,
            rows,
            tok_id=args.tokenizer,
            n=args.g,
            temperature=temp,
            max_new=args.max_new_tokens,
            dtype=args.dtype,
            seed=args.seed,
        )
        groups = []
        cut = 0
        for i, (row, ans) in enumerate(zip(rows, answers, strict=True)):
            texts = [t for t, _ in ans]
            cut += sum(c for _, c in ans)
            details = reward.details(
                texts, [row["gold_sql"]] * len(texts), [row["db_id"]] * len(texts)
            )
            samples = [
                RolloutSample(t, d.pred_sql, d.status, d.error, d.reward)
                for t, d in zip(texts, details, strict=True)
            ]
            name = f"groups_{args.run}_T{temp:g}"
            groups.append(RolloutGroup(name, 0, i, row["qid"], row["db_id"], row["split"], samples))
        out = EXPERIMENTS / f"groups_{args.run}_T{temp:g}" / "rollouts.jsonl"
        out.unlink(missing_ok=True)
        write_jsonl(out, groups)
        stats = group_stats(groups, cut_off=cut)
        summary["temperatures"][f"{temp:g}"] = stats
        logger.info("T=%g: %s", temp, json.dumps(stats))
    best = max(summary["temperatures"].items(), key=lambda kv: kv[1]["useful_group_share"])
    summary["best_temperature_by_useful_groups"] = best[0]
    path = ROOT / "results/summary" / f"groups_{args.run}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    logger.info("best temperature by useful groups: %s -> %s", best[0], path)


if __name__ == "__main__":
    main()
