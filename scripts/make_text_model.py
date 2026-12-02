"""Extract Ministral 3's TEXT model (Ministral3ForCausalLM) from the text + vision checkpoint.

Why (GPU step 1, 2026-12-02): with the text+vision class, TRL's GRPO weight sync sends the
vision-tower weights to vLLM, which only builds the text model -> "no module or parameter named
'vision_tower'"; and vLLM wants an image processor for merged adapters. A text-only checkpoint
uses the standard, well-tested causal-LM path in transformers, PEFT, TRL and vLLM (vLLM 0.34
maps Ministral3ForCausalLM to MistralForCausalLM). The vision tower was never used anyway.

Checks that the text-only model gives the same next-token logits as the full model on a real
prompt before saving. The tokenizer saved with it is our fixed one (fix_mistral_regex=True).

Usage:
    uv run python scripts/make_text_model.py        # real model -> models/ministral3-3b-text
    # laptop check with the tiny test model:
    uv run python scripts/make_text_model.py --out models/tiny-text \
        --source trl-internal-testing/tiny-Mistral3ForConditionalGeneration \
        --tokenizer trl-internal-testing/tiny-Mistral3ForConditionalGeneration
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

from text2sql_grpo.datasets import DATASETS, read_rows
from text2sql_grpo.prompt import MODEL_ID, load_tokenizer
from text2sql_grpo.records import ROOT

logger = logging.getLogger("make_text_model")


def main() -> None:
    """Extract, verify and save the text model."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=MODEL_ID)
    p.add_argument("--out", type=Path, default=Path("models/ministral3-3b-text"))
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--tokenizer", default=MODEL_ID)
    args = p.parse_args()
    dtype = getattr(torch, args.dtype)
    out = ROOT / args.out

    full = AutoModelForImageTextToText.from_pretrained(args.source, dtype=dtype).eval()
    text_cfg = full.config.text_config
    text_cfg.architectures = ["Ministral3ForCausalLM"]
    text = AutoModelForCausalLM.from_config(text_cfg, dtype=dtype).eval()
    missing, unexpected = text.model.load_state_dict(
        full.model.language_model.state_dict(), strict=True
    )
    assert not missing and not unexpected, (missing, unexpected)
    text.lm_head.load_state_dict(full.lm_head.state_dict(), strict=True)
    logger.info("text model: %.2fB parameters", sum(t.numel() for t in text.parameters()) / 1e9)

    tok = load_tokenizer(args.tokenizer)
    row = next(read_rows(DATASETS / "test.jsonl"))
    enc = tok.apply_chat_template(
        row["prompt"], add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    ids = enc["input_ids"][:, -512:]  # last 512 tokens: enough for a check, cheap on CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        a = full.to(device)(input_ids=ids.to(device)).logits[0, -1].float().cpu()
        full.to("cpu")
        b = text.to(device)(input_ids=ids.to(device)).logits[0, -1].float().cpu()
        text.to("cpu")
    diff = (a - b).abs().max().item()
    same_top = bool(a.argmax() == b.argmax())
    logger.info("check: max |logit diff| = %.2e, same next token: %s", diff, same_top)
    if (
        diff > 0.25 or not same_top
    ):  # bf16 logits carry ~0.1 of rounding; wrong weights give far more
        raise SystemExit("text-only model differs from the full model: NOT saved")

    out.mkdir(parents=True, exist_ok=True)
    text.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "extracted_from.json").write_text(
        json.dumps({"source": args.source, "max_logit_diff": diff, "dtype": args.dtype}, indent=1),
        encoding="utf-8",
    )
    logger.info("saved -> %s", out)


if __name__ == "__main__":
    main()
