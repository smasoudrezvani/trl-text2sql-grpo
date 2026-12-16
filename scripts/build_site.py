"""Build the project web page (site/index.html) from the saved results.

Every number and both worked examples are computed here from results/raw/*_dev.jsonl, the dev
dataset and the BIRD dev databases, so the page cannot drift from the data. The design
(site/style.css) is the "research article" look chosen on 2026-12-16 (mock-up 5), dark by default
with a light/dark switch.

Usage:
    uv run python scripts/get_results.py      # if results/raw is empty
    uv run python scripts/build_site.py
"""

from __future__ import annotations

import html
import json
import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from text2sql_grpo.datasets import db_path  # noqa: E402
from text2sql_grpo.inspection import load_question  # noqa: E402
from text2sql_grpo.scorer import execute_sql  # noqa: E402
from text2sql_grpo.stats import (  # noqa: E402
    bootstrap_accuracy_ci,
    mcnemar_exact,
    paired_bootstrap_diff_ci,
    paired_counts,
)

logger = logging.getLogger(__name__)

SITE = ROOT / "site"
REPO = "https://github.com/smasoudrezvani/trl-text2sql-grpo"
DATA = "https://huggingface.co/datasets/smasoudrezvani/trl-text2sql-grpo-bird-dev-results"
BIRD = "https://bird-bench.github.io/"
TRL = "https://github.com/huggingface/trl"
ISSUE = "https://github.com/huggingface/trl/issues/9044"

# Runs in chart order, with the label shown on the page.
RUNS = [
    ("base_dev", "Base model"),
    ("grpo_base_dev", "GRPO only"),
    ("sft_dev", "SFT"),
    ("grpo_sft_dev", "SFT, then GRPO"),
]
GOOD_QID, BAD_QID = 717, 936  # the two worked examples (chosen 2026-12-16)
# Facts from the training runs, not from results/raw (see README "How it works" and "Cost").
N_SFT, N_GRPO, COST_USD = "2,412", "2,352", "11.61"

Record = dict[str, object]


def load(run: str) -> dict[int, Record]:
    """Per-question records of one run, keyed by qid."""
    with (ROOT / "results/raw" / f"{run}.jsonl").open(encoding="utf-8") as f:
        return {int(r["qid"]): r for r in map(json.loads, f)}


def pct(x: float) -> str:
    """0.546 -> '54.6'."""
    return f"{100 * x:.1f}"


KW = r"\b(SELECT|FROM|INNER JOIN|LEFT JOIN|JOIN|ON|WHERE|AND|OR|AS|GROUP BY|ORDER BY|LIMIT)\b"


def pretty_sql(sql: str) -> str:
    """One clause per line (the model writes one long line)."""
    s = re.sub(r"\s+", " ", sql).strip()
    s = re.sub(r" (FROM|INNER JOIN|LEFT JOIN|WHERE|GROUP BY|ORDER BY|LIMIT) ", r"\n\1 ", s)
    return re.sub(r" AND ", "\n  AND ", s)


def sql_html(sql: str) -> str:
    """Escaped SQL with keyword and string spans."""
    s = html.escape(pretty_sql(sql))
    s = re.sub(r"(&#x27;.*?&#x27;)", r'<span class="str">\1</span>', s)
    return re.sub(KW, r'<span class="kw">\1</span>', s)


def chart(results: list[tuple[str, float, float, float]]) -> str:
    """Horizontal bars with 95% CI whiskers; colours come from CSS classes (theme-aware)."""
    width, left, right, row = 680, 130, 64, 36
    plot = width - left - right
    height = row * len(results) + 36

    def x(v: float) -> float:
        return left + plot * v / 60

    out = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" width="100%" role="img" '
        'aria-label="Execution accuracy on BIRD dev for four models">'
    ]
    for t in (0, 20, 40, 60):
        out.append(
            f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="6" y2="{height - 24}"/>'
        )
        out.append(
            f'<text class="axis" x="{x(t):.1f}" y="{height - 8}" text-anchor="middle">{t}%</text>'
        )
    for i, (label, acc, lo, hi) in enumerate(results):
        y = 10 + i * row
        cls = "bar hi" if i == len(results) - 1 else "bar"
        out.append(
            f'<text class="lab" x="{left - 10}" y="{y + 15}" text-anchor="end">{label}</text>'
        )
        out.append(
            f'<rect class="{cls}" x="{left}" y="{y + 3}" width="{x(acc) - left:.1f}" height="17"/>'
        )
        out.append(
            f'<line class="ci" x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{y + 11.5}" y2="{y + 11.5}"/>'
        )
        for v in (lo, hi):
            out.append(
                f'<line class="ci" x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{y + 7}" y2="{y + 16}"/>'
            )
        out.append(f'<text class="val" x="{x(hi) + 6:.1f}" y="{y + 15.5}">{acc:.1f}%</text>')
    out.append("</svg>")
    return "".join(out)


def rows_table(rows: list[tuple[object, ...]], head: str) -> str:
    """Result rows as a small table."""
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows
    )
    head_html = f"<thead><tr><th>{html.escape(head)}</th></tr></thead>"
    return f'<table class="res">{head_html}<tbody>{body}</tbody></table>'


def schema_lines(qid: int, tables: list[str]) -> str:
    """Short schema summary (column names) of the tables an example uses, from the real prompt."""
    with (ROOT / "data/datasets/dev.jsonl").open(encoding="utf-8") as f:
        row = next(r for r in map(json.loads, f) if r["qid"] == qid)
    prompt = row["prompt"][-1]["content"]
    lines = []
    for t in tables:
        m = re.search(rf"CREATE TABLE {t}\s*\((.*?)\n\)", prompt, re.S)
        cols = [c.strip().split()[0] for c in m.group(1).split(",\n") if c.strip()] if m else []
        cols = [c for c in cols if c.lower() not in ("foreign", "primary", "constraint")]
        lines.append(f"{t}({', '.join(cols[:4])}{', ...' if len(cols) > 4 else ''})")
    return "\n".join(lines)


def main() -> None:
    """Compute everything and write site/index.html."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    runs = {run: load(run) for run, _ in RUNS}
    correct = {run: {q: bool(r["bird"]) for q, r in recs.items()} for run, recs in runs.items()}

    results = []
    for run, label in RUNS:
        vals = list(correct[run].values())
        lo, hi = bootstrap_accuracy_ci(vals)
        results.append((label, 100 * sum(vals) / len(vals), 100 * lo, 100 * hi))
    acc = {run: sum(v.values()) / len(v) for run, v in correct.items()}
    n_q = len(correct["sft_dev"])

    pc = paired_counts(correct["sft_dev"], correct["grpo_sft_dev"])
    p_val = mcnemar_exact(pc.only_a, pc.only_b)
    _, d_lo, d_hi = paired_bootstrap_diff_ci(correct["sft_dev"], correct["grpo_sft_dev"])
    gain = 100 * (acc["grpo_sft_dev"] - acc["sft_dev"])
    sft_gain = 100 * (acc["sft_dev"] - acc["base_dev"])

    final = runs["grpo_sft_dev"]
    errors = [r for r in final.values() if r["status"] == "error"]
    n_nocol = sum("no such column" in str(r["error"]) for r in errors)

    good, good_sft = final[GOOD_QID], runs["sft_dev"][GOOD_QID]
    bad = final[BAD_QID]
    assert good["bird"] and not good_sft["bird"] and bad["status"] == "error", "examples changed"
    gq, bq = load_question("dev", GOOD_QID), load_question("dev", BAD_QID)
    good_rows = execute_sql(db_path(gq.db_id, "dev"), str(good["pred_sql"])).rows or []
    bad_gold = execute_sql(db_path(bq.db_id, "dev"), bq.sql).rows or []

    template = (ROOT / "scripts/site_template.html").read_text(encoding="utf-8")
    page = template.format(
        title="Teaching a small model to write SQL with reinforcement learning",
        n_q=f"{n_q:,}",
        n_sft=N_SFT,
        n_grpo=N_GRPO,
        cost=COST_USD,
        repo=REPO,
        data=DATA,
        bird=BIRD,
        trl=TRL,
        issue=ISSUE,
        chart=chart(results),
        base=pct(acc["base_dev"]),
        sft=pct(acc["sft_dev"]),
        grpo_sft=pct(acc["grpo_sft_dev"]),
        sft_gain=f"{sft_gain:.1f}",
        gain=f"{gain:.1f}",
        lost=pc.only_a,
        gained=pc.only_b,
        p=f"{p_val:.3f}",
        d_lo=f"{100 * d_lo:+.1f}",
        d_hi=f"{100 * d_hi:+.1f}",
        g_q=html.escape(gq.question),
        g_hint=html.escape(gq.evidence),
        g_schema=html.escape(schema_lines(GOOD_QID, ["superhero", "hero_power", "superpower"])),
        g_sql=sql_html(str(good["pred_sql"])),
        g_rows=rows_table(good_rows, "power_name"),
        g_sft_err=html.escape(str(good_sft["error"])),
        b_q=html.escape(bq.question),
        b_sql=sql_html(str(bad["pred_sql"])),
        b_err=html.escape(str(bad["error"])),
        b_gold=html.escape(", ".join(str(r[0]) for r in bad_gold)),
        n_err=len(errors),
        n_nocol=n_nocol,
    )
    SITE.mkdir(exist_ok=True)
    (SITE / "index.html").write_text(page, encoding="utf-8")
    logger.info("wrote site/index.html (%d questions, +%.1f points, p = %.3f)", n_q, gain, p_val)


if __name__ == "__main__":
    main()
