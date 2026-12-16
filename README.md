# trl-text2sql-grpo

SFT + GRPO for text-to-SQL with an execution-match reward on [BIRD](https://bird-bench.github.io/),
using Ministral 3 (3B), LoRA and Hugging Face [TRL](https://github.com/huggingface/trl).
One rented GPU, USD 11.61 in total (cost table under "How it works").

**Project page (plain-language summary with worked examples):** https://trl-text2sql-grpo-site.vercel.app/

---

## Part 1: the short version

### The task: text-to-SQL

Data in companies lives in databases, and you get answers out of a database by writing a query
in **SQL**. **Text-to-SQL** means a language model reads a question in plain English ("how many
customers in Amsterdam bought something last month?") and writes the SQL for it.

An answer can be checked without a human: run the model's SQL and the correct ("gold") SQL on the
same database and compare the results. This is called **execution match**, and the share of
questions where the results match is the **execution accuracy**.

### What I did: SFT, then GRPO

I trained a small open model, **Ministral 3 3B Instruct**, in two stages. Both use **LoRA**, which
trains a small add-on to the model instead of all its weights, so it fits on one GPU.

1. **SFT (supervised fine-tuning).** The model sees 2,412 questions with their gold SQL and learns
   to imitate them. Simply put: learning from worked examples.
2. **GRPO (Group Relative Policy Optimization, a reinforcement learning method).** For each
   question the model writes 4 different SQL attempts (a "group"). Each attempt is run on the
   database and gets a **reward**: 1 if the result is right, 0.1 if the SQL runs but the result
   is wrong, 0 if it does not run. The model is then pushed towards the attempts that scored
   better than the rest of their group. Simply put: practice with an automatic grader.

Every model is tested on databases it **never saw in training**, so a good score cannot come from
memorising facts about one database. (It can still come from learning BIRD's style of question;
see lesson 3.)

### Results

Execution accuracy on **BIRD dev** (BIRD's standard development set, 1,534 questions on 11 unseen
databases):

| Model | Execution accuracy |
|---|---|
| Base model (no training) | 36.0% |
| SFT | 52.8% |
| **SFT, then GRPO** | **54.6%** |
| GRPO only (from the base model) | 49.8% |

### Three lessons

1. **SFT did most of the work** (+16.8 points). **GRPO on top of SFT added +1.8 points.** That gain
   is small. A paired significance test (McNemar, p = 0.008) says the difference between this
   GRPO model and this SFT model on BIRD dev is unlikely to come from the choice of test
   questions alone, though one database carries much of it. It does not say GRPO would add 1.8
   points again:
   I trained once (one seed), and the chosen checkpoint is after only 25 GRPO steps. See
   [What this does and does not show](#what-this-does-and-does-not-show).
2. **GRPO alone also helps a lot (+13.8), but its answers got much longer.** The reward only
   reads the last complete SQL block in an answer, and the model started writing several drafts
   in one answer. Its test answers were about twice as long as the base model's, and many hit
   the 512-token limit: about 1 in 5 on Mini-Dev (102 of 500), 1 in 15 on BIRD dev (102 of
   1,534). In the run that
   started GRPO from the SFT model this did not happen (2 of 500 test answers cut off).
3. **Training on one style of question can hurt on another.** On a revised BIRD test set
   (Mini-Dev) with mostly new, longer questions ("round to two decimals", more modern SQL), the
   SFT and SFT-then-GRPO models scored clearly *lower* than the base model (3.8% and 3.6% vs
   9.0%; GRPO from base 7.4%, not clearly lower). My best explanation: training taught the model
   BIRD's own writing habits, which help on BIRD-style questions and hurt on the new style. This
   is a **distribution shift**, and I report it rather than hide it.

### Can I check this myself?

Yes. Every test question and every model answer is saved, and small scripts show them on a
laptop, no GPU needed. See [Check it yourself](#check-it-yourself).

---

## Part 2: the details

### Results

Accuracy = share of questions where the model's SQL returns the same result as the gold SQL
(BIRD's rule: the same set of rows). 95% confidence intervals from a bootstrap.

| Model | BIRD dev (1,534 q) | Validation (200 q) | Mini-Dev, revised (500 q) |
|---|---|---|---|
| Base (Ministral 3 3B Instruct) | 36.0% [33.7, 38.3] | 43.0% | 9.0% [6.6, 11.6] |
| SFT | 52.8% [50.3, 55.3] | 64.5% | 3.8% [2.2, 5.6] |
| GRPO from base (step 296) | 49.8% [47.3, 52.3] | 64.5% | 7.4% [5.2, 9.8] |
| **GRPO from SFT (step 25)** | **54.6% [52.2, 57.1]** | **66.0%** | 3.6% [2.0, 5.4] |

- **BIRD dev**: the official BIRD development set, on its own 11 databases. This is the main
  held-out result: none of these databases is used in training.
- **Validation**: 200 questions from 7 BIRD *train* databases that I held out from training. Used
  only to pick the best checkpoint, so the GRPO rows show the best of 9 or 12 checkpoints on this
  same set and are a little optimistic.
- **Mini-Dev, revised**: the 500-question BIRD Mini-Dev in the revised release I downloaded
  ("Mini-Dev 1024", annotations modified), on the same 11 databases as BIRD dev. Most questions
  are new (13 of 500 are word-for-word BIRD dev questions, and 29 have the same gold SQL as a
  BIRD dev question), and 5 of the 11 database files differ
  from BIRD dev's copies. Treated as an out-of-distribution check. Because the two test sets
  share databases and some questions, they are not two independent confirmations.

Under a **strict** rule (duplicate rows count, and row order counts when the gold SQL has an
outer `ORDER BY`), BIRD dev accuracy is 31.7 / 47.0 / 43.7 / 48.8% for the four models in the
table's order; the ranking is the same.

**Paired tests** (same questions, two models; exact McNemar test; paired bootstrap CI of the
difference):

| Comparison | Set | Difference | Lost / gained | p |
|---|---|---|---|---|
| SFT vs base | BIRD dev | +16.8 [+14.2, +19.4] | 100 / 358 | < 1e-30 |
| GRPO from base vs base | BIRD dev | +13.8 [+11.4, +16.2] | 77 / 289 | < 1e-29 |
| GRPO from SFT vs SFT | BIRD dev | **+1.8 [+0.5, +3.1]** | 39 / 67 | **0.008** |
| GRPO from SFT vs GRPO from base | BIRD dev | +4.8 [+2.5, +7.1] | 129 / 203 | < 0.001 |
| GRPO from base vs SFT | BIRD dev | -3.0 [-5.3, -0.6] | 195 / 149 | 0.015 |
| GRPO from SFT vs SFT | Validation | +1.5 [-0.5, +4.0] | 1 / 4 | 0.38 |
| SFT vs base | Mini-Dev | -5.2 [-8.2, -2.4] | 40 / 14 | < 0.001 |
| GRPO from SFT vs base | Mini-Dev | -5.4 [-8.4, -2.4] | 41 / 14 | < 0.001 |
| GRPO from base vs base | Mini-Dev | -1.6 [-4.6, +1.2] | 31 / 23 | 0.34 |
| GRPO from SFT vs SFT | Mini-Dev | -0.2 [-1.6, +1.2] | 7 / 6 | 1.0 |

Only the row "GRPO from SFT vs SFT, BIRD dev" was planned before the run; the others are
exploratory. The checkpoint was chosen on the validation set, so BIRD dev and Mini-Dev are
untouched by that choice. Mini-Dev is not a fully untouched set, though: I looked at its
results during the project, and they led me to add BIRD dev and the GRPO-from-SFT run.

### What this does and does not show

The main comparison, GRPO from SFT vs SFT on BIRD dev, was planned and its result predicted
before the run (written on 2026-12-14: "+0 to 4 points"). I checked how robust the +1.8 is
(`uv run python scripts/check_robustness.py --a sft_dev --b grpo_sft_dev`):

| Check | Difference | p |
|---|---|---|
| As reported (BIRD rule) | +1.8 | 0.008 |
| Strict rule | +1.8 | 0.010 |
| Without the two unscorable questions | +1.8 | 0.008 |
| Leaving out one database at a time (11 tries) | +1.3 to +2.3 | < 0.05 in 10 of 11 |
| Resampling whole databases (questions of one database are related) | 95% CI [+0.3, +3.4] | |

One database carries much of the gain: toxicology gives 10 of the 28 extra correct answers;
without it the gain is +1.3 (p = 0.08).

What it shows: **this** GRPO model answers more BIRD dev questions correctly than **this** SFT
model, and the difference is unlikely to come from question sampling alone (p = 0.008), though
it leans on one database.

What it does not show:
- That GRPO would add about 1.8 points again. I trained once (one seed). The p-value covers the
  choice of test questions, not the randomness of training.
- That later GRPO steps do not help. On validation, step 25 beat steps 125 and 225 by one
  question (132 vs 131 of 200); these checkpoints are a tie within noise.
- That starting GRPO from SFT is better than starting from the base model. The +4.8 comparison
  also differs in training data (SFT's 2,412 extra questions) and in length: GRPO from base was
  stopped by the time limit while its validation score was still rising.
- Anything about the revised Mini-Dev: there, GRPO from SFT and SFT are equal (-0.2, p = 1.0).

### What happened, step by step

**SFT.** One epoch of LoRA on 2,412 questions (39 minutes on one RTX 6000 Ada). Loss only on the
SQL answer. It helps a lot on BIRD-style questions (+16.8 on dev, +21.5 on validation) and hurts
on the revised Mini-Dev (-5.2).

**GRPO from the base model.** 296 steps in 3.5 hours (4 attempts per question, 4 questions per
step). Validation accuracy rose from 43.0% to 64.5% and was still rising when the time limit
stopped training. But the answers drifted in length: about 90 tokens on average for the first
150 steps, then 226-327 tokens around steps 151-250; averaged over 25 steps, up to 45% of
training answers hit the 512-token limit (81% at the worst single step). By steps 276-296 the
length fell back to about 160 tokens. A possible cause is that the reward only partly penalises
cut-off answers: it takes the **last complete** SQL block, so an answer with several drafts can
still score even when it is cut off. In the saved attempts of steps 200-249 (80 answers),
cut-off answers averaged reward 0.35 against 0.80 for complete ones, and 64% of answers had
more than one SQL block. I did not run an experiment that tests this cause.
On Mini-Dev, 102 of 500 answers were cut off (base: 20; SFT: 1); 81 of them end inside an
unclosed SQL block. Cut-offs are not the main reason for its Mini-Dev score, though: the base
model solved only 4 of those 81 questions, and on the other 419 questions GRPO-from-base still
scores a little below base (8.4% vs 9.8%). (The cut-off flag is not saved per answer, so the
check uses the 81 unclosed answers, not all 102.)

**GRPO from SFT.** Same settings, starting from the SFT adapter. No length drift: in the saved
training attempts (steps 0-220) answers stay at about 180-200 characters and none has more than
one SQL block, while GRPO from base reached about 1,200 characters and 64% multi-draft answers
at steps 200-249. On Mini-Dev, 2 of 500 answers were cut off. The best checkpoint on validation was
the first one saved (step 25, 66.0%, 132 of 200); later checkpoints scored between 61.5% and
65.5%, and steps 125 and 225 were only one question behind. So the chosen model is SFT plus a
short GRPO run (25 steps, 100 training questions, 4 attempts each), and its gain on BIRD dev is
small but clear. Training was stopped at step 232 of 400 by a host restart (last saved checkpoint: step 225); under the
project's budget rules the saved checkpoints were evaluated without retraining.

**Why the revised Mini-Dev goes the other way (my best explanation).** Its questions are mostly
new questions, written in a different style from BIRD train and BIRD dev:

| | BIRD train | BIRD dev | Mini-Dev, revised |
|---|---|---|---|
| Question length (median words) | 13 | 14 | 59 |
| Questions that ask to round | ~0% | 0% | 27% |
| Gold SQL uses `T1`/`T2` aliases | 76% | 74% | 20% |
| Gold SQL uses `ROUND` / `WITH` | 0% / 0% | 0% / 1% | 26% / 30% |
| Gold SQL length (median characters) | 161 | 152 | 304 |

Question length alone does not seem to explain it. At the same length (15-40 words) training
helps a lot on BIRD dev, and on Mini-Dev it points the other way (127 questions: base 11.0%,
SFT 4.7%, SFT then GRPO 6.3%), though that subset is too small to be sure (p = 0.12 and 0.26).
Typical questions that the base model gets right and the trained models get wrong show
BIRD-train habits: the usual `CAST(SUM(...)) * 100 / COUNT(...)` percentage without the `ROUND`
the question asks for (q340: 2.463 instead of 2.46); an `INNER JOIN` where the question needs
"does not exist", which either finds nothing (q475: 0 rows) or counts rows twice (q387, which
also drops the age filter); and a missing bracket around `A OR B` (q56). Some losses mix several
mistakes: in q178 the percentage also counts rows twice through a join, so adding `ROUND` alone
would not fix it. Wins exist too: the final model beats the base model on 14 Mini-Dev questions,
for example q298 and q473, where SFT alone was still wrong.

### How it works

**Data and splits.**
- Training questions: [birdsql/bird23-train-filtered](https://huggingface.co/datasets/birdsql/bird23-train-filtered)
  (6,601 questions, 69 databases). Filters: the 6 databases over 2 GB are dropped; questions
  whose gold SQL fails, returns nothing or runs for more than 5 seconds are dropped; questions
  whose gold is a trivial single value (0, 1, NULL or an empty string) are dropped from GRPO and
  validation; and SFT and GRPO questions with prompts over 10,000 tokens are dropped. This leaves
  5,409 questions on 61 databases. Details in `splits/summary.json` and
  `src/text2sql_grpo/splits.py`.
- 7 training databases are held out for validation (645 questions, 200 used).
- The rest is split 50/50 by question with a fixed seed: 2,412 questions for SFT, 2,352 for
  GRPO. The two halves use the same 54 databases but never share a question; 27 GRPO questions
  are rewordings of an SFT question with the same gold SQL (BIRD train has near-duplicates).
- GRPO training also skips prompts over 4,000 tokens (to fit memory and time), so it drew from
  1,730 of the 2,352 GRPO questions; GRPO from base saw at most 296 x 4 = 1,184 of them.
- The test databases (BIRD dev, Mini-Dev) do not appear in training, and no test question
  appears in training. `uv run python scripts/check_splits.py` checks this (database names,
  question ids, question texts, gold SQL).

**Prompt.** Chat messages with the database schema, 3 example rows per table, short column notes,
BIRD's hint ("evidence") and the question. The model answers with one ```sql block. The same
prompt is used for every stage.

**Reward** ([src/text2sql_grpo/reward.py](src/text2sql_grpo/reward.py), unit-tested):
- 1.0 if the result of the predicted SQL matches the gold result (BIRD's set rule);
- 0.1 if it runs but the result is wrong;
- 0.0 if there is no SQL block, it is not a single `SELECT`/`WITH` statement, it errors, or it
  runs longer than 5 seconds (30 seconds in evaluation).
- SQL runs read-only. An SQLite authorizer blocks `ATTACH`, `PRAGMA` and writes.
- If the gold SQL itself fails, the question is "unscorable" (excluded from the GRPO update;
  counted as wrong in evaluation, like BIRD's own script). On BIRD dev this happens for question
  701 (its gold SQL does not finish in 10 minutes) and, on one machine, question 518; all models
  get 518 wrong either way. The time limits are in seconds, so a slower machine can turn a slow
  gold query into an unscorable one; 518 is that case. No BIRD dev or Mini-Dev gold query returns
  an empty result, so an empty answer cannot score by accident.

**Training** ([configs/](configs/)):
- Model: [mistralai/Ministral-3-3B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16)
  (Apache-2.0). Only the text part is used.
- LoRA r=16, alpha=32, on all attention and MLP projections of the language model.
- SFT: `trl.SFTTrainer`, 1 epoch, learning rate 1e-4 (cosine), 16 sequences per step, loss on
  the answer only.
- GRPO: `trl.GRPOTrainer` with vLLM in colocate mode on the same GPU. 4 attempts per question,
  4 questions per step, temperature 1.0, learning rate 1e-5, no KL term, training prompts up to
  4,000 tokens, answers up to 512 tokens, checkpoint every 25 steps, 3.5-hour time limit.
- Library versions: TRL 1.19.0, vLLM 0.34.0, transformers 5, PEFT 0.22, PyTorch 2.14 (CUDA 13).
- Hardware: one rented 48 GB GPU (RTX 6000 Ada) on vast.ai.

**Cost** (vast.ai bills, USD; from the project log):

| Session | What | Hours | USD |
|---|---|---|---|
| 1 | smoke test (RTX A6000) | 2.9 | 1.46 |
| 2 | base evaluation, SFT, SFT evaluation | 2.2 | 1.38 |
| 3 | GRPO from base + evaluations | 5.0 | 3.51 |
| 4, 4b | BIRD dev evaluations, GRPO from SFT (host restarted twice) | 5.2 | 2.97 |
| 4c | checkpoint selection + final evaluations | 1.4 | 2.29 |
| | **total** | 16.7 | **11.61** |

### Failure examples

Where the final model still goes wrong, with 13 real examples sorted by type: see
[docs/failure_examples.md](docs/failure_examples.md). The short version: SQL **errors** fell from
390 to 123 on BIRD dev, while the number of answers that run but are wrong went from 581 to 571.
That flat total hides movement both ways: 213 answers that ran but were wrong became correct,
and 179 errors became answers that run but are wrong. The main remaining problem is **schema
linking** (using the wrong table or column), and some "wrong" answers are really problems in
BIRD's gold SQL.

### Check it yourself

Each evaluation saves one record per question (`results/raw/<run>.jsonl`), and each GRPO run
saves its sampled attempts. These scripts read those files only; they run on a laptop without a
GPU. The BIRD dev records are published as a Hugging Face dataset,
[smasoudrezvani/trl-text2sql-grpo-bird-dev-results](https://huggingface.co/datasets/smasoudrezvani/trl-text2sql-grpo-bird-dev-results)
(CC BY-SA 4.0, like BIRD); `uv run python scripts/get_results.py` downloads them into
`results/raw/`. `show_case.py` also needs BIRD dev's databases. The Mini-Dev and validation
records and the training attempts are not published; the summaries in `results/summary/` are
in this repository.

```bash
# One question in full: question, gold SQL and its result, each model's SQL and result, score
uv run python scripts/show_case.py dev:196 --run sft_dev --vs grpo_sft_dev

# Every question that changed between two runs, plus the paired test
uv run python scripts/show_flips.py --a sft_dev --b grpo_sft_dev

# Robustness of a paired comparison: strict rule, leave one database out, cluster bootstrap,
# and how questions moved between correct / error / runs-but-wrong
uv run python scripts/check_robustness.py --a sft_dev --b grpo_sft_dev

# One GRPO training prompt: every sampled attempt, its result and its reward
# (needs the training attempts, which are not published yet)
uv run python scripts/show_rollouts.py --run 2026-12-13-grpo-base --step 200 --prompt 2
uv run python scripts/show_rollouts.py --run 2026-12-14-grpo-sft --step 200 --prompt 0
```

The second rollout command shows a training prompt (grpo:1336) where BIRD's gold SQL returns
the genre's id although the question asks for the genre: the model's answer ("Sports") is right
but gets the 0.1 reward. Here all four attempts get the same reward, so the advantage is 0 and
the prompt is only wasted; a wrong gold query teaches the wrong thing only when a group is mixed
(for example, one attempt that happens to return the id would be pushed up).

Good places to start:
- GRPO from SFT fixed `dev:196` and `dev:717` (correct under both rules), and broke `dev:877`
  and `dev:1163`.
- A "fix" that is only a scoring artefact: `dev:855` counts as correct under BIRD's set rule but
  not under strict. It returns the circuit's URL 19 times, while SFT's race URLs arguably fit
  the question better.
- Mini-Dev (needs the Mini-Dev records, which are not published): missing `ROUND` in `340`; join
  instead of "does not exist" in `475`.
- Cases **against** my style-shift explanation: the final model beats the base model on 14
  Mini-Dev questions, e.g. `473`, whose gold SQL is not written in BIRD-train style; and on
  same-length Mini-Dev questions GRPO from base scores exactly like base (11.0%).
- A scorer-leniency case: Mini-Dev `166` is scored correct, but the SQL lists leagues with any
  home win instead of comparing average goals; the set of rows matches by luck.

```bash
uv run python scripts/show_case.py dev:855 --run sft_dev --vs grpo_sft_dev
uv run python scripts/show_case.py 340 --run base_test --vs grpo_sft_test
uv run python scripts/show_case.py 473 --run base_test --vs grpo_sft_test
```

### Reproduce

Laptop (no GPU), Python via [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest                        # reward, scorer, data and helper tests
uv run python scripts/dry_run.py     # tiny model, a few SFT and GRPO steps on CPU
```

Data: download BIRD train, BIRD dev and Mini-Dev from the [BIRD site](https://bird-bench.github.io/),
then build the splits and datasets with `scripts/make_splits.py` and `scripts/build_datasets.py`.

GPU (Linux, one 48 GB card): follow [docs/gpu_runbook.md](docs/gpu_runbook.md). In short,
`scripts/gpu/setup.sh` installs everything and checks the databases, then:

```bash
uv run python scripts/train_sft.py --config configs/sft.yaml
uv run python scripts/train_grpo.py --config configs/grpo_from_sft.yaml
uv run python scripts/evaluate.py --run grpo_sft_dev --dataset data/datasets/dev.jsonl \
    --adapter experiments/<run>/checkpoint-<step> --backend vllm
```

### Limits

- One model size (3B), one seed per run, one GPU. The SFT-to-GRPO gain (+1.8 points on BIRD dev)
  is statistically clear for this one run but small, and comes from a 25-step checkpoint; a
  second seed would show whether it repeats.
- GRPO ran for 3.5 hours at most; the GRPO-from-base run was still improving on validation when
  it stopped.
- GRPO from SFT was stopped at step 232 of 400 by a host restart and not rerun.
- The reward uses BIRD's set rule, so GRPO was never rewarded for row order or duplicate rows.
- The reward's "last complete SQL block" rule lets several drafts in one answer still score; a length or
  format penalty would close that gap.
- Time limits are in seconds, so scores can depend slightly on the machine (see dev:518).
- Training data is BIRD-style only, which is the most likely reason the models do worse on the
  differently written revised Mini-Dev.
- Whether an answer was cut off at 512 tokens is counted per run but not saved per answer, so
  per-question cut-off checks use answers that end inside an unclosed SQL block instead.
- Only the BIRD dev records are published; the Mini-Dev and validation records and the GRPO
  training attempts are not (yet), so some commands above need files that are not public.

### Future work

Not run, because the budget and this project's scope end here:
- A second (and third) seed for SFT and GRPO from SFT, to see whether the +1.8 repeats.
- A reward that also checks row order and duplicates (the strict rule), and a length or format
  penalty against multi-draft answers; then compare GRPO from base again.
- GRPO from base for as long as it keeps improving on validation, so the two starting points are
  compared at similar training length.
- Training data in more than one annotation style (for example some Mini-Dev-like questions from
  other databases), to test the style-shift explanation directly.
- Time limits counted in SQLite steps instead of seconds, so scores do not depend on the machine;
  save a per-answer cut-off flag.
- A TRL example built from this recipe (see the planned issue on huggingface/trl).

### Credits and licences

- Code in this repository: [Apache-2.0](LICENSE).
- BIRD benchmark data and databases: [BIRD](https://bird-bench.github.io/), CC BY-SA 4.0. The
  databases are not included in this repository.
- Model: Mistral AI, Ministral 3 3B Instruct, Apache-2.0.
- Training library: Hugging Face TRL; generation: vLLM.
