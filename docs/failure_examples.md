# Failure examples: where the final model still goes wrong

The final model is **SFT, then GRPO** (checkpoint at step 25). On **BIRD dev** (1,534 questions,
11 databases never seen in training) it gets 838 right (54.6%). This page looks at the rest:
what kinds of mistakes are left, with real examples you can open yourself.

Every example has a command that shows it in full (question, hint, gold SQL, the model's SQL and
both results). The commands read saved files only, so they run on a laptop.

```bash
uv run python scripts/show_case.py dev:936 --run grpo_sft_dev --vs sft_dev
```

## The big picture

Each answer falls into one of three groups:
- **correct**: the model's SQL returns the same rows as the gold SQL;
- **error**: the SQL does not run (SQLite rejects it);
- **runs, wrong**: the SQL runs, but the rows are different.

| Model | correct | error | runs, wrong | other |
|---|---|---|---|---|
| Base | 552 | 390 | 581 | 11 |
| SFT | 810 | 146 | 577 | 1 |
| GRPO from base | 764 | 195 | 563 | 12 |
| **SFT, then GRPO** | **838** | **123** | **571** | 2 |

("other" = no SQL block, not a single `SELECT`, timeout, or gold SQL that cannot be scored.)

**What this shows, and what it does not.** SQL **errors** fall a lot (390 to 123), while the
number of answers that run but are wrong hardly moves (581 to 571). But these are totals, and
questions move both ways. Following each question from the base model to the final model:

| Base model \ Final model | correct | error | runs, wrong | other |
|---|---|---|---|---|
| correct (552) | 472 | 13 | 67 | 0 |
| error (390) | 150 | 60 | 179 | 1 |
| runs, wrong (581) | **213** | 48 | 320 | 0 |
| other (11) | 3 | 2 | 5 | 1 |

More newly correct answers come from "runs, wrong" (213) than from "error" (150). At the same time
179 errors became SQL that runs but is wrong, which is why the "runs, wrong" total stays flat. So
training fixed both kinds of mistake: SQL that does not run, and SQL that runs but means the
wrong thing.

```bash
uv run python scripts/check_robustness.py --a base_dev --b grpo_sft_dev   # the table above
```

The final model's mistakes in more detail. The "runs, wrong" types are sorted automatically by
comparing the two results with `uv run python scripts/classify_wrong.py --run grpo_sft_dev`
(rules in order, first match wins: result too large or not re-runnable; empty result; different
number of columns; different number of distinct rows; otherwise same shape). Other rules give
somewhat different counts; treat them as rough sizes.

| Type | Count | What it means |
|---|---|---|
| Error: no such column | 96 | Uses a column that does not exist, or puts it on the wrong table |
| Error: syntax and other | 27 | Bad quoting, functions from another SQL dialect, aggregates in the wrong place (3 are "ambiguous column name", which is really schema linking) |
| Runs, wrong: same shape, wrong values | 299 | Right number of rows and columns, wrong numbers or names (wrong filter, formula or table) |
| Runs, wrong: wrong number of rows | 119 | Missing or extra rows (wrong join, missing `DISTINCT`, missing filter) |
| Runs, wrong: empty result | 85 | Returns nothing (a filter value that does not match the data) |
| Runs, wrong: different columns | 67 | Returns more or fewer columns than the gold SQL |
| Runs, wrong: too large | 1 | More than 200,000 rows, too large to compare here |

Below are 13 examples, in three groups: the SQL does not run (A), it runs but is wrong (B), and
it is marked wrong although it is arguably right (C).

---

## A. The SQL does not run

### A1. Column on the wrong table (schema linking): dev:936

> Which was the fastest lap for Lewis Hamilton in the 2008 Australian Grand Prix?

The model joins `races`, `results` and `drivers` correctly, but writes `T2.year`, where `T2` is
`results`. The year is stored in `races`. SQLite: `no such column: T2.year`.

This is the most common SQL error (96 cases). The model knows a column called `year` exists, but
attaches it to the wrong table alias. Matching question words to the right table and column is
called **schema linking**, and it is the hardest part of text-to-SQL on large schemas.

```bash
uv run python scripts/show_case.py dev:936 --run grpo_sft_dev
```

### A2. Functions from another SQL dialect: dev:1163

> What was the age of the youngest patient when they initially arrived at the hospital?

The model writes `DATEDIFF(YEAR(...), ...)`, which is MySQL. SQLite has no `YEAR()` function, so
the query fails. The hint writes the formula as `` SUBTRACT(YEAR(`First Date`), YEAR(Birthday)) ``,
as pseudo-code, and the model takes it literally. **SFT got this question right; GRPO broke it.**
A similar case is dev:1232 (`EXTRACT(YEAR FROM AGE(...))`, from PostgreSQL).

```bash
uv run python scripts/show_case.py dev:1163 --run grpo_sft_dev --vs sft_dev
```

### A3. Quoting: dev:10 and dev:1316

> For the school with the highest average score in Reading in the SAT test, what is its FRPM count
> for students aged 5-17?

The column is called `FRPM Count (Ages 5-17)`, with spaces and brackets. It needs backticks;
the model writes it bare, and SQLite stops at the `(`.

In dev:1316 the event name is `Women's Soccer`. SQLite escapes a quote inside a string by
doubling it (`'Women''s Soccer'`); the model writes `'Women\'s Soccer'` (the C/MySQL way), which
is a syntax error.

```bash
uv run python scripts/show_case.py dev:10 --run grpo_sft_dev
uv run python scripts/show_case.py dev:1316 --run grpo_sft_dev
```

### A4. Aggregate in the wrong place: dev:1042

> List the name of leagues in which the average goals by the home team is higher than the away
> team in the 2009/2010 season.

The model writes `WHERE AVG(home_team_goal) > AVG(away_team_goal)`. An average over a group must
be compared in `HAVING` after `GROUP BY`, not in `WHERE`. SQLite: `misuse of aggregate`.

```bash
uv run python scripts/show_case.py dev:1042 --run grpo_sft_dev
```

---

## B. The SQL runs, but the answer is wrong

### B1. Join on the wrong key: dev:151

> Please list the name of the districts with accounts that made withdrawal transactions.

The right path is district -> account -> transaction. The model skips the `account` table and
joins `district.district_id = trans.account_id`: two ids that have nothing to do with each other.
It returns 11,057 rows instead of 77. **The base model got this right.**

```bash
uv run python scripts/show_case.py dev:151 --run grpo_sft_dev --vs base_dev
```

### B2. A similar-looking table: dev:948

> What are the maximum points of British constructors?

The model uses `constructorResults` (points per race, max 66) instead of `constructorStandings`
(points in the championship table, max 497). Both tables have a `points` column, and the question
does not say which one. **The base model picked the right one.**

```bash
uv run python scripts/show_case.py dev:948 --run grpo_sft_dev --vs base_dev
```

### B3. Comparing a date with a number: dev:1242

> For laboratory examinations take in 1984, list all patients below 50 years old with normal
> platelet level.

The model writes `Birthday < STRFTIME('%Y', CURRENT_TIMESTAMP) - 50`: it compares a full date
(like `1950-03-14`) with a number (like 1976). The comparison is never true in the way intended,
so the result is empty instead of 76 patients.

```bash
uv run python scripts/show_case.py dev:1242 --run grpo_sft_dev
```

### B4. Following a misleading hint: dev:275 and dev:453

> Give me the molecule ID of the double bond type. *Hint: double bond refers to bond_type = ' = '*

The data stores `'='` with no spaces. The model copies the hint exactly (`' = '`), so nothing
matches and the result is empty. **The base model ignored the spaces and got it right.**

dev:453 has a similar wrong hint: it spells the card name with a backtick
(`` 'Ancestor`s Chosen' ``), the data uses a normal apostrophe, and the model copies the hint.
But here **every** model copies it, the base model included, so this one does not come from
training.

Both are partly the benchmark's fault (the hint is wrong). dev:275 suggests that SFT may have
taught the model to trust BIRD's hints word for word (base and GRPO from base are right, both
SFT-based models copy the hint), but that rests on one example.

```bash
uv run python scripts/show_case.py dev:275 --run grpo_sft_dev --vs base_dev
uv run python scripts/show_case.py dev:453 --run grpo_sft_dev --vs base_dev
```

---

## C. Marked wrong, but arguably right

BIRD's gold SQL is written by people and is sometimes stricter than the question, or wrong. The
scorer compares result rows exactly, so a different (but reasonable) choice of columns counts as
wrong. These cases put a ceiling on any model's score and are worth knowing about before reading
too much into small differences.

### C1. Returns what the question asks, gold returns something else: dev:888

> In which country was the first European Grand Prix hosted? Name the circuit and location.

Model: `('UK', 'Brands Hatch', 'Kent')`, which is country, circuit and location, as asked.
Gold: `('UK', 'Kent')`, without the circuit. Marked wrong because of the extra column.

### C2. Right answer, gold adds a column nobody asked for: dev:1085

> Which of these players performs the best in crossing actions, Alexis, Ariel Borysiuk or Arouna
> Kone?

Model: `('Arouna Kone',)`. Gold: `('Arouna Kone', 61)`, which also includes the crossing score.
Same answer, marked wrong. (Side note: the model also "corrected" the name *Alexis* to
*Alexis Sánchez* from its own knowledge, which happens not to matter here.)

### C3. Name instead of id: dev:594

> Which user created post ID 1 and what is the reputation of this user?

Model: `('csgillespie', 6764)` (user name and reputation). Gold: `(8, 6764)` (user id and
reputation), and the gold finds the user through the `comments` table rather than the post's
owner. Same user, same reputation; marked wrong. **The base model's output matched the gold.**

### C4. Gold adds a condition the question does not have: dev:1170

> How many patients hadn't undergone a medical examination until at least a year following their
> initial hospital visit?

The gold SQL also filters on `Admission = '+'`, which the question never mentions (gold: 11,
model: 21). The model is not fully right either: it counts rows without `DISTINCT`. But no SQL
that follows the question can match this gold.

```bash
uv run python scripts/show_case.py dev:888 --run grpo_sft_dev
uv run python scripts/show_case.py dev:1085 --run grpo_sft_dev
uv run python scripts/show_case.py dev:594 --run grpo_sft_dev --vs base_dev
uv run python scripts/show_case.py dev:1170 --run grpo_sft_dev
```

---

## What would help next

- **Schema linking (A1, B1, B2)** is the biggest real problem. Ideas: show the model the foreign
  keys more clearly in the prompt, or give partial reward for using the right tables.
- **Dialect and quoting (A2, A3)** are easy to catch automatically: an SQLite syntax check before
  the reward, or a few SQLite-specific examples in SFT data.
- **Logic errors (B3, A4)** are where GRPO should help most. From SFT to the final model, 45
  "runs, wrong" answers became correct and 34 correct answers became "runs, wrong": a small net
  gain after only 25 GRPO steps.
- **Benchmark noise (B4, C1-C4)** means part of the remaining 45% is not reachable by any model.
  I did not count how large that part is.
