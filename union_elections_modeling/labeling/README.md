# NAICS labeling

Human note: The rest of the README after the first horizontal divier is entirely LLM written, with design decisions from human input.

The goal was to determine the industry classification of each employer for a given NLRB election filing.
I used the models available with an OpenCode Go subscription. Many model choices allowed in pipeline
but initially started with Gemini 4 Argon to get highest quality results. Switching to cheaper models
to get higher classification throughput and lower cost. Will review results and compare to determine quality.

Models returned the top 2 NAICS labels, assigning each a confidence score. Only labels with confidence >0.8 were included in modeling dataset.

Breakdown of source of industry labels:

| Model | Employers Labeled | Employers >0.8 confidence |
|---|---|---|
| gemini-decision-1          | 5824 | 4231 |
| muse-spark-1.3-contributor | 5762 | 4160 |
| gemini-4-argon             | 5040 | 3643 |

Initial inspection of labels shows that Gemini 4 Argon labels tend to be accurate, but high cost. Muse Spark 1.3 seems to give more precise confidence. Found out that I could use a decision model (gemini-decision-1) which gives calibrated probabilities when asked to make a choice. Also much faster. Used that for the majority of employers. Downside is that decision models don't give free text rationale for their choice of NAICS label, so inspection is a bit more opaque. Overall, around 72% of labels meet the 0.8 confidence threshold.

___

Tools for assigning 2022 NAICS codes to employers, for measuring industry at
the employer level. Labels live in the `llm_naics_labels` table in the project
DuckDB.

Two entry points:

- **`llm_pipeline.py`** — batch-classifies unique employers from
  `analytical_filings` with the LLM and writes 2-digit and 3-digit codes (the
  primary path). It only uses filings with a non-empty `unit_description`
  (voting unit or petitioned `sought_unit`).
- **`app.py`** — a small local web app for reviewing/correcting labels.

Both require the transformation views to exist (run
`transformations/build_analytical_view.py` first).

## Batch pipeline

```bash
uv run python labeling/llm_pipeline.py --limit 20     # random test batch
uv run python labeling/llm_pipeline.py                # every unlabeled employer
uv run python labeling/llm_pipeline.py --overwrite     # re-query existing rows
uv run python labeling/llm_pipeline.py --model claude  # start with claude-haiku-5-5
```

Employers come from `analytical_filings` where `unit_description` is non-empty,
deduplicated by `employer_name`. Each run randomly samples employers that still
have no label, so `--limit` gives a fresh, representative batch and runs remain
resumable. `--election` restricts the source to filings that reached an
election (`with`), didn't (`without`), or both (`all`, the default).

Options:

```bash
--db PATH          # database (default data/union_elections.duckdb)
--limit N          # process at most N randomly sampled employers
--election MODE    # all (default), with, or without an election
--overwrite        # re-query and replace already-labeled employers
--one-step         # single call with both catalogs (instead of two-step)
--naics2-only      # classify 2-digit sectors only, skip 3-digit subsectors
--workers N        # concurrent LLM requests (default 4)
--model NAME       # model to start with (default gemini-4-argon)
--fallback-model   # model if the start model is exhausted (default: gpt-6-luna)
--base-url URL     # default https://opencode.ai/zen/go/v1
--max-tokens N     # override per-model default (gemini 2048, others 8192)
-v, --verbose
```

`--model` (and `--fallback-model`) accept the full IDs `gemini-4-argon`,
`gpt-6-luna`, `claude-haiku-5-5`, `muse-spark-1.3-contributor`, and
`gemini-decision-1`, or the aliases `gemini` / `gemini-4`, `gpt` / `gpt-6` /
`luna`, `claude` / `haiku`, `muse` / `spark`, and `decision` / `gdec` /
`gemini-1-decision`.

`gemini-decision-1` is a **decision model**: it scores fixed options instead of
generating text. The pipeline sends one `choice` question over the 20-sector
catalog with the employer name, filing year, location, and unit description as
the `state`, then writes the two highest-probability sectors as `naics_2`
(`naics_3` stays empty). Decision models have no chat fallback, so the run stops
on exhaustion rather than switching models, and `--one-step` / `--naics2-only`
are ignored when it is selected.

The fallback defaults to `gpt-6-luna`, except when you start on `gpt-6-luna`, in
which case it defaults to `gemini-4-argon`. Pass `--fallback-model` explicitly to
override that.

For each unique employer it sends the employer name, filing year, city, state,
and bargaining-unit description to the LLM and asks for the **two most likely
2-digit sectors** and the **two most likely 3-digit subsectors**, each with a
probability. This is done in **two steps** by default (2-digit first, then only
the subsectors under the chosen sectors), which cuts token use roughly in half
versus the `--one-step` single call. The static catalogs come first in each
prompt so their prefix can be cached (`claude-haiku-5-5` supports prompt caching;
`gemini-4-argon` does not). Pass `--naics2-only` to stop after the 2-digit step.
If step 1 returns no 2-digit code (e.g. a reasoning model spent its whole output
budget before the answer), step 2 is skipped and nothing is written, so the table
never contains 3-digit codes without 2-digit codes. Results are written
incrementally (upserted by `employer_name`), so the run is resumable — by default
already-labeled employers are skipped.

If the starting model is exhausted (HTTP 429 / quota errors) the client switches
to the fallback model for the rest of the run; the `model` column records which
model produced each row.

At the end it prints the total token consumption (prompt / completion / total,
broken down by model).

## Interactive review app

```bash
uv run python labeling/app.py
# then open http://127.0.0.1:8000/
```

Options: `--db PATH`, `--host` (default `127.0.0.1`), `--port` (default 8000),
`-v`.

- Shows one card per **unlabeled employer** (one representative case each).
- Each card shows the employer name, case number, filing year, city/state, an
  NLRB case link, the union name, and the bargaining-unit description.
- Pick a 2-digit sector (industry name shown) or type a finer code. Selecting a
  sector shows example firms to confirm the choice.
- **Suggest** asks the LLM for the top 3 sectors with probabilities; clicking a
  suggestion fills the dropdown. An expandable "Show raw model response" reveals
  the full reply.
- **Save & next** writes manual labels (`model='manual'`) and loads a fresh
  batch.

## Labels table

```sql
llm_naics_labels (
    employer_name      VARCHAR PRIMARY KEY,
    naics_2            VARCHAR,   -- JSON: top-2 [{code,title,probability}, ...]
    naics_3            VARCHAR,   -- JSON: top-2 subsectors
    rationale          VARCHAR,
    query_text         VARCHAR,
    raw_response       VARCHAR,
    model              VARCHAR,
    prompt_tokens      BIGINT,
    completion_tokens  BIGINT,
    total_tokens       BIGINT,
    election_id        BIGINT,   -- representative case used for the label
    voting_unit_id     BIGINT,   -- its bargaining unit (NULL if only sought_unit)
    unit_description   VARCHAR,  -- unit text sent to the model
    description_source VARCHAR,  -- 'voting_unit' or 'sought_unit'
    created_at         TIMESTAMP DEFAULT now(),
    updated_at         TIMESTAMP DEFAULT now()
)
```

`naics_2` and `naics_3` are JSON arrays of up to two candidates, each with the
code, its title, and the model's probability. The range sectors (`31-33`,
`44-45`, `48-49`) are kept as-is. Rows are keyed by `employer_name`, so one row
covers every case of that employer.

The pipeline records the representative `election_id`, its `voting_unit_id`,
the `unit_description` used as input, and whether that text came from
`voting_unit` or `sought_unit`. Rows written before these columns existed keep
`NULL`; re-run those employers with `--overwrite` to populate them.

## Relating labels to filings

Labels are keyed by `employer_name`, so they join back to `analytical_filings`
directly to compute outcome rates (e.g. a withdrawal rate by industry):

```sql
SELECT l.naics_3, count(*) AS cases,
       avg(CASE WHEN f.reason_closed IN
             ('Withdrawal Non-adjusted','Withdrawal Adjusted') THEN 1 ELSE 0 END) AS withdrawal_rate
FROM analytical_filings f
JOIN llm_naics_labels l USING (employer_name)
GROUP BY l.naics_3
```

The transformation step (`transformations/build_analytical_view.py`) also
connects labels to the rest of the database by exact `employer_name`:

- `analytical_elections` gains `naics_2`, `naics_3`, and `llm_to_naics` (the
  model that produced the label). Unlabeled employers are `NULL`.
- `employer_industry_labels` attaches a label to every filing for that
  employer, with `case_number`, `date_filed`, `city`, and `state`. It has one
  row per labeled employer and filing, so `employer_name` repeats.

Because both are views, labels added after the view is built show up
automatically. If the views were built before `llm_naics_labels` existed, rerun
`uv run python transformations/build_analytical_view.py` once to add the join.

## Models

Both entry points call OpenCode Go's OpenAI-compatible endpoint
(`POST https://opencode.ai/zen/go/v1/chat/completions`) using `OPENCODE_GO_API`
from `.env` or the environment. The API requires an `x-opencode-session` header
and a browser-like `User-Agent`, which the client sets. Primary model is
`gemini-4-argon`; the pipeline falls back to `gpt-6-luna` on exhaustion.

Each model has its own default output-token ceiling: 2048 for `gemini-4-argon`,
and 8192 for `gpt-6-luna`, `claude-haiku-5-5`, and `muse-spark-1.3-contributor`
(the reasoning models spend part of that budget on internal chain-of-thought).
Override it for every model with `--max-tokens`.

`gemini-decision-1` calls the System One decisions endpoint
(`POST https://opencode.ai/inference/go/systemone/v1/systemone`) with the same
`OPENCODE_GO_API` key. Decision requests need no `x-opencode-session` header and
bill input tokens only (output tokens are always 0), so `--max-tokens` does not
apply.

## NAICS data

- `static/naics_sectors.json` — the 20 two-digit sectors, with 5–10 example
  firms per sector as a confirmation aid.
- `naics_subsectors.json` — the 96 three-digit subsectors (2022), each tagged
  with its parent sector.

Titles come from the U.S. Census Bureau 2022 NAICS manual. Example firm
attributions were checked against public NAICS references; conglomerates can
span several sectors, so they are illustrative.
