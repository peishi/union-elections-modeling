# NLRB Elections Modeling

This project aims to quantify which industries are easiest and hardest to unionize. 

It uses National Labor Relations Board (NRLB) union election data from 2010 to the present (compiled by [labordata](https://labordata.bunkum.us/nlrb)) and an LLM pipeline which classifies each NLRB filing into an industry based on data from each filing like the employer name, location, year, and description of the employees allowed to vote in the election. Machine learning models are built on the election data to control for factors that might affect elections independent of industry like state (different state laws) and year (time varying trend). The industry difficulty is calculated using G-computation on the resulting models, which gives a comparable metric across models. The industry classification is defined by the North American Industry Classification System (NAICS)

## Main Results

The table below shows the standardized win probability for industries that appeared in elections sufficient number of times to be included. The probability is standardized for observed characteristics that affect election outcome like the state, year of election, representational spending per member, unit size, etc.

| Industry                                                                 | NAICS 2 digit   |   Percent of elections in industry (%) |   Observed industry win rate (%) |   Standardized win probability (%) |   Increase/decrease in win probability versus mean (%) |
|:-------------------------------------------------------------------------|:----------------|---------------------------------------:|---------------------------------:|-----------------------------------:|-------------------------------------------------------:|
| Educational Services                                                     | 61              |                                    3.0 |                             85.8 |                               83.5 |                                                   14.5 |
| Arts, Entertainment, and Recreation                                      | 71              |                                    2.5 |                             78.7 |                               73.7 |                                                    4.7 |
| Transportation and Warehousing                                           | 48-49           |                                   12.0 |                             73.7 |                               73.1 |                                                    4.1 |
| Accommodation and Food Services                                          | 72              |                                   12.3 |                             78.8 |                               72.1 |                                                    3.1 |
| Utilities                                                                | 22              |                                    4.6 |                             66.2 |                               71.2 |                                                    2.2 |
| Professional, Scientific, and Technical Services                         | 54              |                                    0.7 |                             73.0 |                               71.1 |                                                    2.1 |
| Information                                                              | 51              |                                    2.5 |                             71.4 |                               71.0 |                                                    2.0 |
| Administrative and Support and Waste Management and Remediation Services | 56              |                                    9.6 |                             72.5 |                               70.9 |                                                    1.9 |
| Health Care and Social Assistance                                        | 62              |                                   23.5 |                             71.2 |                               70.5 |                                                    1.5 |
| Real Estate and Rental and Leasing                                       | 53              |                                    1.6 |                             67.5 |                               69.9 |                                                    0.9 |
| Other Services (except Public Administration)                            | 81              |                                    2.0 |                             66.2 |                               69.4 |                                                    0.4 |
| Retail Trade                                                             | 44-45           |                                    5.8 |                             61.8 |                               64.9 |                                                   -4.0 |
| Wholesale Trade                                                          | 42              |                                    3.4 |                             55.9 |                               64.8 |                                                   -4.1 |
| Construction                                                             | 23              |                                    4.8 |                             60.0 |                               64.6 |                                                   -4.4 |
| Manufacturing                                                            | 31-33           |                                   11.2 |                             44.7 |                               58.6 |                                                  -10.4 |


### Figure

The figure below shows the distribution of win probabilities from bootstrapping, shown as a box plot. The median of the boxplot is the given win probability in the table above, and the confidence interval is given by the boxplot whiskers which give the 95% confidence interval.

The carets indicate the percentage of elections that won in the given industry in the election dataset (the observed industry win rate) so a standarized win probability higher than the caret indicates that, when controlling for other factors that influence election outcome, the industry is easier to win than would be suggested by looking at just the industry success rate. Examples of such industries are Manufacturing (~14% higher standardized win probability than industry win rate), and Wholesale Trade (~10% higher).

Conversely, if the standardized probability is lower than then industry win rate, this suggests that the industry has a higher "inherent" difficulty than would be thought when looking at just the industry win rate. Examples of such sectors are Accommodation and Food Services (~8% lower standardized win probability than industry win rate).

![Industry differences](docs/gcomp_winprob_XGBoost.png)

The dotted line gives the win probability across all industries given as a weighted sum of the median win probabilities for each industry, weighted by the industry proportion in all elections. 

In general, it seems that the industries with the lowest observed win rates may have a lower inherent difficulty when controlling for other factors that influence election outcomes, and vice versa, industries with the highest observed winrates may be inherently harder when controlling for those same factors. The only industries where the observed winrate is lower than the overall win probability but the standardized win rate is higher than the observed winrate are Utilities and Other Services.

See additional analysis and critiques of the approach in this [Google Doc](https://docs.google.com/document/d/1Lqqyjd6rrg9wdLglbIX5ORfRwJgbsmGgaqrzT2W90w8/edit?usp=sharing)


### Some additional background

This began as a machine learning project on union election outcomes to try to learn what factors play the largest role in election success. With available datasets, I was originally interested in the extent to which representational spending by union locals impacts election outcomes using OLMS LM-2 filing data, but the resulting models showed weak relationship between spending and election success, so I focused on determining industry difficulty of unionizing instead.



## Project Design
The project proceeds in 3 steps
- **Ingestion**: Of 8 tables from the labordata website, keeping same schema
- **Labeling**: Of employers in each election. Label enough to give reasonable sample for modeling.
- **Transformation**: Joining raw data into a single flat view for machine learning models 
- **Modeling**: Feature engineering, model training, and analysis of models

Folder structure
```
union-elections-modeling/
├── union_elections_modeling/
│    ├── ingestion/
│    │    ├── common.py
│    │    ├── ingest_nlrb_elections.py
│    │    ├── ingest_union_crosswalk.py
│    │    └── ingest_union_finances.py
│    ├── transformations/
│    │    └── build_analytical_view.py
│    ├── labeling/
│    │    ├── app.py
│    │    ├── llm.py
│    │    ├── llm_pipeline.py
│    │    ├── sampler.py
│    │    ├── store.py
│    │    ├── naics_subsectors.json
│    │    └── static/
│    │         ├── index.html
│    │         └── naics_sectors.json
│    └── modeling/
│         ├── __init__.py
│         ├── data.py
│         ├── features.py
│         ├── train.py
│         └── predict.py
└── notebooks/
     ├── analysis.ipynb
     ├── eda.ipynb
     └── train_experiment.ipynb
```

## Requirements

- Python 3.13 (pinned in `.python-version`)
- [uv](https://docs.astral.sh/uv/)

Install the environment:

```bash
uv sync
```

## Example workflow to run model as docker container

The model pipeline (ColumnTransformer -> RandomForestClassifier) is pickled after `union_elections_modeling/modeling/train.py` and loaded by `union_elections_modeling/modeling/predict.py`
to run "predictions" on any new data. NOTE: since the model is intended to be an explanatory model and not a predictive one,
it includes "turnout" as a feature variable even though turnout would be known only after election. 

For model training, you first have to ingest all of the data and transform it. See sections below for what is happening in
each of those steps. In commands below, just listing what you should run to get to a final model deployment.

```bash
# Ingest all the data
uv run union_elections_modeling/ingestion/ingest_nlrb_elections.py
uv run union_elections_modeling/ingestion/ingest_union_finances.py
uv run union_elections_modeling/ingestion/ingest_union_crosswalk.py

# Transform data to a single view
uv run union_elections_modeling/transformations/build_analytical_view.py

# Label employers: Will take a very long time
uv run union_elections_modeling/labeling/llm_pipeline.py

# Train the model
uv run python union_elections_modeling/modeling/train.py

# Build Docker image and run it
docker build -t nlrb_elections_model .
docker run -it --rm -p 8080:8080 nlrb_elections_model:latest
```

## Ingestion: Starting data sources

### Data sources

The starting data source for this project is the labordata website: <https://labordata.bunkum.us/nlrb> and we use an LLM pipeline to assign an industry classification for each election 

Specifically, we ingest the following datasets (composed of multiple tables) into a DuckDB instance.
- **NLRB cases** — representation elections, results, filings, and participants
  from <https://labordata.bunkum.us/nlrb>
- **OLMS union finances** — LM-2/LM-3/LM-4 annual reports from
  <https://labordata.bunkum.us/opdr>
- **Union name crosswalk** — precomputed entity resolution from election union
  names to OLMS file numbers from
  <https://labordata.bunkum.us/union_names_crosswalk>
- **Employer industry labels** - Generated by LLM pipeline based on employer name, location, and description of the employees allowed to vote in the election.

### Typical workflow

Run the steps in this order. Every ingestion script is idempotent and replaces
only the tables it owns, so reruns are safe.

```bash
# 1. NLRB elections, filings, and participants (2010 onward by default)
uv run python union_elections_modeling/ingestion/ingest_nlrb_elections.py

# 2. OLMS union finance data (2010 onward by default)
uv run python union_elections_modeling/ingestion/ingest_union_finances.py

# 3. Union-name crosswalk
uv run python union_elections_modeling/ingestion/ingest_union_crosswalk.py

# 4. Build the analytical view
uv run python union_elections_modeling/transformations/build_analytical_view.py
```

All output goes to `data/union_elections.duckdb`.

### What gets created

| Object | Script | Rows / description |
|---|---|---|
| `election` | `ingest_nlrb_elections.py` | one row per election |
| `election_result` | `ingest_nlrb_elections.py` | one row per election result |
| `election_mode` | `ingest_nlrb_elections.py` | additional detail on elections from FOIA |
| `tally` | `ingest_nlrb_elections.py` | per-option vote counts, keyed by `election_id` |
| `voting_unit` | `ingest_nlrb_elections.py` | bargaining-unit descriptions, keyed by `case_number` (→ `filing`) |
| `sought_unit` | `ingest_nlrb_elections.py` | bargaining unit described in the petition (available before an election) |
| `filing` | `ingest_nlrb_elections.py` | all `RM`/`RC` cases, plus every case linked to an ingested election |
| `participant` | `ingest_nlrb_elections.py` | participants for the election-linked cases |
| `lm_data` | `ingest_union_finances.py` | one row per OLMS annual report |
| `ar_disbursements_total` | `ingest_union_finances.py` | disbursement breakdowns by category per LM-2 report  |
| `union_names_crosswalk` | `ingest_union_crosswalk.py` | union name → OLMS report name + parent union + `f_num` |
| `analytical_elections` | `build_analytical_view.py` | view joining elections to matched union finances and industry labels |
| `analytical_filings` | `build_analytical_view.py` | view of every closed `RM`/`RC` case (with or without an election) for industry classification / withdrawal rates |
| `employer_industry_labels` | `build_analytical_view.py` | view attaching each employer's industry label to its filings |

### Common options

Every ingestion script supports:

```bash
--db PATH          # target DuckDB file (default: data/union_elections.duckdb)
--workdir PATH     # keep downloaded CSVs instead of using a temp directory
--no-verify        # skip source row-count verification
--timeout SECONDS
--retries N
-v, --verbose
```

NLRB-specific:

```bash
--since 2010-01-01   # election-date cutoff (default)
--since all          # ingest every election in the source table
```

Finance-specific:

```bash
--since-year 2015    # earliest yr_covered to ingest (default: 2010)
```

Transformation-specific:

```bash
--db PATH            # database containing the source tables
--view NAME          # name of the view to create (default: analytical_elections)
```

## Labeling: Industry classification of elections using NAICS

The `union_elections_modeling/labeling/` folder assigns 2022 NAICS codes to employers using the
`analytical_filings` view, which includes closed cases that never reached an
election. That lets the labels be joined back to all closed filings to measure
a withdrawal rate by industry.

I was originally going to train a neural network or transformer model to try to predict 
industry based on name and description of voting/bargaining unit, but given that
names can be somewhat arbitrary, and the voting unit does not always completely give the
appropriate industry, decided to just make a pipeline that queries LLMs directly to give a 
prediction for best NAICS industry code, and associated probability. Like a mini-RAG model by 
supplying the query with the name of the employer, year of NLRB filing, location of filing,
description of voting unit, and the 20 or 96 NAICS classifications to be classified into.

Labels are stored in `llm_naics_labels`, with each employer's top-2 two-digit sectors and top-2
three-digit subsectors (plus probabilities, the query text, and token usage).

- `union_elections_modeling/labeling/llm_pipeline.py` batch-classifies unique employers that have a
  `unit_description` (voting unit or petitioned `sought_unit`) and writes
  incrementally (resumable, token totals printed at the end). Each run randomly
  samples employers that are still unlabeled, so `--limit` batches are
  representative rather than always taking the same rows:

```bash
uv run python union_elections_modeling/labeling/llm_pipeline.py --limit 20   # random test batch
uv run python union_elections_modeling/labeling/llm_pipeline.py              # all unlabeled employers
```

- `union_elections_modeling/labeling/app.py` is a local web UI for reviewing/correcting labels:

```bash
uv run python union_elections_modeling/labeling/app.py
# open http://127.0.0.1:8000/
```

See `union_elections_modeling/labeling/README.md` for details.

## Transformation: Building flat table for modeling

`analytical_elections` contains one row per completed `RC`/`RM` case that
reached an election, plus the matched finance report. Only filings with a
`date_closed` and at least one election are included; earlier elections for the
same case are dropped.
The union name used for finance matching comes from the primary union
`participant`, and a report is kept only when its coverage
period (`pd_covered_from` to `pd_covered_to`) contains the election date.

It includes:

- Filing and election fields relevant to modeling.
- **Vote totals from `tally`:** `votes_for_union` (the union option) and
  `votes_against` (the `'No union'` option). Elections whose tally has more
  than two options (contested multi-union ballots) or only a `'No union'`
  option are excluded, along with their filings. Elections whose tally total
  exceeds the election's `unit_size` (more votes than eligible voters) are
  also excluded — this is the rule that flagged the multi-unit cases where
  separate unit results appear to have been counted together or duplicated in
  the source. In the current 2010+ snapshot it removes 112 filings.
- **`voting_unit_description`:** the bargaining-unit description text for the
  case, taken from `voting_unit`. A filing usually has a single unit; for the
  ~1% of filings with several units (multiple locations or crafts of one
  employer) the distinct descriptions are concatenated, ordered by `unit_id`.
  This is intended as text input for industry classification.
- **`naics_2`, `naics_3`, `llm_to_naics`:** the employer's predicted 2022 NAICS
  2- and 3-digit codes (JSON arrays of `{code,title,probability}`) and the LLM
  that produced them, joined from `llm_naics_labels` on `employer_name`. These
  are `NULL` until the employer has been labeled; because they are joined into
  the view, new labels appear without rebuilding it.
- `lm_data` and `ar_disbursements_total` finance fields. The disbursement
  measure is `lm_data.ttl_disbursements`, the total reported on the filing.
  The itemized `ar_disbursements_total` categories are partial and reconcile
  with that total in only a minority of reports, so they are not summed.
- The resolved `election_union_name`, `pred_union_name`, and `pred_f_num`
  diagnostics, so matches can be audited.
- Additional feature columns to be tested in the future.
- `more_than_one_election`: boolean flag set when the case had more than one
  election in the source data (only the latest is retained in the view).

Example query:

```bash
uv run python - <<'PY'
import duckdb

con = duckdb.connect("data/union_elections.duckdb", read_only=True)
print(
    con.execute(
        """
        SELECT case_type, count(*) AS n,
               count(*) FILTER (WHERE rpt_id IS NOT NULL) AS with_finance
        FROM analytical_elections
        GROUP BY 1
        ORDER BY 2 DESC
        """
    ).fetchall()
)
PY
```

### `analytical_filings`

This view keeps **every** closed `RM`/`RC` filing, including cases that never
reached an election, so case withdrawal rates can be measured across industry. 

It contains one row per filing with:

- `case_number`, `case_type`, `employer_name` (from `filing.name`), `city`,
  `state`, `date_filed`, `date_closed`, `reason_closed`.
- `has_election` (`true` when the case had at least one election),
  `election_date`, and `election_id`.
- `unit_description` and `description_source`: the best available bargaining-unit
  text. It prefers the voting unit tied to the **most recent election**
  (`description_source = 'voting_unit'`); when there is no usable election
  description it falls back to the unit described in the petition
  (`sought_unit.unit_sought`, `description_source = 'sought_unit'`). Only a
  small number of filings have neither, in which case both are `NULL`.
- `voting_unit_id` and `unit_id`, from the most recent election's voting unit
  when one exists.

Use `reason_closed` to identify withdrawals (e.g. `Withdrawal Non-adjusted` /
`Withdrawal Adjusted`) against the full set of closed cases as the denominator.
The industry label (keyed by `employer_name`) can be joined back here to compute
a withdrawal rate by industry.

### `employer_industry_labels`

This view attaches each employer's label to every filing it has:

```sql
SELECT employer_name, naics_2, naics_3, case_number, date_filed, city, state
FROM employer_industry_labels
```

It is one row per labeled employer and `case_number`, so `employer_name`
repeats for employers with multiple cases. Use `llm_naics_labels` directly when
you need one row per employer. It is only created when `llm_naics_labels` has
been built; the build script logs and skips it otherwise.

## Modeling

The `union_elections_modeling/modeling/` package contains:

| File | Purpose |
|---|---|
| `union_elections_modeling/modeling/data.py` | Loads the view, filters it, and adds the regression/classification targets. |
| `union_elections_modeling/modeling/features.py` | Derives feature columns and builds the preprocessing (scaling/one-hot) pipeline. |
| `union_elections_modeling/modeling/train.py` | Trains the linear, logistic, and random forest models. |
| `union_elections_modeling/modeling/predict.py` | FastAPI app that serves the pickled random forest model. |
| `notebooks/eda.ipynb` | Loads `analytical_elections` and profiles target variable, missingness, union finances, and election features. |
| `notebooks/train_experiment.ipynb` | Tests various machine learning models to determine which model is best. |

Train the models:

```bash
uv run python union_elections_modeling/modeling/train.py
```

## Notes and caveats

- `election_mode` is still ingested but is not used by `analytical_elections`.
- `voting_unit` is not 1:1 with `filing`: a filing can have several bargaining
  units (multiple locations or crafts). `analytical_elections` keeps one row
  per filing, concatenates the units' descriptions, and excludes elections
  whose tally is impossible (votes > `unit_size`).
- `ar_disbursements_total` is effectively LM-2-only. For LM-3/LM-4 unions, use
  `lm_data.ttl_disbursements`.
- The `filing` table contains every `RM`/`RC` case filed since the cutoff plus
  every case linked to an ingested election; `participant` remains limited to
  the election-linked cases. Neither is the full NLRB universe (e.g. unfair
  labor practice cases are excluded).
- `archive/` contains the earlier nlrb.gov spreadsheet scraper and is not part
  of the current pipeline.
