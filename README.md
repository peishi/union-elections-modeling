# NLRB Elections Modeling

This project aims to quantify differences in union election win probabilities by the industry in which the election is happening.

It uses National Labor Relations Board (NLRB) union election data from 2010 to present (compiled by [labordata](https://labordata.bunkum.us/nlrb)) and an LLM pipeline which classifies each NLRB filing into an industry. Machine learning models are built on the election data to control for factors that might affect elections independent of industry like state (different state laws) and year (time varying trend). The industry difficulty is calculated using G-computation on the resulting models, which gives a comparable metric across models. 

## Main Results

The table below shows the standardized win probability for industries that appeared in elections a sufficient number of times to be included. Standardization allows comparison of industries with different observed election characteristics that affect outcome like the state, year of election, representational spending by the union local, size of proposed unit, etc.

For each industry, the calculation takes a trained machine learning model and then asks "what would the model-predicted win probability be if all elections were held in that industry instead?" The mean win probability across these counterfactual elections is the standardized win probability. 

![Standardized win rates table](docs/images/table.png)

See the raw data at [`docs/std_win_rates_table.csv`](docs/std_win_rates_table.csv)

Observed industry win rate is the percentage of elections won in the given industry. The _%Δ vs. observed industry win rate_ tells you how different the standardized win probability is from the unstandardized observed rate. 

A negative value means that, when controlling for other election variables, the industry has a lower win probability than would be suggested by the observed win rate alone. For example, Accommodation and Food Services has a ~7% lower win probability when standardized. Conversely, Manufacturing as a ~14% higher win probabality when standardized.

However, the absolute "difficulty" is given as a percentage difference from the overall win probability across all industries. This overall win probability is 69%. So we can say that, for example, Educational Services has a 14.5 % points higher win probability compared to the overall win probability. And Manufacturing has a 10.4% lower win probability than the overall probability, despite the standardized value being higher than the observed industry value alone.

These values are plotted in the figure in the following section.

### Confidence interval of standardized win probabilities

The figure below shows the distribution of standardized win probabilities from bootstrapping as a box plot. Distributions obtained from 500 bootstrap samples. The median of the boxplot is the win probability in the table above, and the 95% confidence interval is given by the boxplot whiskers.

The carets indicate observed industry win rate, and the dashed horizontal line gives the overall win probability.

![Industry differences](docs/images/gcomp_winprob_XGBoost.png)

In general, it seems that the industries with the lowest observed win rates have higher win probabilities when standardizing by other election covariates and, vice versa, industries with the highest observed win rates have lower win probabilities when standardizing by those same factors.

### Important caveats

#### No causation
G-computation is a technique from causal inference, but here it should not be taken as a measure of causality since the implied question would be ill-posed: "How does putting a union election into an arbitrary industry change the election win probability?" Each union election is fixed in an industry from the start, and we cannot apply industry as a treatment. Therefore, the computation is an extrapolation to election and industry combinations that never occur. However, the goal is to obtain a measure that can be compared across various models, and to try to isolate the relationship between industry and election outcome.

#### Data not included in NLRB elections
There are inherent limitations in NLRB election data since the NLRB governs only private sector union campaigns. It does not govern public employee unions, or unions at transportation companies covered by the Railway Labor Act. There is also scant data on unions that are voluntarily recognized by employers which would not show up in this election dataset. If there are industry differences in rates of voluntary union recognition by employers, then the differences in win probabilities will exaggerate industry difficulty for those where only difficult campaigns go to an NLRB election.

#### Changing unionization strategy
Another important factor biasing the sample is a long term trend of fewer elections with higher success rates that researchers have [noted](https://ericdirnbach.medium.com/union-election-wins-decrease-again-in-2026-6f61835179d1) and interpreted as union strategy focusing attention on fewer workplaces for higher chances of winning. This means that the existing data is biased by union strategy. If this strategy has applied only to specific but not all industries, then this likely distorts the differences between industries in standardized win probability. However, if the strategy was implemented after 2010, since election year is a covariate in the models, controlling for year may result in an adjusted win probability that partially reflects industry differences when accounting for the strategy.

#### Turnout included as a model variable
In typical election modeling, turnout is considered part of the outcome that is only known afterwards, so including it as a model variable is considered inappropriate. However, in my understanding of union campaigns, given that most unit sizes are reasonable (within the dataset, 92% of elections are for units of 150 people or fewer), organizers are often aware of how many people they need to reach and target their efforts at a known set of voters. Of course, actual turnout can't be known until after the election, but turnout can be influenced to a greater degree in union elections, especially in small units, than in typical candidate elections for public office with voters on the order of thousands and millions. For this reason, I wanted to include turnout in the machine learning models to see the degree it affects outcomes, partly as a proxy for organizer effort. 

In any case, when comparing standardized win probabilities with and without turnout included as a variable, the order of industries by standardized win probability did not change, with most industries staying within 1-2% points of the original value. Some industries shifted by ~2-3% points. You can compare the differences by looking at [`docs/images/gcomp_winprob_XGBoost_withoutturnout.png`](docs/images/gcomp_winprob_XGBoost_withoutturnout.png). 

One potential reason might be that longer campaigns which might be associated with greater turnout also give employers more time for union-busting tactics, so the overall relationship between turnout and election success is weak. In fact, in the linear models, turnout had negative impact on both the net vote margin and the log odds of success.

#### Unfair Labor Practice (ULP) filings by union (or by employer) prior to election not included

We exclude these as a feature in the election modeling because they partly reflect the intrinsic difficulty of a given industry. Of course there _may_ be industry differences in how often unions file ULPs during campaigns, but assuming differences in union filing practices are smaller than the differences between employers that actually engaging in unfair practices interfering in elections that result in ULPs, I do not want to include it as a feature when standardizing the win probabilities to avoid removing some of the "intrinsic" difficulty that I am trying to capture.

### Other relevant background

This began as a machine learning project on union election outcomes to try to learn what factors play the largest role in election success. With available datasets, I was originally interested in the extent to which representational spending by union locals impacts election outcomes using OLMS LM-2 filing data, but the resulting models showed weak relationship between spending and election success, so I focused on determining industry difficulty of unionizing instead.

### Work in progress

- I plan to write up more detailed notes analyzing model covariates soon. For now, if interested, feel free to poke around [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb). There might also be figures that interest you in the exploratory data analysis [notebook](notebooks/eda.ipynb).
- Counting number of positions titled "organizer" using officer names from https://labordata.bunkum.us/opdr/ar_disbursements_emp_off
and summing their representational spending both at local and parent union level as better measure of effort at organizing new unions.
- Including labor market tightness by year as a covariate
- A mixed effects/hierarchical model with time as a separate function fit.
- Including rate of petition withdrawal by industry. Already have withdrawn petitions ingested. Just need to label industry of those employers and include as a feature.

## Project Design
The project proceeds in the following order:
- **Ingestion**: Of 8 tables from the labordata website, keeping same schema
- **Labeling**: Of employers in each election. Label enough to give reasonable sample for modeling.
- **Transformation**: Joining raw data into a single flat view for machine learning models 
- **Modeling**: Loading data, feature engineering, model training.
- **Analysis**: Calculating standardized win probabilities by industry, bootstrapping, comparing model coefficients, etc.
- **Dashboarding**: Loading the data into PowerBI, modeling, and building interactive data visualization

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
│    ├── modeling/
│    │     ├── __init__.py
│    │     ├── data.py
│    │     ├── features.py
│    │     ├── train.py
│    │     └── predict.py
│    └── powerbi/
└── notebooks/
     ├── analysis.ipynb
     ├── eda.ipynb
     └── train_experiment.ipynb
```

## Requirements

- Python 3.13
- [uv](https://docs.astral.sh/uv/)

Install the environment:

```bash
uv sync
```

## Example workflow to obtaining a model run in a Docker container

The model pipeline is pickled after `union_elections_modeling/modeling/train.py` and loaded by `union_elections_modeling/modeling/predict.py`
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

# Label employers: Will take a very long time. Several hours depending on model chosen
# Add --limit <N> to label only N employers
uv run union_elections_modeling/labeling/llm_pipeline.py

# Train the model
uv run python union_elections_modeling/modeling/train.py

# Build Docker image and run it
docker build -t nlrb_elections_model .
docker run -it --rm -p 8080:8080 nlrb_elections_model:latest
```

## Ingestion: Starting data sources
<details>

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

</details>

## Labeling: Industry classification of elections using NAICS

The `union_elections_modeling/labeling/` folder contains the LLM pipeline for assigning 
2022 NAICS codes to employers. Queries unique employer names from set of all NLRB filings, 
including for closed cases that never reached an election. 

I was originally going to train a neural network or transformer model to try to predict 
industry based on name and description of voting/bargaining unit, but given that
names can be somewhat arbitrary, and there's no good training data, decided to just make 
a pipeline that queries LLMs directly. 

The query supplies the name of the employer, year of NLRB filing, location of filing,
description of voting unit, and the 20 (NAICS 2 digit) or 96 (NAICS 3 digit) classifications.
Models also returned a confidence score for each label, and only labels with confidence >0.8 were included in modeling dataset.
Overall, around 72% of labels meet the 0.8 confidence threshold.

Labels are stored in `llm_naics_labels`, with each employer's top 2 two-digit sectors and top 2
three-digit subsectors (plus probabilities, the query text, and token usage).

Breakdown of source of industry labels:

| Model | Employers Labeled | Employers >0.8 confidence |
|---|---|---|
| gemini-decision-1          | 5824 | 4231 |
| muse-spark-1.3-contributor | 5762 | 4160 |
| gemini-4-argon             | 5040 | 3643 |


`union_elections_modeling/labeling/llm_pipeline.py` batch-classifies unique employers that have a
`unit_description` (voting unit or the sought unit on the petition) and writes
incrementally. Each run randomly samples employers that are still unlabeled, 
so `--limit` batches are representative.

### Options

```bash
--limit 20                  # random test batch
--overwrite                 # replace labels
--naics2-only               # 2-digit sectors only
--model muse-spark          # model choice
--election {without|with}   # only filings with or without elections
```

See `union_elections_modeling/labeling/README.md` for more details.

## Transformation: Building flat table for modeling

`analytical_elections` contains one row per completed `RC`/`RM` case that
reached an election, plus the matched finance report. Only filings with a
`date_closed` and at least one election are included; earlier elections for the
same case are dropped.
The union name used for finance matching comes from the primary union
`participant`, and the report that closed most recently prior to the election is the one that is linked to the election row (`pd_covered_to` < `election_date`).

<details>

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

</details>

## Modeling

I tested out linear regression models (with various kinds of regularization: Ridge, Lasso, ElasticNet), logistic regression, random forest classifiers, and gradient boosted tree classifiers (XGBoost).

For the linear regression, the target variable was the margin of victory, given by: $\frac{\text{votes for} - \text{votes against}}{\text{total votes}}$

For the classifiers, the target variable is election success, which for NLRB elections is simple majority: votes for > votes against := success

The model results are summarized in the table below. See the [`notebooks/train_experiment.ipynb`](notebooks/train_experiment.ipynb) for parameter tuning figures. Overall, the models do quite poorly, but seem to explain enough variance for industry comparisons to make sense?

| Model | Metric (Test Dataset) | Hyperparameters |
|---|---|---|
| `ElasticNet` | RMSE: 0.504 <br> $R^2$ = 0.151 | $\alpha$ = 0.0013 <br> $L_1$ ratio = 0.10 |
| `LogisticRegression` | ROC AUC = 0.689 | C = 1.668 | 
| `RandomForestClassifier` | ROC AUC = 0.724 | `max_depth` = 20 <br> `min_samples_leaf` = 1 <br> `n_estimators` = 185 |
| `xgboost.Booster` | ROC AUC = 0.712 | `eta` = 0.045 <br> `max_depth` = 15 <br> `min_child_weight` = 1 <br> `num_boost_round` = 130 |

The files inside the modeling folder:

| File | Purpose |
|---|---|
| `union_elections_modeling/modeling/data.py` | Loads the view, filters it, and adds the regression/classification targets. |
| `union_elections_modeling/modeling/features.py` | Derives feature columns and builds the preprocessing (standard scaling/one-hot) pipeline. |
| `union_elections_modeling/modeling/train.py` | Trains the linear, logistic, random forest, and gradient boosted tree models. |
| `union_elections_modeling/modeling/predict.py` | FastAPI app that serves the pickled model of choice. |
| `notebooks/eda.ipynb` | Loads `analytical_elections` and profiles target variable, missingness, union finances, and election features. |
| `notebooks/train_experiment.ipynb` | Tests various machine learning models to determine which model is best. |

Train the models:

```bash
uv run python union_elections_modeling/modeling/train.py
```

## Analysis

The `notebooks/analysis.ipynb` analyzes model coefficients, calculates standardized win probability and bootstrapped distributions.

### Dashboarding: PowerBI

I built (almost) the same data model that was created via `build_analytical_view.py` into PowerBI to
visualize trends and make some interactive charts.

The data model can be seen below:

![power bi data model](docs/images/powerbi_model.png)

The charts I made are below:

![power bi dash](docs/images/powerbi_dash.png)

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
 