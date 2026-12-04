#!/usr/bin/env python3
"""Load the analytical election view and prepare modeling datasets.

Targets
-------
Classification
    ``success = reason_closed == "Certific. of Representative"``

Usage
-----
    uv run python modeling/training.py
"""

from __future__ import annotations

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction import DictVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV, LinearRegression, RidgeCV, LassoCV, ElasticNetCV
from sklearn.metrics import roc_auc_score, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

import json
import duckdb
import numpy as np
import pandas as pd
import datetime
import pickle

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = PROJECT_ROOT / "data" / "union_elections.duckdb"
VIEW_NAME = "analytical_elections"
SUCCESS_REASON = "Certific. of Representative"

# Candidate predictors.  Categorical columns are left as strings here; encoding
# is a modeling step.
FEATURES = [
    # filing / election
    "case_type",
    "election_year",
    "state",
    "unit_size",
    "turnout",
    "days_to_election",
    # union finance
    "log_members",
    "log_rep_per_mem",
    "log_admin_per_mem",
    "finance_aff_abbr",
    "naics_2_code"
]

CATEGORICAL_FEATURES = [
    "case_type",
    "election_year",
    "state",
    "finance_aff_abbr",
    "naics_2_code"
]

NUMERICAL_FEATURES = [
    "unit_size",
    "turnout",
    "days_to_election",
    "log_members",
    "log_rep_per_mem",
    "log_admin_per_mem"
]


def elections_data_pipeline() -> pd.DataFrame:
    """All steps from querying data to feature column calculations"""

    elections = dedupe_elections(load_view())
    elections = preprocess_filter_elections(elections)

    elections = calc_finance_cols(elections)
    elections = calc_election_cols(elections)

    return elections


def load_view(db_path: Path = DEFAULT_DB, view: str = VIEW_NAME) -> pd.DataFrame:
    """Read the analytical view into a DataFrame."""
    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        df = connection.execute(f'SELECT * FROM "{view}"').fetchdf()
        print(f"Loaded data has {len(df)} rows and {len(df.columns)} columns")
        return df
    finally:
        connection.close()


def dedupe_elections(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the view to one row per election.

    The view is already one row per election, but the finance join can rarely
    produce more than one row.  Prefer a row with a finance match.
    """
    df = (
        df.sort_values(["election_id", "rpt_id"], na_position="last")
        .drop_duplicates(subset="election_id", keep="first")
        .reset_index(drop=True)
    )
    print(f"Dropped duplicates by election id. Have {len(df)} rows")
    return df


def preprocess_filter_elections(df: pd.DataFrame) -> pd.DataFrame:
    """Remove elections that we don't want
    
    Should consider only single labor organization elections which is the vast majority.
    """
    relevant = df['ballot_type'].isin(['Single Labor Organization', 'Revised Single Labor Org'])
    print(f"Dropping {len(df) - sum(relevant)} rows where elections are not for single labor organization.")
    df = df[relevant]

    # Note that there are 2 cases with filing_status = 'Open' but with non-null date_closed. Include anyway.

    # Process the NAICS classification from LLMs
    def _parse(s):
        try:
            return json.loads(s)
        except (TypeError, ValueError):
            return None

    df["naics_2_parsed"] = df["naics_2"].map(_parse)
    df["naics_2_conf"] = df["naics_2_parsed"].map(
        lambda x: x[0]["probability"] if x else np.nan
    )
    df["naics_2_code"] = df["naics_2_parsed"].map(
        lambda x: x[0]["code"] if x else None
    )
    print(f"Only including rows where industry classification confidence >0.8")
    print(f"  There are {sum(df['naics_2_conf'] > 0.8)} rows meeting this criteria")
    # Include only those with confidence >0.8
    df = df[ df['naics_2_conf'] > 0.8 ]

    # NAs in vote cols are actually 0s
    vote_cols = ['votes_for_union', 'votes_against']
    df[vote_cols] = df[vote_cols].where(pd.notna(df[vote_cols]), 0)

    # Remove any rows where total votes is 0
    df['total_votes'] = df['votes_for_union'] + df['votes_against']
    print(f"Dropping {len(df) - sum(df['total_votes'] > 0)} rows where total votes is not >0.")
    df = df[df['total_votes'] > 0]

    print(f"Dropping {sum(df['ttl_disbursements'].isna())} rows where ttl_disbursements is null (no finance info)")
    df = df.dropna(subset=['ttl_disbursements'], axis=0)
    print(f"Dropping {sum(df['unit_size'].isna())} rows where unit_size is null (cannot calculate turnout)")
    df = df.dropna(subset=['unit_size'], axis=0)
    print(f"Dropping {sum(df['unit_size'].isna())} rows where members is null (cannot calculate per member spending)")
    df = df.dropna(subset=['members'], axis=0)

    return df


def calc_finance_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Calculated columns like spending per member by category
    
    Code the rows missing the spending data as zeros since they are smaller unions.
    Another idea is to calculate an average fraction of total disbursements the larger unions
    spend on representational and then just use that ratio for total of smaller unions
    """
    # Remove any zeros to prevent divide by zero
    nonzero = (df['ttl_disbursements'] != 0) & (df['members'] != 0)
    print(f"Dropping {sum(~nonzero)} rows where total disbursements or members is zero.")
    df = df[nonzero]

    # Log number of members
    df['log_members'] = np.log(df['members'])

    # Select rows where category breakdowns exist
    exist_by_cat = df[['representational', 'union_administration']].apply(
        lambda row: all([pd.notna(x) for x in row]), axis=1
    )
    fin_calc = df[exist_by_cat].copy()
    fin_calc['rep_per_mem'] = fin_calc['representational'] / fin_calc['members']
    fin_calc['admin_per_mem'] = fin_calc['union_administration'] / fin_calc['members']

    # Choosing cutoffs based on EDA of which unions are reporting spending at different levels
    cutoff_rep = fin_calc['rep_per_mem'] > 5000
    cutoff_admin = fin_calc['admin_per_mem'] > 10000
    fin_calc = fin_calc[ (~cutoff_rep) & (~cutoff_admin) ]

    # Calculate a median representational or administrative spending as fraction of total spending to use for smaller locals which do not report by category
    med_rep_frac = np.median(fin_calc['representational'] / fin_calc['ttl_disbursements'])
    med_admin_frac = np.median(fin_calc['union_administration'] / fin_calc['ttl_disbursements'])

    # Impute the value by using the median times the total disbursements
    no_fin_cat = df[~exist_by_cat].copy()
    no_fin_cat['rep_per_mem'] = no_fin_cat['ttl_disbursements'] * med_rep_frac / no_fin_cat['members']
    no_fin_cat['admin_per_mem'] = no_fin_cat['ttl_disbursements'] * med_admin_frac / no_fin_cat['members']

    all_fin = pd.concat([fin_calc, no_fin_cat], axis=0)
    
    # Take log to get better fit. Add 1 to prevent log blowing up. Means error of $1/mem of spending which is negligible.
    all_fin['log_rep_per_mem'] = np.log(all_fin['rep_per_mem'] + 1)
    all_fin['log_admin_per_mem'] = np.log(all_fin['admin_per_mem'] + 1)

    # Merge to original
    cols_to_merge = ['log_rep_per_mem', 'log_admin_per_mem', 'case_number']
    df = df.merge(all_fin[cols_to_merge], how='left', on='case_number')

    df = df.dropna(subset=cols_to_merge, axis=0)

    return df


def calc_election_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Election calculations: days from filing to election, turnout"""
    # Days to election
    df['days_to_election'] = (df['election_date'] - df['date_filed']).apply(
        lambda x: int( x / datetime.timedelta(days=1) ) if pd.notna(x) else x
    )
    invalid = df['days_to_election'] < 0
    df.loc[invalid, 'days_to_election'] = None
    df.loc[~invalid, 'log_days_to_election'] = np.log(df.loc[~invalid, 'days_to_election'] + 0.1)  # 0.1 day as buffer for 0s

    df['election_year'] = df['election_date'].dt.year.astype('str')

    # Turnout
    # Drop rows where eligible != unit size then otherwise use unit size for divisor.
    mismatch = df[['unit_size', 'filing_number_of_eligible_voters']].apply(
        lambda x: x['unit_size'] != x['filing_number_of_eligible_voters'] if all(x.notna()) else False, axis=1
    )
    df = df[~mismatch]
    nonzero = df['unit_size'] > 0
    df.loc[nonzero, 'turnout'] = df.loc[nonzero, 'total_votes'] / df.loc[nonzero, 'unit_size']
    invalid = df['turnout'] > 1.0
    df.loc[invalid, 'turnout'] = None

    df = df.dropna(subset=['turnout', 'days_to_election'], axis=0)

    return df


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add the regression and classification targets."""
    df = df.copy()

    df["net_margin"] = (df["votes_for_union"] - df["votes_against"]) / df["total_votes"]

    df["success"] = (
        df["reason_closed"]
        .map(lambda value: pd.NA if pd.isna(value) else int(value == SUCCESS_REASON))
        .astype("Int64")
    )
    return df


def regression_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Feature frame and ``vote_ratio`` target, dropping undefined."""
    data = add_targets(df).dropna(subset=["net_margin"])
    return data[FEATURES + ["net_margin"]].copy()


def classification_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Feature frame and binary ``success`` target."""
    data = add_targets(df).dropna(subset=["success"])
    return data[FEATURES + ["success"]].copy()


def preprocessor_pipeline(df_train, drop_ref_level=True) -> ColumnTransformer:
    """Same preprocessor for all models
    
    Dropping a reference level to prevent issue with collinearity
    """

    if drop_ref_level:
        ref_levels = [df_train[c].value_counts().idxmax() for c in CATEGORICAL_FEATURES]
    else:
        ref_levels = None

    ohe = OneHotEncoder(
        drop=ref_levels,
        min_frequency=10,  # levels with <20 rows -> "infrequent" bucket
        handle_unknown="infrequent_if_exist",
        sparse_output=False,
    )
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", ohe, CATEGORICAL_FEATURES),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def train_random_forest(data_clf: pd.DataFrame, drop_ref_level=False) -> Pipeline:
    """Only test, train split since validation was used in notebook portion
    
    Return model pipeline
    """
    print("\nTraining random forest classifier on election outcome...")
    df_train, df_test = train_test_split(data_clf, test_size=0.2, random_state=1)

    y_train = df_train['success']
    y_test = df_test['success']

    X_train, X_test = df_train[FEATURES], df_test[FEATURES]

    print(f"Test: {len(X_test)} rows, Train: {len(X_train)} rows")

    # Based on parameter tuning in training.ipynb, below are the best parameters
    max_depth = 20
    min_samples_leaf = 1
    n = 185

    pipeline = Pipeline([
        ("preprocess", preprocessor_pipeline(df_train, drop_ref_level=drop_ref_level)),
        ("model", RandomForestClassifier(
            n_estimators=n,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=1
        ))
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred)

    print(f"With max_depth: {max_depth}, min_samples_leaf: {min_samples_leaf}, and n_estimators: {n}")
    print(f"ROC AUC with full training data on test dataset is {auc:.6f}")

    return pipeline


def train_logistic_regression(df: pd.DataFrame, drop_ref_level=True) -> Pipeline:
    """Logistic regression based on parameter tuning from notebook"""
    print("\nTraining logistic classification of election outcome...")
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=1)

    y_train =  df_train['success'].values
    y_test = df_test['success'].values

    X_train, X_test = df_train[FEATURES], df_test[FEATURES]

    C = 1E-1  # Best value from testing in training.ipynb

    Cs = np.logspace(-2, 2, 10)
    pipeline = Pipeline([
        ("preprocess", preprocessor_pipeline(df_train, drop_ref_level=drop_ref_level)),
        ("model", LogisticRegressionCV(
            Cs=Cs,
            solver='liblinear',
            cv=5,
            max_iter=10000
        ))
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred)
    print(f"ROC AUC with full training data on test data: {auc:.2f}")

    return pipeline


def train_linear_regression(df: pd.DataFrame, drop_ref_level=True, select_model=None) -> Pipeline:
    """Regularized training of linear models"""
    print("\nTraining linear regression on vote margin...")
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=1)

    y_train =  df_train['net_margin'].values
    y_test = df_test['net_margin'].values

    alphas = np.logspace(-3, 3, 50)
    models = {
        "Linear": Pipeline([
            ("preprocess", preprocessor_pipeline(df_train, drop_ref_level=drop_ref_level)),
            ("model", LinearRegression()),
        ]),
        "Ridge": Pipeline([
            ("preprocess", preprocessor_pipeline(df_train, drop_ref_level=drop_ref_level)),
            ("model", RidgeCV(alphas=alphas, cv=5)),
        ]),
        "Lasso": Pipeline([
            ("preprocess", preprocessor_pipeline(df_train, drop_ref_level=drop_ref_level)),
            ("model", LassoCV(alphas=alphas, cv=5, max_iter=10000)),
        ]),
        "ElasticNet": Pipeline([
            ("preprocess", preprocessor_pipeline(df_train, drop_ref_level=drop_ref_level)),
            ("model", ElasticNetCV(l1_ratio=[.1, .5, .7, .9, .95, 1],
                                alphas=alphas, cv=5, max_iter=10000)),
        ]),
    }

    if select_model:
        print(f"Selecting specific linear mode: {select_model}")
        if not models.get(select_model):
            raise(f"No linear model found with name: {select_model}")
        models = {select_model: models.get(select_model)}

    model_choice = {"pipeline": None, "r2": 0, "rmse": np.inf}
    for name, pipe in models.items():
        pipe.fit(df_train[FEATURES], y_train)
        pred = pipe.predict(df_test[FEATURES])
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)
        est = pipe.named_steps["model"]
        print(f"{name:10s} RMSE: {rmse:.4f}  R^2: {r2:.4f}"
            + (f"  alpha: {est.alpha_:.4f}  " if name != "Linear" else "")
            + (f"  l1_ratio: {est.l1_ratio_}" if name == "ElasticNet" else "")
        )
        if rmse < model_choice['rmse']:
            model_choice = {
                "name": name,
                "pipeline": pipe,
                "r2": r2,
                "rmse": rmse
            }
    print(f"Linear model selected is {model_choice['name']}")

    return model_choice["pipeline"]


def save_model(filename, pipeline: Pipeline) -> None:
    """"""
    with open(filename, 'wb') as f_out:
        pickle.dump(pipeline, f_out)

    print(f"Model saved to {Path(filename).resolve()}")


def main() -> int:

    elections = elections_data_pipeline()

    data_reg = regression_dataset(elections)
    data_clf = classification_dataset(elections)

    print("\nFeature columns:", ", ".join(FEATURES))
    print("\nCategorical columns:", ", ".join(CATEGORICAL_FEATURES), "\n")

    # pipeline = train_linear_regression(data_reg)

    # pipeline = train_random_forest(data_clf)
    # filename = PROJECT_ROOT / "data" / "random_forest_model.bin"
    # save_model(filename, pipeline)

    train_logistic_regression(data_clf)
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
