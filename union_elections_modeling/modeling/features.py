"""Preprocessing and feature column calculations on NLRB election and OLMS finance data.

Also feature column definition

Used as module to be called by train.py
"""
import pandas as pd
import numpy as np
import datetime

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

RAW_INPUTS = [
    # filing / election
    "case_type",
    "case_number",
    "date_filed",
    "election_date",
    "election_year",
    "state",
    "unit_size",
    "filing_number_of_eligible_voters",
    "total_votes",
    # union finance
    "members",
    "ttl_disbursements",
    "representational",
    "union_administration",
    "finance_aff_abbr",
    "naics_2_code"
]

CATEGORICAL_FEATURES = [
    "case_type",
    "election_year",
    "state",
    # "finance_aff_abbr",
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

# Columns the models actually consume. These are the raw inputs plus the
# derived columns calculated by ``derive_features``.
FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def finance_calc_cols(df: pd.DataFrame) -> pd.DataFrame:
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


def election_calc_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Election calculations: days from filing to election, turnout"""
    # Days to election
    df['days_to_election'] = (df['election_date'] - df['date_filed']).apply(
        lambda x: int( x / datetime.timedelta(days=1) ) if pd.notna(x) else x
    )
    invalid = df['days_to_election'] < 0
    df.loc[invalid, 'days_to_election'] = None
    df.loc[~invalid, 'log_days_to_election'] = np.log(df.loc[~invalid, 'days_to_election'] + 0.1)  # 0.1 day as buffer for 0s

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


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate the derived feature columns on the full dataset.

    These functions filter rows, so they must run on the whole DataFrame
    before the train/test split.
    """
    df = finance_calc_cols(df)
    df = election_calc_cols(df)
    return df


def preprocessor_pipeline(df: pd.DataFrame, drop_ref_level=None) -> Pipeline:
    """Encode already-derived features for modeling.

    Expects ``df`` to contain the columns in ``FEATURES`` (i.e. the output of
    ``derive_features``). Only scaling and one-hot encoding happen here, so the
    number of rows is preserved.

    Option for dropping a reference level to prevent issue with collinearity.
    df input to find most common category to drop as reference level
    """

    if drop_ref_level:
        ref_levels = [df[c].value_counts().idxmax() for c in CATEGORICAL_FEATURES]
    else:
        ref_levels = None

    ohe = OneHotEncoder(
        drop=ref_levels,
        min_frequency=20,  # levels with <20 rows -> "infrequent" bucket
        handle_unknown="infrequent_if_exist",
        sparse_output=False,
    )
    
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", ohe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline([
        ("encode", column_transformer),   # scale numeric + one-hot categorical
    ])