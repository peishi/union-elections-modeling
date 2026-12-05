"""Classification and regression datasets with filtering
"""
import json
import duckdb
import pandas as pd
import numpy as np

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = PROJECT_ROOT / "data" / "union_elections.duckdb"
VIEW_NAME = "analytical_elections"
SUCCESS_REASON = "Certific. of Representative"
LABEL_CONFIDENCE_THRESHOLD = 0.8

CLF_TARGET = "success"
REG_TARGET = "net_margin"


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


def parse_filter_view(df: pd.DataFrame) -> pd.DataFrame:
    """Remove elections that we don't want
    
    Should consider only single labor organization elections which is the vast majority.
    """
    single_org = df['ballot_type'].isin(['Single Labor Organization', 'Revised Single Labor Org'])
    print(f"Dropping {len(df) - sum(single_org)} rows where elections are not for single labor organization.")
    df = df[single_org]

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
    df = df[ df['naics_2_conf'] > LABEL_CONFIDENCE_THRESHOLD ]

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


def build_basic_dataset() -> pd.DataFrame:
    """Data flow for all datasets"""
    df = load_view()
    df = dedupe_elections(df)
    df = parse_filter_view(df)
    return df


def build_regression_dataset() -> pd.DataFrame:
    """Feature frame and ``vote_ratio`` target, dropping undefined."""
    data = build_basic_dataset()
    data = add_targets(data).dropna(subset=["net_margin"])
    return data.copy()


def build_classification_dataset() -> pd.DataFrame:
    """Feature frame and binary ``success`` target."""
    data = build_basic_dataset()
    data = add_targets(data).dropna(subset=["success"])
    return data.copy()


