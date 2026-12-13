import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
import xgboost as xgb
from xgboost import XGBRegressor
from pathlib import Path
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip().str.replace(" ", "_").str.lower()
    return df


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate columns and add error checking"""
    selected_columns = [
        "timestamp",
        "event_type",
        "event_subtype",
        "amount",
        "amount_unit",
    ]
    missing_columns = [col for col in selected_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing columns in the DataFrame: {missing_columns}")
    if len(set(selected_columns)) != len(selected_columns):
        raise ValueError("Duplicated Columns in the selected_column list")
    new_df = df[selected_columns]
    return new_df


def filter_formula(
    df: pd.DataFrame, start_datetime: None | str = None, end_datetime: str | None = None
) -> pd.DataFrame:
    """Return formula and expressed-milk volumes within an optional date range."""
    mask = (
        df["event_type"].eq("feeding")
        # df["amount_unit"].eq("oz")
        # & df["event_subtype"].isin(["Formula", "Expressed"])
    )
    if start_datetime is not None:
        mask &= df["timestamp"].ge(pd.Timestamp(start_datetime))
    if end_datetime is not None:
        mask &= df["timestamp"].lt(pd.Timestamp(end_datetime))
    return (
        df.loc[
            mask, ["timestamp", "amount", "event_subtype", "event_type", "amount_unit"]
        ]
        .set_index("timestamp")
        .sort_index(kind="stable")
        .rename(columns={"amount": "formula_vol"})
    )


def _day_features(df: pd.DataFrame) -> pd.DataFrame:
    """Get Day Features"""
    dfx = df.copy()
    dfx["hour"] = dfx.index.hour
    dfx["month"] = dfx.index.month
    dfx["day"] = dfx.index.day
    dfx["period"] = np.where((dfx["hour"] >= 19) | (dfx["hour"] < 6), "night", "day")

    is_am = dfx["hour"].lt(12)
    dfx["day_"] = (is_am).astype(int)
    dfx["night"] = (~is_am).astype(int)

    return dfx


def _hour_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate Hour features"""
    dfx = df.copy()
    hour = dfx.index.hour + dfx.index.minute / 60
    angle = 2 * np.pi * hour / 24
    dfx["hour_sin"] = np.sin(angle)
    dfx["hour_cos"] = np.cos(angle)

    return dfx


def _baby_age_feature(
    df: pd.DataFrame, birth_date: datetime = pd.Timestamp("2022-02-09")
):
    dfx = df.copy()
    dfx["baby_age_days"] = (dfx.index.normalize() - birth_date.normalize()).days
    return dfx


def _rolling_mean_features(df: pd.DataFrame, window_sizes: list = [3, 5]):
    """Calculate Rolling Average of features"""
    dfx = df.copy()
    for window in window_sizes:
        dfx[f"rolling_mean_{window}"] = (
            dfx["formula_vol"].rolling(window, min_periods=1).mean()
        )
        dfx[f"rolling_mean_{window}_interval"] = (
            dfx["previous_interval_min"].rolling(window, min_periods=1).mean()
        )
    return dfx


def feature_creation(df):
    """Create Features for Model Build"""

    dfx = df.copy()
    timestamps = dfx.index.to_series()

    dfx["previous_interval_min"] = timestamps.diff().dt.total_seconds() / 60
    dfx["previous_quantity"] = dfx["formula_vol"].shift(1)
    dfx["next_feeding_time"] = timestamps.shift(-1)
    dfx["target_interval_min"] = (
        timestamps.shift(-1) - timestamps
    ).dt.total_seconds() / 60
    dfx["target_quantity"] = dfx["formula_vol"].shift(-1)

    df_age = _baby_age_feature(dfx)
    df_day = _day_features(df_age)
    df_roll = _rolling_mean_features(df_day)
    df_hour = _hour_features(df_roll)

    return df_hour
