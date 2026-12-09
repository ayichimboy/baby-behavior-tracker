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


def clean_column_names(df):
    df = df.copy()
    df.columns = df.columns.str.strip().str.replace(' ', '_').str.lower()  
    return df


def validate_data(df):
    """ Validate columns and add error checking"""
    selected_columns = ['timestamp', 
                        'event_type', 
                        'event_subtype', 
                        'amount',
                        'amount_unit', 
                        ]
    missing_columns = [col for col in selected_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing columns in the DataFrame: {missing_columns}")
    if len(set(selected_columns)) != len(selected_columns):
        raise ValueError("Duplicated Columns in the selected_column list")
    new_df = df[selected_columns]
    
    return new_df


def filter_formula(df, 
                   start_datetime=None, 
                   end_datetime=None):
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
        df.loc[mask, ["timestamp", "amount", "event_subtype", "event_type", "amount_unit"]]
        .set_index("timestamp")
        .sort_index(kind="stable")
        .rename(columns={"amount": "formula_vol"})
    )
    

def _day_features(df):
    dfx = df.copy()
    dfx["hour"] = dfx.index.hour
    dfx["month"] = dfx.index.month
    dfx["day"] = dfx.index.day
    
    dfx["period"] = np.where(
    (dfx["hour"] >= 19) |
    (dfx["hour"] < 6),
    "night",
    "day"
    )
    return dfx

def _hour_features(df):
    dfx = df.copy()
    hour = (
    dfx.index.hour
    + dfx.index.minute / 60
    )
    dfx["hour_sin"] = np.sin(
        2 * np.pi * hour / 24
    )
    dfx["hour_cos"] = np.cos(
        2 * np.pi * hour / 24
    )
    return dfx

def _baby_age_feature(df, birth_date=pd.Timestamp("2022-02-09")):
    dfx = df.copy()
    dfx["baby_age_days"] = (dfx.index.normalize() - birth_date.normalize()).days
    return dfx

def _rolling_mean_features(df, window_sizes=[3, 5]):
    dfx = df.copy()
    for window in window_sizes:
        dfx[f'rolling_mean_{window}'] = dfx['formula_vol'].rolling(window, min_periods=1).mean()
        dfx[f'rolling_mean_{window}_interval'] = dfx['previous_interval_min'].rolling(window, min_periods=1).mean()
    return dfx

def feature_creation(df):
    """ Create Features for Model Build"""
    
    dfx = df.copy()
    
    df_age = _baby_age_feature(dfx)
    df_day = _day_features(df_age)
    df_roll = _rolling_mean_features(df_day)
    df_hour = _hour_features(df_roll)
    
    timestamps = df_hour.index.to_series()
    df_hour["previous_interval_min"] = (
        timestamps.diff()
        .dt.total_seconds() / 60
    )
    df_hour["previous_quantity"] = df_hour["formula_vol"].shift(1)

    df_hour["next_feeding_time"] = (
        timestamps.shift(-1)
    )
    df_hour["target_interval_min"] = (
        (timestamps.shift(-1) - timestamps)
        .dt.total_seconds() / 60
    )
    df_hour["target_quantity"] = (
        df_hour["formula_vol"].shift(-1)
    )
    return df_hour

