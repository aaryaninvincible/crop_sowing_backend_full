import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)


# flot conversion 
def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# safe date parsing 
def parse_date_safe(date_str: Any) -> Optional[pd.Timestamp]:
    try:
        return pd.to_datetime(date_str, errors="coerce")
    except Exception:
        return None


# dict -> dataframe 
def dict_to_df(data: Dict[str, Any]) -> pd.DataFrame:
    if not isinstance(data, dict) or not data:
        raise ValueError("Input must be a non-empty dictionary")

    return pd.DataFrame([data])


# feature alignment 
def align_features(df: pd.DataFrame, expected_features: List[str]) -> pd.DataFrame:

    if df is None or df.empty:
        raise ValueError("Input dataframe is empty")

    df = df.copy()

    # Add missing columns
    for col in expected_features:
        if col not in df.columns:
            df[col] = 0

    # Maintain correct order
    df = df[expected_features]

    return df


# clean numeric value 
def clean_numeric(df: pd.DataFrame) -> pd.DataFrame:

    if df is None or df.empty:
        raise ValueError("Input dataframe is empty")

    df = df.copy()

    # Convert ALL columns safely to numeric
    df = df.apply(pd.to_numeric, errors="coerce")

    # Replace NaN with 0
    df = df.fillna(0)

    return df


# clip extreme value 
def clip_values(df: pd.DataFrame, min_val: float = -1000, max_val: float = 1000) -> pd.DataFrame:

    if df is None or df.empty:
        raise ValueError("Input dataframe is empty")

    df = df.copy()

    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        df[col] = df[col].clip(min_val, max_val)

    return df


# logging 
def log_info(message: str):
    logger.info(message)


def log_error(message: str):
    logger.error(message)


def log_warning(message: str):
    logger.warning(message)


def log_debug(message: str):
    logger.debug(message)


def log_critical(message: str):
    logger.critical(message)


def log_exception(message: str):
    logger.exception(message)