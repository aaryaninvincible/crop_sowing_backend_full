import pandas as pd
import os
import logging
from typing import Optional, List

logger = logging.getLogger(__name__)


# loading single csv
def load_csv(file_path: str) -> Optional[pd.DataFrame]:

    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    try:
        df = pd.read_csv(file_path, low_memory=False)

        if df.empty:
            logger.warning(f"Empty file skipped: {file_path}")
            return None

        return df

    except Exception as e:
        logger.error(f"Error loading {file_path}: {str(e)}")
        return None


# loading multi csv 
def load_multiple_csv(folder_path: str) -> pd.DataFrame:

    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    all_files: List[str] = sorted([
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.lower().endswith(".csv")
    ])

    if not all_files:
        raise ValueError("No CSV files found in folder")

    dataframes: List[pd.DataFrame] = []

    for file in all_files:
        df = load_csv(file)

        if df is not None:
            dataframes.append(df)

    if not dataframes:
        raise ValueError("All CSV files are empty or failed to load")

    # Safe concat
    combined_df = pd.concat(dataframes, ignore_index=True, sort=False)

    logger.info(f"Loaded {len(dataframes)} valid CSV files")

    return combined_df


# basic cleaning 
def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:

    if df is None or df.empty:
        raise ValueError("Dataframe is empty")

    df = df.copy()

    # Normalize column names
    df.columns = df.columns.str.strip().str.lower()

    # Remove duplicates
    df = df.drop_duplicates()

    return df


# date parsing 
def parse_dates(df: pd.DataFrame) -> pd.DataFrame:

    if df is None or df.empty:
        return df

    possible_cols = ['date', 'datetime', 'timestamp']

    for col in possible_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')

            # Drop invalid dates
            df = df.dropna(subset=[col])

            df = df.rename(columns={col: 'date'})
            break

    return df


# final loader 
def load_data(folder_path: str) -> pd.DataFrame:

    df = load_multiple_csv(folder_path)

    df = basic_cleaning(df)

    df = parse_dates(df)

    # Sort by date if exists
    if 'date' in df.columns:
        df = df.sort_values(by='date')

    df = df.reset_index(drop=True)

    logger.info("Data loaded and cleaned successfully")

    return df