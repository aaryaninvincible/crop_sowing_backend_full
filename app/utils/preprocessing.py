# # Data preprocessing
# import pandas as pd
# import numpy as np

# def clean_sensor_data(df: pd.DataFrame) -> pd.DataFrame:
#     # Handle missing values (forward fill or interpolation)
#     df = df.fillna(method='ffill').fillna(method='bfill')
#     # Remove outliers (simple IQR)
#     for col in ['temperature', 'humidity', 'soil_moisture', 'rainfall']:
#         Q1 = df[col].quantile(0.25)
#         Q3 = df[col].quantile(0.75)
#         IQR = Q3 - Q1
#         lower = Q1 - 1.5 * IQR
#         upper = Q3 + 1.5 * IQR
#         df[col] = df[col].clip(lower, upper)
#     return df

# def scale_features(df: pd.DataFrame) -> pd.DataFrame:
#     # Simple min-max scaling (could also use saved scaler)
#     # In production, load a pre-fitted scaler from training
#     from sklearn.preprocessing import MinMaxScaler
#     scaler = MinMaxScaler()
#     scaled = scaler.fit_transform(df)
#     return pd.DataFrame(scaled, columns=df.columns)

# import pandas as pd
# import numpy as np

# def clean_sensor_data(df: pd.DataFrame) -> pd.DataFrame:
#     # Handle missing values using forward fill then backward fill
#     df = df.ffill().bfill()
#     # Remove outliers (simple IQR)
#     for col in ['temperature', 'humidity', 'soil_moisture', 'rainfall']:
#         Q1 = df[col].quantile(0.25)
#         Q3 = df[col].quantile(0.75)
#         IQR = Q3 - Q1
#         lower = Q1 - 1.5 * IQR
#         upper = Q3 + 1.5 * IQR
#         df[col] = df[col].clip(lower, upper)
#     return df

# def scale_features(df: pd.DataFrame) -> pd.DataFrame:
#     from sklearn.preprocessing import MinMaxScaler
#     scaler = MinMaxScaler()
#     scaled = scaler.fit_transform(df)
#     return pd.DataFrame(scaled, columns=df.columns)









# import pandas as pd
# import numpy as np
# import logging

# logger = logging.getLogger(__name__)


# # cleaning sensor data 
# def clean_sensor_data(df: pd.DataFrame) -> pd.DataFrame:

#     # validation 
#     if df is None or df.empty:
#         raise ValueError("Input dataframe is empty")

#     df = df.copy()

#     # handle missing value 
#     df = df.ffill().bfill()

#     # outlier removal
#     cols = ['temperature', 'humidity', 'soil_moisture', 'rainfall']

#     for col in cols:
#         if col in df.columns:
#             series = pd.to_numeric(df[col], errors="coerce").fillna(0)

#             Q1 = series.quantile(0.25)
#             Q3 = series.quantile(0.75)
#             IQR = Q3 - Q1

#             #  Edge case fix (constant data)
#             if IQR == 0:
#                 logger.warning(f"Skipping outlier removal for {col} (IQR=0)")
#                 continue

#             lower = Q1 - 1.5 * IQR
#             upper = Q3 + 1.5 * IQR

#             df[col] = series.clip(lower, upper)

#     return df

# # scale features 
# def scale_features(df: pd.DataFrame, scaler) -> pd.DataFrame:

#     # validation 
#     if df is None or df.empty:
#         raise ValueError("Input dataframe is empty")

#     if scaler is None:
#         raise ValueError("Scaler is required")

#     df = df.copy()

#     # selecting numeric features only 
#     df_numeric = df.select_dtypes(include=[np.number])

#     if df_numeric.empty:
#         raise ValueError("No numeric columns found for scaling")

#     # feature alignment 
#     if hasattr(scaler, "feature_names_in_"):
#         expected_cols = list(scaler.feature_names_in_)

#         # Missing columns add karo
#         for col in expected_cols:
#             if col not in df_numeric.columns:
#                 df_numeric[col] = 0

#         # Extra columns remove karo
#         df_numeric = df_numeric[expected_cols]

#     # transform 
#     scaled = scaler.transform(df_numeric)

#     # return safe dataframe 
#     scaled_df = pd.DataFrame(
#         scaled,
#         columns=df_numeric.columns,
#         index=df_numeric.index
#     )

#     logger.info("Features scaled successfully")

#     return scaled_df






import pandas as pd
import os

DATA_FOLDER = "data/raw"

csv_files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(".csv")]

all_columns = set()
summary = []

for file in csv_files:
    path = os.path.join(DATA_FOLDER, file)
    print(f"\n🔍 Checking: {file}")

    try:
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip().str.lower()

        shape = df.shape
        columns = set(df.columns)

        all_columns.update(columns)

        summary.append({
            "file": file,
            "rows": shape[0],
            "cols": shape[1],
            "missing_cols": "",
        })

        print("Shape:", shape)
        print("Columns:", df.columns.tolist())

        print("Null values:")
        print(df.isnull().sum().sort_values(ascending=False).head(5))

    except Exception as e:
        print("Error:", e)

# 🔥 FINAL COLUMN CHECK
print("\n\n📊 ALL UNIQUE COLUMNS:")
print(list(all_columns))

print("\n📋 FILE SUMMARY:")
for s in summary:
    print(s)