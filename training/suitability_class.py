# import pandas as pd
# import numpy as np
# import os
# import logging
# from sklearn.preprocessing import StandardScaler
# import joblib

# logging.basicConfig(level=logging.INFO)

# INPUT_FOLDER = "data/raw"
# OUTPUT_FOLDER = "data/processed"
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# CROPS = ["Wheat","Rice","Maize"]

# TEMP_PARAMS = {"Wheat":(20,5),"Rice":(28,4),"Maize":(25,5)}
# RAIN_PARAMS = {"Wheat":(40,20),"Rice":(150,40),"Maize":(80,30)}

# SEASON_MAP = {"Rabi":["Wheat"],"Kharif":["Rice","Maize"],"Zaid":["Maize"]}

# BASE_TEMP = {"Wheat":5, "Rice":10, "Maize":8}
# MAX_TEMP = {"Wheat":35, "Rice":38, "Maize":40}

# # =========================
# # HELPERS
# # =========================
# def find_column(df, keywords):
#     for col in df.columns:
#         for key in keywords:
#             if key.lower() in col.lower():
#                 return col
#     raise ValueError(f"Column not found for {keywords}")

# def get_temp_columns(df):
#     temp_avg = find_column(df, ["temp"])
#     temp_min, temp_max = None, None
#     for col in df.columns:
#         if "min" in col.lower() and "temp" in col.lower():
#             temp_min = col
#         if "max" in col.lower() and "temp" in col.lower():
#             temp_max = col
#     return temp_avg, temp_min, temp_max

# def gaussian(x, mu, sigma):
#     sigma = max(sigma, 1e-3)
#     return np.exp(-((x - mu)**2)/(2*sigma**2))

# def safe_qcut(x):
#     try:
#         return pd.qcut(x.rank(method='first'), 4,
#                        labels=["Poor","Moderate","Good","Excellent"],
#                        duplicates='drop')
#     except:
#         return pd.cut(x, bins=4,
#                       labels=["Poor","Moderate","Good","Excellent"])

# def safe_qcut_group(x):
#     if len(x) < 4:
#         return pd.Series(["Moderate"] * len(x), index=x.index)
#     return safe_qcut(x)

# def behaviour_factor(x):
#     x = str(x).lower()
#     if "high retention" in x:
#         return 1.1
#     if "dry" in x:
#         return 0.85
#     return 1.0

# # =========================
# # MAIN LOOP
# # =========================
# for file in os.listdir(INPUT_FOLDER):
#     if not file.endswith(".csv"):
#         continue

#     logging.info(f"Processing {file}")
#     df = pd.read_csv(os.path.join(INPUT_FOLDER, file))

#     # COLUMN DETECTION
#     temp_avg, temp_min, temp_max = get_temp_columns(df)
#     rain_col = find_column(df, ["rain","precip"])
#     hum_col = find_column(df, ["humid"])
#     soil_col = find_column(df, ["soil"])
#     district_col = find_column(df, ["district"])
#     season_col = find_column(df, ["season"])
#     month_col = find_column(df, ["month"])

#     soil_type_col = find_column(df, ["soil_type"])
#     texture_col = find_column(df, ["texture"])
#     behaviour_col = find_column(df, ["behaviour"])

#     # CLEAN SEASON
#     df[season_col] = df[season_col].astype(str).str.strip().str.capitalize()

#     # DATE CREATION
#     if all(col in df.columns for col in ["year","month","day"]):
#         df['date'] = pd.to_datetime(
#             df[['year','month','day']].astype(str).agg('-'.join, axis=1),
#             errors='coerce'
#         )
#     else:
#         df['date'] = pd.to_datetime(df[month_col], errors='coerce')

#     df = df.dropna(subset=['date'])

#     # SORT
#     df = df.sort_values([district_col, 'date'])

#     # CLEAN DATA
#     num_cols = df.select_dtypes(include=[np.number]).columns
#     df[num_cols] = df.groupby(district_col)[num_cols].transform(lambda x: x.ffill().bfill())
#     df = df.ffill().bfill().fillna(df.mean(numeric_only=True))

#     # =========================
#     # SOIL FACTOR
#     # =========================
#     SOIL_TYPE_FACTOR = {"Black":1.1,"Red":0.9,"Alluvial":1.0,"Mixed":1.0}
#     TEXTURE_FACTOR = {"Clayey":1.1,"Loamy":1.0,"Sandy":0.9,"Sandy Loam":0.95}

#     df['soil_factor'] = (
#         df[soil_type_col].map(SOIL_TYPE_FACTOR).fillna(1.0) *
#         df[texture_col].map(TEXTURE_FACTOR).fillna(1.0) *
#         df[behaviour_col].apply(behaviour_factor)
#     ).clip(0.85, 1.15)

#     # =========================
#     # GDD
#     # =========================
#     for crop in CROPS:
#         base = BASE_TEMP[crop]

#         if temp_min and temp_max:
#             tavg = ((df[temp_max] + df[temp_min]) / 2)
#         else:
#             tavg = df[temp_avg]

#         tavg = np.clip(tavg, base, MAX_TEMP[crop])
#         gdd = (tavg - base).clip(lower=0) * df['soil_factor']

#         df[f'gdd_{crop}'] = gdd

#         group_cols = [district_col, season_col]
#         if "year" in df.columns:
#             group_cols.append("year")

#         df[f'gdd_cum_{crop}'] = df.groupby(group_cols)[f'gdd_{crop}'].cumsum()

#     # =========================
#     # FEATURES
#     # =========================
#     df = df.sort_values([district_col, 'date'])

#     df['temp_7d'] = df.groupby(district_col, sort=False)[temp_avg].transform(
#         lambda x: x.shift(1).rolling(7, min_periods=3).mean()
#     )

#     df['rain_7d'] = df.groupby(district_col, sort=False)[rain_col].transform(
#         lambda x: x.shift(1).rolling(7, min_periods=3).sum()
#     )

#     df = df.dropna(subset=['temp_7d','rain_7d']).reset_index(drop=True)

#     # =========================
#     # SPLIT
#     # =========================
#     split_date = df['date'].quantile(0.8)
#     train_df = df[df['date'] <= split_date]

#     if len(train_df) == 0:
#         logging.warning("Train data empty → fallback random split")
#         train_df = df.sample(frac=0.8, random_state=42)

#     # =========================
#     # SCORING
#     # =========================
#     for crop in CROPS:

#         mean_gdd = train_df[f'gdd_cum_{crop}'].mean()

#         std_gdd = train_df[f'gdd_cum_{crop}'].std()
#         if std_gdd < 1e-3:
#             std_gdd = 1.0

#         gdd_norm = (df[f'gdd_cum_{crop}'] - mean_gdd) / std_gdd

#         hum_mean = train_df[hum_col].mean()
#         hum_std = train_df[hum_col].std() + 1e-3

#         soil_mean = train_df[soil_col].mean()
#         soil_std = train_df[soil_col].std() + 1e-3

#         score = (
#             gaussian(df['temp_7d'], TEMP_PARAMS[crop][0], TEMP_PARAMS[crop][1]) * 0.3 +
#             gaussian(df['rain_7d'], RAIN_PARAMS[crop][0], RAIN_PARAMS[crop][1]) * 0.25 +
#             gaussian(gdd_norm, 0, 1) * 0.25 +
#             gaussian(df[hum_col], hum_mean, hum_std) * 0.1 +
#             gaussian(df[soil_col], soil_mean, soil_std) * 0.1
#         )

#         df[f"{crop}_score"] = score

#     # =========================
#     # THRESHOLDS
#     # =========================
#     thresholds = {
#         c: train_df[f"{c}_score"].quantile(0.25)
#         for c in CROPS
#     }

#     # =========================
#     # SELECTION
#     # =========================
#     score_cols = [f"{c}_score" for c in CROPS]

#     df['crop'] = df[score_cols].idxmax(axis=1).str.replace("_score","")
#     df['crop_score'] = df[score_cols].max(axis=1)

#     for season, crops in SEASON_MAP.items():
#         mask = (df[season_col] == season) & (~df['crop'].isin(crops))
#         df.loc[mask, 'crop'] = "Not Suitable"

#     for crop in CROPS:
#         mask = (df['crop'] == crop) & (df['crop_score'] < thresholds[crop])
#         df.loc[mask, 'crop'] = "Not Suitable"

#     # =========================
#     # CLASSIFICATION (FIXED)
#     # =========================
#     df['suitability_class'] = "Poor"
#     valid = df['crop'] != "Not Suitable"

#     df.loc[valid, 'suitability_class'] = (
#         df[valid].groupby('crop')['crop_score'].transform(safe_qcut_group)
#     )

#     # =========================
#     # CONFIDENCE
#     # =========================
#     spread = df[[f"{c}_score" for c in CROPS]].max(axis=1) - \
#              df[[f"{c}_score" for c in CROPS]].min(axis=1)

#     df['confidence'] = (df['crop_score'] * spread) / (df['crop_score'].max() + 1e-6)

#     # =========================
#     # PROBABILITY
#     # =========================
#     total = df[[f"{c}_score" for c in CROPS]].sum(axis=1)

#     for c in CROPS:
#         df[f"{c}_prob"] = df[f"{c}_score"] / (total + 1e-6)

#     # =========================
#     # SCALING
#     # =========================
#     features = ['temp_7d','rain_7d','soil_factor']

#     scaler = StandardScaler()
#     scaler.fit(train_df[features])

#     df[features] = scaler.transform(df[features])
#     df[features] = df[features].clip(-3, 3)

#     joblib.dump(scaler, os.path.join(OUTPUT_FOLDER, f"scaler_{file}.pkl"))

#     # =========================
#     # EXPLAINABILITY
#     # =========================
#     df['reason'] = (
#         "Crop: " + df['crop'].astype(str) +
#         ", Score: " + df['crop_score'].round(2).astype(str) +
#         ", based on GDD + soil + climate"
#     )

#     # SAVE
#     df.to_csv(os.path.join(OUTPUT_FOLDER,file), index=False)

#     logging.info(f"Done {file}")

# print("🚀 FINAL BULLETPROOF SYSTEM READY")










# import pandas as pd
# import numpy as np
# import os
# import logging
# from sklearn.preprocessing import StandardScaler, LabelEncoder
# from sklearn.utils.class_weight import compute_class_weight
# import joblib

# logging.basicConfig(level=logging.INFO)

# INPUT_FOLDER = "data/raw"
# OUTPUT_FOLDER = "data/processed"
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# CROPS = ["Wheat","Rice","Maize"]

# TEMP_PARAMS = {"Wheat":(20,5),"Rice":(28,4),"Maize":(25,5)}
# RAIN_PARAMS = {"Wheat":(40,20),"Rice":(150,40),"Maize":(80,30)}

# SEASON_MAP = {"Rabi":["Wheat"],"Kharif":["Rice","Maize"],"Zaid":["Maize"]}

# BASE_TEMP = {"Wheat":5, "Rice":10, "Maize":8}
# MAX_TEMP = {"Wheat":35, "Rice":38, "Maize":40}

# # =========================
# # HELPERS
# # =========================
# def find_column(df, keywords):
#     for col in df.columns:
#         for key in keywords:
#             if key.lower() in col.lower():
#                 return col
#     raise ValueError(f"Column not found for {keywords}")

# def get_temp_columns(df):
#     temp_avg = find_column(df, ["temp"])
#     temp_min, temp_max = None, None
#     for col in df.columns:
#         if "min" in col.lower() and "temp" in col.lower():
#             temp_min = col
#         if "max" in col.lower() and "temp" in col.lower():
#             temp_max = col
#     return temp_avg, temp_min, temp_max

# def gaussian(x, mu, sigma):
#     sigma = max(sigma, 1e-3)
#     return np.exp(-((x - mu)**2)/(2*sigma**2))

# def safe_qcut(x):
#     try:
#         return pd.qcut(x.rank(method='first'), 4,
#                        labels=["Poor","Moderate","Good","Excellent"],
#                        duplicates='drop')
#     except:
#         return pd.cut(x, bins=4,
#                       labels=["Poor","Moderate","Good","Excellent"])

# def safe_group_qcut(x):
#     if len(x) < 4:
#         return pd.Series(["Moderate"]*len(x), index=x.index)
#     return safe_qcut(x)

# # =========================
# # MAIN LOOP
# # =========================
# for file in os.listdir(INPUT_FOLDER):
#     if not file.endswith(".csv"):
#         continue

#     logging.info(f"Processing {file}")
#     df = pd.read_csv(os.path.join(INPUT_FOLDER, file))

#     # COLUMN DETECTION
#     temp_avg, temp_min, temp_max = get_temp_columns(df)
#     rain_col = find_column(df, ["rain","precip"])
#     hum_col = find_column(df, ["humid"])
#     soil_col = find_column(df, ["soil"])
#     district_col = find_column(df, ["district"])
#     season_col = find_column(df, ["season"])
#     month_col = find_column(df, ["month"])

#     # CLEAN SEASON
#     df[season_col] = df[season_col].astype(str).str.strip().str.capitalize()

#     # DATE
#     if "year" in df.columns:
#         df['date'] = pd.to_datetime(df[['year', month_col]].assign(day=1))
#     else:
#         df['date'] = pd.to_datetime(df[month_col], errors='coerce')

#     df = df.dropna(subset=['date'])

#     # SORT
#     df = df.sort_values([district_col, 'date'])

#     # FILL MISSING
#     num_cols = df.select_dtypes(include=[np.number]).columns
#     df[num_cols] = df.groupby(district_col)[num_cols].transform(lambda x: x.ffill().bfill())
#     df = df.fillna(df.mean(numeric_only=True))

#     # =========================
#     # GDD
#     # =========================
#     for crop in CROPS:
#         base = BASE_TEMP[crop]

#         if temp_min and temp_max:
#             tavg = (df[temp_min] + df[temp_max]) / 2
#         else:
#             tavg = df[temp_avg]

#         tavg = np.clip(tavg, base, MAX_TEMP[crop])
#         df[f'gdd_{crop}'] = (tavg - base).clip(lower=0)

#         group_cols = [district_col, season_col]
#         if "year" in df.columns:
#             group_cols.append("year")

#         df[f'gdd_cum_{crop}'] = df.groupby(group_cols)[f'gdd_{crop}'].cumsum()

#     # GDD BALANCE
#     df['gdd_total'] = df[['gdd_cum_Wheat','gdd_cum_Rice','gdd_cum_Maize']].sum(axis=1)

#     # =========================
#     # FEATURES
#     # =========================
#     df['temp_7d'] = df.groupby(district_col, sort=False)[temp_avg].transform(
#         lambda x: x.shift(1).rolling(7, min_periods=3).mean()
#     )

#     df['rain_7d'] = df.groupby(district_col, sort=False)[rain_col].transform(
#         lambda x: x.shift(1).rolling(7, min_periods=3).sum()
#     )

#     df = df.dropna(subset=['temp_7d','rain_7d']).reset_index(drop=True)

#     # =========================
#     # TIME SPLIT (SCORING)
#     # =========================
#     split_date = df['date'].quantile(0.8)
#     train_df_scoring = df[df['date'] <= split_date]

#     if len(train_df_scoring) == 0:
#         train_df_scoring = df.sample(frac=0.8, random_state=42)

#     # =========================
#     # SCORING
#     # =========================
#     for crop in CROPS:
#         mean_gdd = train_df_scoring[f'gdd_cum_{crop}'].mean()
#         std_gdd = train_df_scoring[f'gdd_cum_{crop}'].std()
#         if std_gdd < 1e-3:
#             std_gdd = 1.0

#         gdd_norm = (df[f'gdd_cum_{crop}'] - mean_gdd) / std_gdd

#         hum_mean = train_df_scoring[hum_col].mean()
#         hum_std = train_df_scoring[hum_col].std() + 1e-3

#         soil_mean = train_df_scoring[soil_col].mean()
#         soil_std = train_df_scoring[soil_col].std() + 1e-3

#         score = (
#             gaussian(df['temp_7d'], TEMP_PARAMS[crop][0], TEMP_PARAMS[crop][1]) * 0.3 +
#             gaussian(df['rain_7d'], RAIN_PARAMS[crop][0], RAIN_PARAMS[crop][1]) * 0.25 +
#             gaussian(gdd_norm, 0, 1) * 0.25 +
#             gaussian(df[hum_col], hum_mean, hum_std) * 0.1 +
#             gaussian(df[soil_col], soil_mean, soil_std) * 0.1
#         )

#         df[f"{crop}_score"] = score

#     # =========================
#     # THRESHOLDS
#     # =========================
#     thresholds = {
#         c: train_df_scoring[f"{c}_score"].quantile(0.25)
#         for c in CROPS
#     }

#     # =========================
#     # SELECTION
#     # =========================
#     score_cols = [f"{c}_score" for c in CROPS]

#     df['crop'] = df[score_cols].idxmax(axis=1).str.replace("_score","")
#     df['crop_score'] = df[score_cols].max(axis=1)

#     # SEASON FILTER
#     for season, crops in SEASON_MAP.items():
#         mask = (df[season_col] == season) & (~df['crop'].isin(crops))
#         df.loc[mask, 'crop'] = "Not Suitable"

#     # THRESHOLD FILTER
#     for crop in CROPS:
#         mask = (df['crop'] == crop) & (df['crop_score'] < thresholds[crop])
#         df.loc[mask, 'crop'] = "Not Suitable"

#     # =========================
#     # CLASSIFICATION
#     # =========================
#     df['suitability_class'] = "Poor"
#     valid = df['crop'] != "Not Suitable"

#     df.loc[valid, 'suitability_class'] = (
#         df[valid].groupby('crop')['crop_score'].transform(safe_group_qcut)
#     )

#     # =========================
#     # CONFIDENCE
#     # =========================
#     spread = df[score_cols].max(axis=1) - df[score_cols].min(axis=1)
#     df['confidence'] = (df['crop_score'] * spread) / (df['crop_score'].max() + 1e-6)

#     # =========================
#     # PROBABILITY
#     # =========================
#     total = df[score_cols].sum(axis=1)
#     for c in CROPS:
#         df[f"{c}_prob"] = df[f"{c}_score"] / (total + 1e-6)

#     # =========================
#     # ML PREP
#     # =========================
#     df_ml = df[df['crop'] != "Not Suitable"].copy()

#     features = ['temp_7d','rain_7d','gdd_total', soil_col]

#     missing = [c for c in features if c not in df_ml.columns]
#     if missing:
#         raise ValueError(f"Missing features: {missing}")

#     le = LabelEncoder()
#     df_ml['crop_label'] = le.fit_transform(df_ml['crop'])

#     train_df_ml = df_ml[df_ml['date'] <= split_date].copy()
#     test_df_ml  = df_ml[df_ml['date'] > split_date].copy()

#     if len(test_df_ml) == 0:
#         train_df_ml = df_ml.sample(frac=0.8, random_state=42).copy()
#         test_df_ml  = df_ml.drop(train_df_ml.index).copy()

#     scaler = StandardScaler()
#     scaler.fit(train_df_ml[features])

#     train_df_ml.loc[:, features] = scaler.transform(train_df_ml[features])
#     test_df_ml.loc[:, features]  = scaler.transform(test_df_ml[features])

#     train_df_ml.loc[:, features] = train_df_ml[features].clip(-3, 3)
#     test_df_ml.loc[:, features]  = test_df_ml[features].clip(-3, 3)

#     # CLASS WEIGHTS
#     classes = np.unique(df_ml['crop_label'])
#     weights = compute_class_weight('balanced', classes=classes, y=df_ml['crop_label'])
#     class_weights = dict(zip(classes, weights))

#     # SAVE
#     train_df_ml.to_csv(os.path.join(OUTPUT_FOLDER, f"train_{file}"), index=False)
#     test_df_ml.to_csv(os.path.join(OUTPUT_FOLDER, f"test_{file}"), index=False)

#     joblib.dump(scaler, os.path.join(OUTPUT_FOLDER, f"scaler_{file}.pkl"))
#     joblib.dump(le, os.path.join(OUTPUT_FOLDER, f"label_encoder_{file}.pkl"))
#     joblib.dump(features, os.path.join(OUTPUT_FOLDER, f"features_{file}.pkl"))
#     joblib.dump(class_weights, os.path.join(OUTPUT_FOLDER, f"class_weights_{file}.pkl"))

#     metadata = {"features": features, "crops": list(le.classes_)}
#     joblib.dump(metadata, os.path.join(OUTPUT_FOLDER, f"metadata_{file}.pkl"))

#     logging.info(f"Done {file}")

# print("🚀 FINAL AI SYSTEM READY")









# import pandas as pd
# import numpy as np
# import os
# import logging
# from sklearn.preprocessing import StandardScaler, LabelEncoder
# from sklearn.utils.class_weight import compute_class_weight
# import joblib

# logging.basicConfig(level=logging.INFO)

# INPUT_FOLDER = "data/raw"
# OUTPUT_FOLDER = "data/processed"
# os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# CROPS = ["Wheat","Rice","Maize"]

# TEMP_PARAMS = {"Wheat":(20,5),"Rice":(28,4),"Maize":(25,5)}
# RAIN_PARAMS = {"Wheat":(40,20),"Rice":(150,40),"Maize":(80,30)}

# SEASON_MAP = {"Rabi":["Wheat"],"Kharif":["Rice","Maize"],"Zaid":["Maize"]}

# BASE_TEMP = {"Wheat":5, "Rice":10, "Maize":8}
# MAX_TEMP = {"Wheat":35, "Rice":38, "Maize":40}

# # helpers 
# def find_column(df, keywords):
#     for col in df.columns:
#         for key in keywords:
#             if key.lower() in col.lower():
#                 return col
#     raise ValueError(f"Column not found for {keywords}")

# def get_temp_columns(df):
#     temp_avg = find_column(df, ["temp"])
#     temp_min, temp_max = None, None
#     for col in df.columns:
#         if "min" in col.lower() and "temp" in col.lower():
#             temp_min = col
#         if "max" in col.lower() and "temp" in col.lower():
#             temp_max = col
#     return temp_avg, temp_min, temp_max

# def gaussian(x, mu, sigma):
#     sigma = max(sigma, 1e-3)
#     return np.exp(-((x - mu)**2)/(2*sigma**2))

# def safe_qcut(x):
#     try:
#         return pd.qcut(x.rank(method='first'), 4,
#                        labels=["Poor","Moderate","Good","Excellent"],
#                        duplicates='drop')
#     except:
#         return pd.cut(x, bins=4,
#                       labels=["Poor","Moderate","Good","Excellent"])

# def safe_group_qcut(x):
#     if len(x) < 4:
#         return pd.Series(["Moderate"]*len(x), index=x.index)
#     return safe_qcut(x)

# # main loop 
# for file in os.listdir(INPUT_FOLDER):
#     if not file.endswith(".csv"):
#         continue

#     logging.info(f"Processing {file}")
#     df = pd.read_csv(os.path.join(INPUT_FOLDER, file))

#     # COLUMN DETECTION
#     temp_avg, temp_min, temp_max = get_temp_columns(df)
#     rain_col = find_column(df, ["rain","precip"])
#     hum_col = find_column(df, ["humid"])
#     soil_col = find_column(df, ["soil"])
#     district_col = find_column(df, ["district"])
#     season_col = find_column(df, ["season"])
#     month_col = find_column(df, ["month"])

#     # CLEAN SEASON
#     df[season_col] = df[season_col].astype(str).str.strip().str.capitalize()

#     # DATE
#     if "year" in df.columns:
#         df['date'] = pd.to_datetime(df[['year', month_col]].assign(day=1))
#     else:
#         df['date'] = pd.to_datetime(df[month_col], errors='coerce')

#     df = df.dropna(subset=['date'])

#     # SORT
#     df = df.sort_values([district_col, 'date'])

#     # FILL MISSING
#     num_cols = df.select_dtypes(include=[np.number]).columns
#     df[num_cols] = df.groupby(district_col)[num_cols].transform(lambda x: x.ffill().bfill())
#     df = df.fillna(df.mean(numeric_only=True))

#     # gdd
#     for crop in CROPS:
#         base = BASE_TEMP[crop]

#         if temp_min and temp_max:
#             tavg = (df[temp_min] + df[temp_max]) / 2
#         else:
#             tavg = df[temp_avg]

#         tavg = np.clip(tavg, base, MAX_TEMP[crop])
#         df[f'gdd_{crop}'] = (tavg - base).clip(lower=0)

#         group_cols = [district_col, season_col]
#         if "year" in df.columns:
#             group_cols.append("year")

#         df[f'gdd_cum_{crop}'] = df.groupby(group_cols)[f'gdd_{crop}'].cumsum()

#     df['gdd_total'] = df[['gdd_cum_Wheat','gdd_cum_Rice','gdd_cum_Maize']].sum(axis=1)

#     # features 
#     df['temp_7d'] = df.groupby(district_col, sort=False)[temp_avg].transform(
#         lambda x: x.shift(1).rolling(7, min_periods=3).mean()
#     )

#     df['rain_7d'] = df.groupby(district_col, sort=False)[rain_col].transform(
#         lambda x: x.shift(1).rolling(7, min_periods=3).sum()
#     )

#     df = df.dropna(subset=['temp_7d','rain_7d']).reset_index(drop=True)

#     # scoring frst 
#     for crop in CROPS:
#         mean_gdd = df[f'gdd_cum_{crop}'].mean()
#         std_gdd = df[f'gdd_cum_{crop}'].std()
#         if std_gdd < 1e-3:
#             std_gdd = 1.0

#         gdd_norm = (df[f'gdd_cum_{crop}'] - mean_gdd) / std_gdd

#         hum_mean = df[hum_col].mean()
#         hum_std = df[hum_col].std() + 1e-3

#         soil_mean = df[soil_col].mean()
#         soil_std = df[soil_col].std() + 1e-3

#         score = (
#             gaussian(df['temp_7d'], TEMP_PARAMS[crop][0], TEMP_PARAMS[crop][1]) * 0.3 +
#             gaussian(df['rain_7d'], RAIN_PARAMS[crop][0], RAIN_PARAMS[crop][1]) * 0.25 +
#             gaussian(gdd_norm, 0, 1) * 0.25 +
#             gaussian(df[hum_col], hum_mean, hum_std) * 0.1 +
#             gaussian(df[soil_col], soil_mean, soil_std) * 0.1
#         )

#         df[f"{crop}_score"] = score

#     # split after scoring 
#     split_date = df['date'].quantile(0.8)
#     train_df_scoring = df[df['date'] <= split_date]

#     if len(train_df_scoring) == 0:
#         train_df_scoring = df.sample(frac=0.8, random_state=42)

#     # threshold 
#     thresholds = {
#         c: train_df_scoring[f"{c}_score"].quantile(0.25)
#         for c in CROPS
#     }

#     # selection 
#     score_cols = [f"{c}_score" for c in CROPS]

#     df['crop'] = df[score_cols].idxmax(axis=1).str.replace("_score","")
#     df['crop_score'] = df[score_cols].max(axis=1)

#     # SEASON FILTER
#     for season, crops in SEASON_MAP.items():
#         mask = (df[season_col] == season) & (~df['crop'].isin(crops))
#         df.loc[mask, 'crop'] = "Not Suitable"

#     # THRESHOLD FILTER
#     for crop in CROPS:
#         mask = (df['crop'] == crop) & (df['crop_score'] < thresholds[crop])
#         df.loc[mask, 'crop'] = "Not Suitable"

#     # classification
#     df['suitability_class'] = "Poor"
#     valid = df['crop'] != "Not Suitable"

#     df.loc[valid, 'suitability_class'] = (
#         df[valid].groupby('crop')['crop_score'].transform(safe_group_qcut)
#     )

#     # confidence 
#     spread = df[score_cols].max(axis=1) - df[score_cols].min(axis=1)
#     df['confidence'] = (df['crop_score'] * spread) / (df['crop_score'].max() + 1e-6)

#     # probability
#     total = df[score_cols].sum(axis=1)
#     for c in CROPS:
#         df[f"{c}_prob"] = df[f"{c}_score"] / (total + 1e-6)

#     # SAVE
#     df.to_csv(os.path.join(OUTPUT_FOLDER,file), index=False)

#     logging.info(f"Done {file}")

# print("🚀 FINAL SYSTEM READY (NO ERROR)")






import pandas as pd
import numpy as np
import os
import logging
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO)

input_folder = "data/raw"
output_folder = "data/outputified"
os.makedirs(output_folder, exist_ok=True)

crops = ["Wheat","Rice","Maize"]

temp_params = {"Wheat":(20,5),"Rice":(28,4),"Maize":(25,5)}
rain_params = {"Wheat":(40,20),"Rice":(150,40),"Maize":(80,30)}

season_map = {"Rabi":["Wheat"],"Kharif":["Rice","Maize"],"Zaid":["Maize"]}

base_temp = {"Wheat":5, "Rice":10, "Maize":8}
max_temp = {"Wheat":35, "Rice":38, "Maize":40}

# helpers
def find_column(df, keywords):
    for col in df.columns:
        for key in keywords:
            if key.lower() in col.lower():
                return col
    raise ValueError(f"column not found for {keywords}")

def get_temp_columns(df):
    temp_avg = find_column(df, ["temp"])
    temp_min, temp_max = None, None
    for col in df.columns:
        if "min" in col.lower() and "temp" in col.lower():
            temp_min = col
        if "max" in col.lower() and "temp" in col.lower():
            temp_max = col
    return temp_avg, temp_min, temp_max

def gaussian(x, mu, sigma):
    sigma = max(sigma, 1e-3)
    return np.exp(-((x - mu)**2)/(2*sigma**2))

def safe_qcut(x):
    try:
        return pd.qcut(x.rank(method='first'), 4,
                       labels=["Poor","Moderate","Good","Excellent"],
                       duplicates='drop')
    except:
        return pd.cut(x, bins=4,
                      labels=["Poor","Moderate","Good","Excellent"])

# main loop
for file in os.listdir(input_folder):
    if not file.endswith(".csv"):
        continue

    logging.info(f"processing {file}")
    df = pd.read_csv(os.path.join(input_folder, file))

    # column detection
    temp_avg, temp_min, temp_max = get_temp_columns(df)
    rain_col = find_column(df, ["rain","precip"])
    hum_col = find_column(df, ["humid"])
    soil_col = find_column(df, ["soil"])
    district_col = find_column(df, ["district"])
    season_col = find_column(df, ["season"])
    month_col = find_column(df, ["month"])

    # clean
    df[season_col] = df[season_col].astype(str).str.strip().str.capitalize()

    # sort
    sort_cols = [district_col]
    if "year" in df.columns:
        sort_cols.append("year")
    sort_cols.append(month_col)
    if "day" in df.columns:
        sort_cols.append("day")

    df = df.sort_values(sort_cols)

    # fill missing values
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df.groupby(district_col)[num_cols].transform(lambda x: x.ffill().bfill())
    df = df.ffill().bfill().fillna(df.mean(numeric_only=True))

    # gdd calculation
    for crop in crops:
        base = base_temp[crop]

        if temp_min and temp_max:
            tavg = (df[temp_min] + df[temp_max]) / 2
        else:
            tavg = df[temp_avg]

        tavg = np.clip(tavg, base, max_temp[crop])
        df[f'gdd_{crop}'] = (tavg - base).clip(lower=0)

        group_cols = [district_col, season_col]
        if "year" in df.columns:
            group_cols.append("year")

        df[f'gdd_cum_{crop}'] = df.groupby(group_cols)[f'gdd_{crop}'].cumsum()

    # feature engineering
    df['temp_7d'] = df.groupby(district_col)[temp_avg].transform(
        lambda x: x.shift(1).rolling(7, min_periods=3).mean()
    )

    df['rain_7d'] = df.groupby(district_col)[rain_col].transform(
        lambda x: x.shift(1).rolling(7, min_periods=3).sum()
    )

    df = df.dropna().reset_index(drop=True)

    # scoring
    for crop in crops:
        mean_gdd = df[f'gdd_cum_{crop}'].mean()
        std_gdd = max(df[f'gdd_cum_{crop}'].std(), 1e-3)

        gdd_norm = (df[f'gdd_cum_{crop}'] - mean_gdd) / std_gdd

        hum_mean = df[hum_col].mean()
        hum_std = max(df[hum_col].std(), 1e-3)

        soil_mean = df[soil_col].mean()
        soil_std = max(df[soil_col].std(), 1e-3)

        score = (
            gaussian(df['temp_7d'], temp_params[crop][0], temp_params[crop][1]) * 0.3 +
            gaussian(df['rain_7d'], rain_params[crop][0], rain_params[crop][1]) * 0.25 +
            gaussian(gdd_norm, 0, 1) * 0.25 +
            gaussian(df[hum_col], hum_mean, hum_std) * 0.1 +
            gaussian(df[soil_col], soil_mean, soil_std) * 0.1
        )

        df[f"{crop}_score"] = score

    # threshold calculation
    split = int(len(df)*0.8)
    train_df = df.iloc[:split]

    thresholds = {
        c: train_df[f"{c}_score"].quantile(0.25)
        for c in crops
    }

    # final crop selection based on season
    df['crop'] = ""

    for season, crop_list in season_map.items():
        mask = df[season_col] == season

        crop_scores = df.loc[mask, [f"{c}_score" for c in crop_list]]

        best_crop = crop_scores.idxmax(axis=1).str.replace("_score","")

        df.loc[mask, 'crop'] = best_crop

    # final crop score
    df['crop_score'] = df.apply(
        lambda x: x[f"{x['crop']}_score"],
        axis=1
    )

    # classification
    df['suitability_class'] = safe_qcut(df['crop_score'])

    # confidence calculation
    score_cols = [f"{c}_score" for c in crops]

    spread = df[score_cols].max(axis=1) - df[score_cols].min(axis=1)
    df['confidence'] = (df['crop_score'] * spread) / (df['crop_score'].max() + 1e-6)

    # probability calculation
    total = df[score_cols].sum(axis=1)
    for c in crops:
        df[f"{c}_prob"] = df[f"{c}_score"] / (total + 1e-6)

    # save output
    df.to_csv(os.path.join(output_folder,file), index=False)

    logging.info(f"done {file}")

print("final system ready")