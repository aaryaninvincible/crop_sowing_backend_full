# import pandas as pd
# import xgboost as xgb
# import joblib
# import os
# import numpy as np

# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report

# # loading data
# DATA_PATH = "data/sowing_data.csv"
# MODEL_DIR = "models"

# os.makedirs(MODEL_DIR, exist_ok=True)

# # load data
# df = pd.read_csv(DATA_PATH)

# # date + sort
# df["date"] = pd.to_datetime(df["date"])
# df = df.sort_values(by=["district", "date"])

# # time features 
# df["month"] = df["date"].dt.month
# df["day_of_year"] = df["date"].dt.dayofyear

# #season features
# def get_season(month):
#     if month in [6,7,8,9]:
#         return "kharif"
#     elif month in [10,11,12,1]:
#         return "rabi"
#     else:
#         return "zaid"

# df["season"] = df["month"].apply(get_season)

# #rolling feature
# df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(lambda x: x.rolling(7).sum())

# df["temp_avg"] = (df["temperature_max"] + df["temperature_min"]) / 2
# df["temp_5d_avg"] = df.groupby("district")["temp_avg"].transform(lambda x: x.rolling(5).mean())

# df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(lambda x: x.rolling(5).mean())

# # trend features
# df["rainfall_trend"] = df.groupby("district")["rainfall"].diff()
# df["temp_trend"] = df.groupby("district")["temp_avg"].diff()

# # logic features (agriculture based)
# df["good_rain"] = (df["rainfall_7d_sum"] > 20).astype(int)

# df["ideal_temp"] = (
#     (df["temperature_min"] >= 18) &
#     (df["temperature_max"] <= 32)
# ).astype(int)

# # soil moisture estimation
# df["soil_moisture_est"] = (
#     df["rainfall_7d_sum"] * 0.6 +
#     df["humidity_5d_avg"] * 0.3
# )

# # encode categorial 
# le_season = LabelEncoder()
# df["season"] = le_season.fit_transform(df["season"])

# le_district = LabelEncoder()
# df["district"] = le_district.fit_transform(df["district"])

# # Save encoders
# joblib.dump(le_season, f"{MODEL_DIR}/season_encoder.pkl")
# joblib.dump(le_district, f"{MODEL_DIR}/district_encoder.pkl")

# # Drop na 
# df = df.dropna()

# # features (sowing)
# FEATURES = [
#     'rainfall',
#     'temperature_max',
#     'temperature_min',
#     'humidity',

#     'rainfall_7d_sum',
#     'temp_5d_avg',
#     'humidity_5d_avg',

#     'rainfall_trend',
#     'temp_trend',

#     'good_rain',
#     'ideal_temp',

#     'month',
#     'day_of_year',
#     'season',

#     'soil_moisture_est',

#     'district'
# ]

# # train model per crop
# crops = df["crop"].unique()

# for crop in crops:

#     print(f"\n🌱 Training model for: {crop}")

#     crop_df = df[df["crop"] == crop].copy()

#     if len(crop_df) < 100:
#         print(f" Skipping {crop} (not enough data)")
#         continue

#     X = crop_df[FEATURES]
#     y = crop_df["sowing_class"]

#     # Encode target
#     le_target = LabelEncoder()
#     y_enc = le_target.fit_transform(y)

#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y_enc,
#         test_size=0.2,
#         random_state=42,
#         stratify=y_enc
#     )

#     # model
#     model = xgb.XGBClassifier(
#         objective='multi:softprob',
#         num_class=3,
#         n_estimators=400,
#         max_depth=6,
#         learning_rate=0.05,
#         subsample=0.85,
#         colsample_bytree=0.85,
#         random_state=42,
#         eval_metric='mlogloss'
#     )

#     model.fit(
#         X_train, y_train,
#         eval_set=[(X_test, y_test)],
#         verbose=False
#     )

#     # Evalution
#     y_pred = model.predict(X_test)

#     acc = accuracy_score(y_test, y_pred)
#     print(f" Accuracy ({crop}):", acc)
#     print(classification_report(y_test, y_pred))

#     # Save model
#     model_path = f"{MODEL_DIR}/sowing_model_{crop}.pkl"
#     encoder_path = f"{MODEL_DIR}/label_encoder_{crop}.pkl"

#     joblib.dump(model, model_path)
#     joblib.dump(le_target, encoder_path)

#     print(f" Saved: {model_path}")

# print("\n All crop-specific models trained successfully!")



# import pandas as pd
# import xgboost as xgb
# import joblib
# import os
# import numpy as np
# import shap
# import matplotlib.pyplot as plt

# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report

# # path setup
# DATA_PATH = "data/sowing_data.csv"
# MODEL_DIR = "models"
# SHAP_DIR = "shap_outputs"

# os.makedirs(MODEL_DIR, exist_ok=True)
# os.makedirs(SHAP_DIR, exist_ok=True)

# # loading data 
# df = pd.read_csv(DATA_PATH)

# # date preprocessing 
# df["date"] = pd.to_datetime(df["date"])
# df = df.sort_values(by=["district", "date"])

# # time features
# df["month"] = df["date"].dt.month
# df["day_of_year"] = df["date"].dt.dayofyear

# # season features
# def get_season(month):
#     if month in [6, 7, 8, 9]:
#         return "kharif"
#     elif month in [10, 11, 12, 1]:
#         return "rabi"
#     else:
#         return "zaid"

# df["season"] = df["month"].apply(get_season)

# # rolling features
# df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(
#     lambda x: x.rolling(7, min_periods=1).sum()
# )

# df["temp_avg"] = (df["temperature_max"] + df["temperature_min"]) / 2

# df["temp_5d_avg"] = df.groupby("district")["temp_avg"].transform(
#     lambda x: x.rolling(5, min_periods=1).mean()
# )

# df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(
#     lambda x: x.rolling(5, min_periods=1).mean()
# )

# # trending features
# df["rainfall_trend"] = df.groupby("district")["rainfall"].diff().fillna(0)
# df["temp_trend"] = df.groupby("district")["temp_avg"].diff().fillna(0)

# # logic feeatures
# df["good_rain"] = (df["rainfall_7d_sum"] > 20).astype(int)

# df["ideal_temp"] = (
#     (df["temperature_min"] >= 18) &
#     (df["temperature_max"] <= 32)
# ).astype(int)

# # soil moisture
# df["soil_moisture_est"] = (
#     df["rainfall_7d_sum"] * 0.6 +
#     df["humidity_5d_avg"] * 0.3
# )

# # encoding 
# le_season = LabelEncoder()
# df["season"] = le_season.fit_transform(df["season"])

# le_district = LabelEncoder()
# df["district"] = le_district.fit_transform(df["district"])

# joblib.dump(le_season, f"{MODEL_DIR}/season_encoder.pkl")
# joblib.dump(le_district, f"{MODEL_DIR}/district_encoder.pkl")

# # handling missing values
# df = df.fillna(0)

# # features list
# FEATURES = [
#     'rainfall',
#     'temperature_max',
#     'temperature_min',
#     'humidity',

#     'rainfall_7d_sum',
#     'temp_5d_avg',
#     'humidity_5d_avg',

#     'rainfall_trend',
#     'temp_trend',

#     'good_rain',
#     'ideal_temp',

#     'month',
#     'day_of_year',
#     'season',

#     'soil_moisture_est',

#     'district'
# ]

# # train model per crop
# crops = df["crop"].unique()

# for crop in crops:

#     print(f"\n Training model for: {crop}")

#     crop_df = df[df["crop"] == crop].copy()

#     if len(crop_df) < 100:
#         print(f" Skipping {crop} (not enough data)")
#         continue

#     X = crop_df[FEATURES]
#     y = crop_df["sowing_class"]

#     # Encode target
#     le_target = LabelEncoder()
#     y_enc = le_target.fit_transform(y)

#     num_class = len(np.unique(y_enc))

#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y_enc,
#         test_size=0.2,
#         random_state=42,
#         stratify=y_enc
#     )

#     # model
#     model = xgb.XGBClassifier(
#         objective='multi:softprob',
#         num_class=num_class,
#         n_estimators=400,
#         max_depth=6,
#         learning_rate=0.05,
#         subsample=0.85,
#         colsample_bytree=0.85,
#         random_state=42,
#         eval_metric='mlogloss'
#     )

#     # train
#     model.fit(
#         X_train, y_train,
#         eval_set=[(X_test, y_test)],
#         early_stopping_rounds=50,
#         verbose=False
#     )

#     # evaluation
#     y_pred = model.predict(X_test)

#     acc = accuracy_score(y_test, y_pred)
#     print(f" Accuracy ({crop}): {acc:.4f}")
#     print(classification_report(y_test, y_pred))

#     # save model
#     safe_crop = str(crop).replace(" ", "_").lower()

#     model_path = f"{MODEL_DIR}/sowing_model_{safe_crop}.pkl"
#     encoder_path = f"{MODEL_DIR}/label_encoder_{safe_crop}.pkl"

#     joblib.dump(model, model_path)
#     joblib.dump(le_target, encoder_path)

#     print(f" Saved: {model_path}")

#     # shap explainability
#     print(f" Generating SHAP for {crop}...")

#     explainer = shap.TreeExplainer(model)
#     shap_values = explainer.shap_values(X_test)

#     # Summary Plot
#     plt.figure()
#     shap.summary_plot(shap_values, X_test, show=False)
#     plt.savefig(f"{SHAP_DIR}/shap_summary_{safe_crop}.png")
#     plt.close()

#     # Bar Plot
#     plt.figure()
#     shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
#     plt.savefig(f"{SHAP_DIR}/shap_bar_{safe_crop}.png")
#     plt.close()

#     print(f" SHAP plots saved for {crop}")

# print("\n All crop-specific models trained with SHAP successfully!")







# import pandas as pd
# import numpy as np
# import os
# import joblib
# import shap
# import optuna

# import xgboost as xgb
# from catboost import CatBoostClassifier
# from lightgbm import LGBMClassifier

# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report
# from sklearn.ensemble import StackingClassifier

# # path setup
# DATA_PATH = "data/sowing_data.csv"
# MODEL_DIR = "models"
# SHAP_DIR = "shap_outputs"

# os.makedirs(MODEL_DIR, exist_ok=True)
# os.makedirs(SHAP_DIR, exist_ok=True)

# # loading data
# df = pd.read_csv(DATA_PATH)

# df["date"] = pd.to_datetime(df["date"])
# df = df.sort_values(by=["district", "date"])

# # featture enineering 
# df["month"] = df["date"].dt.month
# df["day_of_year"] = df["date"].dt.dayofyear

# def get_season(month):
#     if month in [6,7,8,9]:
#         return "kharif"
#     elif month in [10,11,12,1]:
#         return "rabi"
#     else:
#         return "zaid"

# df["season"] = df["month"].apply(get_season)

# df["temp_avg"] = (df["temperature_max"] + df["temperature_min"]) / 2

# # NO DATA LEAKAGE
# df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(
#     lambda x: x.shift(1).rolling(7, min_periods=1).sum()
# )

# df["temp_5d_avg"] = df.groupby("district")["temp_avg"].transform(
#     lambda x: x.shift(1).rolling(5, min_periods=1).mean()
# )

# df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(
#     lambda x: x.shift(1).rolling(5, min_periods=1).mean()
# )

# df["rainfall_trend"] = df.groupby("district")["rainfall"].diff().fillna(0)
# df["temp_trend"] = df.groupby("district")["temp_avg"].diff().fillna(0)

# df["good_rain"] = (df["rainfall_7d_sum"] > 20).astype(int)

# df["ideal_temp"] = (
#     (df["temperature_min"] >= 18) &
#     (df["temperature_max"] <= 32)
# ).astype(int)

# df["soil_moisture_est"] = (
#     df["rainfall_7d_sum"] * 0.6 +
#     df["humidity_5d_avg"] * 0.3
# )

# # encoding 
# le_season = LabelEncoder()
# df["season"] = le_season.fit_transform(df["season"])

# le_district = LabelEncoder()
# df["district"] = le_district.fit_transform(df["district"])

# df = df.fillna(0)

# FEATURES = [
#     'rainfall','temperature_max','temperature_min','humidity',
#     'rainfall_7d_sum','temp_5d_avg','humidity_5d_avg',
#     'rainfall_trend','temp_trend',
#     'good_rain','ideal_temp',
#     'month','day_of_year','season',
#     'soil_moisture_est','district'
# ]

# # train per crop
# crops = df["crop"].unique()

# for crop in crops:

#     print(f"\n Training for: {crop}")

#     crop_df = df[df["crop"] == crop].copy()

#     if len(crop_df) < 100:
#         print(" Skipped (low data)")
#         continue

#     X = crop_df[FEATURES]
#     y = crop_df["sowing_class"]

#     le_target = LabelEncoder()
#     y_enc = le_target.fit_transform(y)

#     # time split Train → Val → Test)
#     n = len(X)
#     train_end = int(n * 0.7)
#     val_end = int(n * 0.85)

#     X_train, X_val, X_test = X.iloc[:train_end], X.iloc[train_end:val_end], X.iloc[val_end:]
#     y_train, y_val, y_test = y_enc[:train_end], y_enc[train_end:val_end], y_enc[val_end:]

#     num_class = len(np.unique(y_enc))

#     # optuna tuning
#     def objective(trial):
#         params = {
#             "n_estimators": trial.suggest_int("n_estimators", 200, 500),
#             "max_depth": trial.suggest_int("max_depth", 3, 8),
#             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1),
#             "subsample": trial.suggest_float("subsample", 0.7, 1.0),
#             "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
#             "objective": "multi:softprob",
#             "num_class": num_class,
#             "eval_metric": "mlogloss",
#             "random_state": 42
#         }

#         model = xgb.XGBClassifier(**params)

#         model.fit(
#             X_train, y_train,
#             eval_set=[(X_val, y_val)],
#             early_stopping_rounds=30,
#             verbose=False
#         )

#         preds = model.predict(X_val)
#         return accuracy_score(y_val, preds)

#     study = optuna.create_study(direction="maximize")
#     study.optimize(objective, n_trials=15)

#     best_params = study.best_params
#     print("Best Params:", best_params)

#     # base models 
#     xgb_model = xgb.XGBClassifier(**best_params)

#     cat_model = CatBoostClassifier(
#         iterations=300,
#         depth=6,
#         learning_rate=0.05,
#         verbose=0,
#         random_state=42
#     )

#     lgb_model = LGBMClassifier(
#         n_estimators=300,
#         max_depth=6,
#         learning_rate=0.05,
#         random_state=42
#     )

#     # training base model
#     xgb_model.fit(X_train, y_train)
#     cat_model.fit(X_train, y_train)
#     lgb_model.fit(X_train, y_train)

#     # shap feature selection
#     explainer = shap.TreeExplainer(xgb_model)
#     shap_values = explainer.shap_values(X_train)

#     if isinstance(shap_values, list):  # multi-class fix
#         shap_values = np.mean(np.abs(shap_values), axis=0)
#     else:
#         shap_values = np.abs(shap_values)

#     importance = shap_values.mean(axis=0)

#     feat_imp = pd.DataFrame({
#         "feature": FEATURES,
#         "importance": importance
#     }).sort_values(by="importance", ascending=False)

#     top_features = feat_imp.head(10)["feature"].tolist()

#     print("Top Features:", top_features)

#     # ensemble (stacking)
#     stack_model = StackingClassifier(
#         estimators=[
#             ("xgb", xgb_model),
#             ("cat", cat_model),
#             ("lgb", lgb_model)
#         ],
#         final_estimator=xgb.XGBClassifier(n_estimators=200),
#         n_jobs=-1
#     )

#     stack_model.fit(X_train[top_features], y_train)

#     # final evaluation
#     preds = stack_model.predict(X_test[top_features])

#     print(" Accuracy:", accuracy_score(y_test, preds))
#     print(classification_report(y_test, preds))

#     # save
#     safe_crop = str(crop).replace(" ", "_").lower()

#     joblib.dump(stack_model, f"{MODEL_DIR}/model_{safe_crop}.pkl")
#     joblib.dump(le_target, f"{MODEL_DIR}/encoder_{safe_crop}.pkl")
#     joblib.dump(top_features, f"{MODEL_DIR}/features_{safe_crop}.pkl")

#     print(f" Saved model for {crop}")

# print("\n ALL MODELS TRAINED SUCCESSFULLY")






# import pandas as pd
# import numpy as np
# import os
# import joblib
# import shap
# import optuna

# import xgboost as xgb
# from catboost import CatBoostClassifier
# from lightgbm import LGBMClassifier

# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report
# from sklearn.ensemble import StackingClassifier

# # path setup
# DATA_FOLDER = "data/"
# MODEL_DIR = "models"
# SHAP_DIR = "shap_outputs"

# os.makedirs(MODEL_DIR, exist_ok=True)
# os.makedirs(SHAP_DIR, exist_ok=True)

# # loading csv files 
# csv_files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(".csv")]

# if not csv_files:
#     raise Exception(" No CSV files found")

# df_list = []

# for file in csv_files:
#     path = os.path.join(DATA_FOLDER, file)
#     print(f" Loading: {file}")

#     temp_df = pd.read_csv(path)

#     required_cols = [
#         "date", "district", "crop",
#         "rainfall", "temperature_max",
#         "temperature_min", "humidity",
#         "sowing_class"
#     ]

#     missing = [c for c in required_cols if c not in temp_df.columns]

#     if missing:
#         print(f"⚠️ Skipping {file}, missing: {missing}")
#         continue

#     # 🔥 Add source info (IMPORTANT)
#     temp_df["source_file"] = file

#     df_list.append(temp_df)

# # Merge
# df = pd.concat(df_list, ignore_index=True)
# df = df.drop_duplicates()

# print(f" Total rows: {len(df)}")

# # date processing
# df["date"] = pd.to_datetime(df["date"], errors="coerce")
# df = df.dropna(subset=["date"])

# df = df.sort_values(by=["district", "date"])

# # feature engineering
# df["month"] = df["date"].dt.month
# df["day_of_year"] = df["date"].dt.dayofyear

# def get_season(m):
#     if m in [6,7,8,9]:
#         return "kharif"
#     elif m in [10,11,12,1]:
#         return "rabi"
#     else:
#         return "zaid"

# df["season"] = df["month"].apply(get_season)

# df["temp_avg"] = (df["temperature_max"] + df["temperature_min"]) / 2

# # NO LEAKAGE
# df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(
#     lambda x: x.shift(1).rolling(7, min_periods=1).sum()
# )

# df["temp_5d_avg"] = df.groupby("district")["temp_avg"].transform(
#     lambda x: x.shift(1).rolling(5, min_periods=1).mean()
# )

# df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(
#     lambda x: x.shift(1).rolling(5, min_periods=1).mean()
# )

# df["rainfall_trend"] = df.groupby("district")["rainfall"].diff().fillna(0)
# df["temp_trend"] = df.groupby("district")["temp_avg"].diff().fillna(0)

# df["good_rain"] = (df["rainfall_7d_sum"] > 20).astype(int)

# df["ideal_temp"] = (
#     (df["temperature_min"] >= 18) &
#     (df["temperature_max"] <= 32)
# ).astype(int)

# df["soil_moisture_est"] = (
#     df["rainfall_7d_sum"] * 0.6 +
#     df["humidity_5d_avg"] * 0.3
# )

# #encoding 
# le_season = LabelEncoder()
# df["season"] = le_season.fit_transform(df["season"])

# le_district = LabelEncoder()
# df["district"] = le_district.fit_transform(df["district"])

# # Optional: encode source_file (helps accuracy)
# le_source = LabelEncoder()
# df["source_file"] = le_source.fit_transform(df["source_file"])

# df = df.fillna(0)

# FEATURES = [
#     'rainfall','temperature_max','temperature_min','humidity',
#     'rainfall_7d_sum','temp_5d_avg','humidity_5d_avg',
#     'rainfall_trend','temp_trend',
#     'good_rain','ideal_temp',
#     'month','day_of_year','season',
#     'soil_moisture_est','district','source_file'
# ]

# # train per crop
# crops = df["crop"].unique()

# for crop in crops:

#     print(f"\n Training: {crop}")

#     crop_df = df[df["crop"] == crop].copy()

#     if len(crop_df) < 100:
#         print(" Skipped (low data)")
#         continue

#     X = crop_df[FEATURES]
#     y = crop_df["sowing_class"]

#     le_target = LabelEncoder()
#     y_enc = le_target.fit_transform(y)

#     # TIME SPLIT
#     n = len(X)
#     train_end = int(n * 0.7)
#     val_end = int(n * 0.85)

#     X_train, X_val, X_test = X.iloc[:train_end], X.iloc[train_end:val_end], X.iloc[val_end:]
#     y_train, y_val, y_test = y_enc[:train_end], y_enc[train_end:val_end], y_enc[val_end:]

#     num_class = len(np.unique(y_enc))

#     # optuna tuning
#     def objective(trial):
#         params = {
#             "n_estimators": trial.suggest_int("n_estimators", 200, 500),
#             "max_depth": trial.suggest_int("max_depth", 3, 8),
#             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1),
#             "subsample": trial.suggest_float("subsample", 0.7, 1.0),
#             "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
#             "objective": "multi:softprob",
#             "num_class": num_class,
#             "eval_metric": "mlogloss",
#             "random_state": 42
#         }

#         model = xgb.XGBClassifier(**params)

#         model.fit(
#             X_train, y_train,
#             eval_set=[(X_val, y_val)],
#             early_stopping_rounds=30,
#             verbose=False
#         )

#         preds = model.predict(X_val)
#         return accuracy_score(y_val, preds)

#     study = optuna.create_study(direction="maximize")
#     study.optimize(objective, n_trials=15)

#     best_params = study.best_params
#     print("Best Params:", best_params)

#     # base model
#     xgb_model = xgb.XGBClassifier(**best_params)

#     cat_model = CatBoostClassifier(
#         iterations=300,
#         depth=6,
#         learning_rate=0.05,
#         verbose=0,
#         random_state=42
#     )

#     lgb_model = LGBMClassifier(
#         n_estimators=300,
#         max_depth=6,
#         learning_rate=0.05,
#         random_state=42
#     )

#     # Train base models
#     xgb_model.fit(X_train, y_train)
#     cat_model.fit(X_train, y_train)
#     lgb_model.fit(X_train, y_train)

#     # shap features seaction
#     explainer = shap.TreeExplainer(xgb_model)
#     shap_values = explainer.shap_values(X_train)

#     if isinstance(shap_values, list):
#         shap_values = np.mean(np.abs(shap_values), axis=0)
#     else:
#         shap_values = np.abs(shap_values)

#     importance = shap_values.mean(axis=0)

#     feat_imp = pd.DataFrame({
#         "feature": FEATURES,
#         "importance": importance
#     }).sort_values(by="importance", ascending=False)

#     top_features = feat_imp.head(10)["feature"].tolist()

#     print("Top Features:", top_features)

#     # stacking
#     stack_model = StackingClassifier(
#         estimators=[
#             ("xgb", xgb_model),
#             ("cat", cat_model),
#             ("lgb", lgb_model)
#         ],
#         final_estimator=xgb.XGBClassifier(n_estimators=200),
#         n_jobs=-1
#     )

#     stack_model.fit(X_train[top_features], y_train)

#     # final evaluation
#     preds = stack_model.predict(X_test[top_features])

#     print(" Accuracy:", accuracy_score(y_test, preds))
#     print(classification_report(y_test, preds))

#     # =save
#     safe_crop = str(crop).replace(" ", "_").lower()

#     joblib.dump(stack_model, f"{MODEL_DIR}/model_{safe_crop}.pkl")
#     joblib.dump(le_target, f"{MODEL_DIR}/encoder_{safe_crop}.pkl")
#     joblib.dump(top_features, f"{MODEL_DIR}/features_{safe_crop}.pkl")

#     print(f" Saved model for {crop}")

# print("\n ALL MODELS TRAINED SUCCESSFULLY")




# import pandas as pd
# import numpy as np
# import os
# import joblib
# import shap
# import optuna
# import matplotlib.pyplot as plt

# import xgboost as xgb
# from catboost import CatBoostClassifier
# from lightgbm import LGBMClassifier

# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report
# from sklearn.ensemble import StackingClassifier

# # path setup
# DATA_FOLDER = "data/"
# MODEL_DIR = "models"
# SHAP_DIR = "shap_outputs"

# os.makedirs(MODEL_DIR, exist_ok=True)
# os.makedirs(SHAP_DIR, exist_ok=True)

# # loading data 
# csv_files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(".csv")]

# if not csv_files:
#     raise Exception("No CSV files found")

# df_list = []

# for file in csv_files:
#     path = os.path.join(DATA_FOLDER, file)
#     print(f"Loading: {file}")

#     temp_df = pd.read_csv(path)

#     required_cols = [
#         "date", "district", "crop",
#         "rainfall", "temperature_max",
#         "temperature_min", "humidity",
#         "sowing_class"
#     ]

#     if not all(col in temp_df.columns for col in required_cols):
#         continue

#     temp_df["source_file"] = file
#     df_list.append(temp_df)

# df = pd.concat(df_list, ignore_index=True).drop_duplicates()

# # date processing 
# df["date"] = pd.to_datetime(df["date"], errors="coerce")
# df = df.dropna(subset=["date"])
# df = df.sort_values(by=["district", "date"])

# # feature engineering 
# df["month"] = df["date"].dt.month
# df["day_of_year"] = df["date"].dt.dayofyear

# def get_season(m):
#     if m in [6,7,8,9]:
#         return "kharif"
#     elif m in [10,11,12,1]:
#         return "rabi"
#     else:
#         return "zaid"

# df["season"] = df["month"].apply(get_season)

# df["temp_avg"] = (df["temperature_max"] + df["temperature_min"]) / 2

# df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(
#     lambda x: x.shift(1).rolling(7, min_periods=1).sum()
# )

# df["temp_5d_avg"] = df.groupby("district")["temp_avg"].transform(
#     lambda x: x.shift(1).rolling(5, min_periods=1).mean()
# )

# df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(
#     lambda x: x.shift(1).rolling(5, min_periods=1).mean()
# )

# df["rainfall_trend"] = df.groupby("district")["rainfall"].diff().fillna(0)
# df["temp_trend"] = df.groupby("district")["temp_avg"].diff().fillna(0)

# df["good_rain"] = (df["rainfall_7d_sum"] > 20).astype(int)

# df["ideal_temp"] = (
#     (df["temperature_min"] >= 18) &
#     (df["temperature_max"] <= 32)
# ).astype(int)

# df["soil_moisture_est"] = (
#     df["rainfall_7d_sum"] * 0.6 +
#     df["humidity_5d_avg"] * 0.3
# )

# # encoding 
# le_season = LabelEncoder()
# df["season"] = le_season.fit_transform(df["season"])

# le_district = LabelEncoder()
# df["district"] = le_district.fit_transform(df["district"])

# le_source = LabelEncoder()
# df["source_file"] = le_source.fit_transform(df["source_file"])

# df = df.fillna(0)

# # features list 
# FEATURES = [
#     'rainfall','temperature_max','temperature_min','humidity',
#     'rainfall_7d_sum','temp_5d_avg','humidity_5d_avg',
#     'rainfall_trend','temp_trend',
#     'good_rain','ideal_temp',
#     'month','day_of_year','season',
#     'soil_moisture_est','district','source_file'
# ]

# # train per crop
# crops = df["crop"].unique()

# for crop in crops:

#     print(f"\nTraining: {crop}")

#     crop_df = df[df["crop"] == crop].copy()

#     if len(crop_df) < 100:
#         print("Skipped (low data)")
#         continue

#     X = crop_df[FEATURES]
#     y = crop_df["sowing_class"]

#     le_target = LabelEncoder()
#     y_enc = le_target.fit_transform(y)

#     # TIME SPLIT
#     n = len(X)
#     train_end = int(n * 0.7)
#     val_end = int(n * 0.85)

#     X_train, X_val, X_test = X.iloc[:train_end], X.iloc[train_end:val_end], X.iloc[val_end:]
#     y_train, y_val, y_test = y_enc[:train_end], y_enc[train_end:val_end], y_enc[val_end:]

#     num_class = len(np.unique(y_enc))

#     # optuna tuning 
#     def objective(trial):
#         params = {
#             "n_estimators": trial.suggest_int("n_estimators", 200, 500),
#             "max_depth": trial.suggest_int("max_depth", 3, 8),
#             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1),
#             "subsample": trial.suggest_float("subsample", 0.7, 1.0),
#             "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
#             "objective": "multi:softprob",
#             "num_class": num_class,
#             "eval_metric": "mlogloss",
#             "random_state": 42
#         }

#         model = xgb.XGBClassifier(**params)
#         model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

#         preds = model.predict(X_val)
#         return accuracy_score(y_val, preds)

#     study = optuna.create_study(direction="maximize")
#     study.optimize(objective, n_trials=10)

#     best_params = study.best_params
#     print("Best Params:", best_params)

#     # models 
#     xgb_model = xgb.XGBClassifier(**best_params)
#     cat_model = CatBoostClassifier(iterations=300, verbose=0)
#     lgb_model = LGBMClassifier(n_estimators=300)

#     xgb_model.fit(X_train, y_train)
#     cat_model.fit(X_train, y_train)
#     lgb_model.fit(X_train, y_train)

#     # shap feature selection 
#     explainer = shap.TreeExplainer(xgb_model)
#     shap_values = explainer.shap_values(X_train)

#     if isinstance(shap_values, list):
#         shap_values = np.mean(np.abs(shap_values), axis=0)
#     else:
#         shap_values = np.abs(shap_values)

#     importance = shap_values.mean(axis=0)

#     feat_imp = pd.DataFrame({
#         "feature": FEATURES,
#         "importance": importance
#     }).sort_values(by="importance", ascending=False)

#     top_features = feat_imp.head(10)["feature"].tolist()

#     # SAVE SHAP PLOT
#     shap.summary_plot(shap_values, X_train, show=False)
#     plt.savefig(f"{SHAP_DIR}/shap_{crop}.png")
#     plt.close()

#     # stacking 
#     stack_model = StackingClassifier(
#         estimators=[
#             ("xgb", xgb_model),
#             ("cat", cat_model),
#             ("lgb", lgb_model)
#         ],
#         final_estimator=xgb.XGBClassifier(n_estimators=200),
#         n_jobs=-1
#     )

#     stack_model.fit(X_train[top_features], y_train)

#     # evaluation 
#     preds = stack_model.predict(X_test[top_features])
#     proba = stack_model.predict_proba(X_test[top_features])

#     print("Accuracy:", accuracy_score(y_test, preds))
#     print(classification_report(y_test, preds))

#     # save 
#     safe_crop = str(crop).replace(" ", "_").lower()

#     joblib.dump(stack_model, f"{MODEL_DIR}/model_{safe_crop}.pkl")
#     joblib.dump(le_target, f"{MODEL_DIR}/encoder_{safe_crop}.pkl")
#     joblib.dump(top_features, f"{MODEL_DIR}/features_{safe_crop}.pkl")

# print("\n ALL MODELS TRAINED SUCCESSFULLY")


# # predction function
# def predict_crop_sowing(input_data, model, encoder, features):
#     df = pd.DataFrame([input_data])
#     df = df.reindex(columns=features, fill_value=0)

#     proba = model.predict_proba(df)
#     pred = np.argmax(proba, axis=1)

#     label = encoder.inverse_transform(pred)[0]
#     confidence = float(np.max(proba))

#     return {
#         "prediction": label,
#         "confidence": confidence,
#         "probabilities": {
#             encoder.inverse_transform([i])[0]: float(proba[0][i])
#             for i in range(len(proba[0]))
#         }
#     }











# import pandas as pd
# import numpy as np
# import os
# import joblib
# import shap
# import optuna
# import matplotlib.pyplot as plt

# import xgboost as xgb
# from catboost import CatBoostClassifier
# from lightgbm import LGBMClassifier

# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report
# from sklearn.ensemble import StackingClassifier

# # path setup
# DATA_FOLDER = "data/processed"
# MODEL_DIR = "models"
# SHAP_DIR = "shap_outputs"

# os.makedirs(MODEL_DIR, exist_ok=True)
# os.makedirs(SHAP_DIR, exist_ok=True)

# # loading data 
# csv_files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(".csv")]

# if not csv_files:
#     raise Exception("No CSV files found")

# df_list = []

# for file in csv_files:
#     path = os.path.join(DATA_FOLDER, file)
#     print(f"Loading: {file}")

#     temp_df = pd.read_csv(path)

#     required_cols = [
#         "date", "district", "crop",
#         "rainfall", "temperature_max",
#         "temperature_min", "humidity",
#         "sowing_class"
#     ]

#     if not all(col in temp_df.columns for col in required_cols):
#         continue

#     temp_df["source_file"] = file
#     df_list.append(temp_df)

# df = pd.concat(df_list, ignore_index=True).drop_duplicates()

# # date processing 
# df["date"] = pd.to_datetime(df["date"], errors="coerce")
# df = df.dropna(subset=["date"])
# df = df.sort_values(by=["district", "date"])

# # feature engineering 
# df["month"] = df["date"].dt.month
# df["day_of_year"] = df["date"].dt.dayofyear

# def get_season(m):
#     if m in [6,7,8,9]:
#         return "kharif"
#     elif m in [10,11,12,1]:
#         return "rabi"
#     else:
#         return "zaid"

# df["season"] = df["month"].apply(get_season)

# df["temp_avg"] = (df["temperature_max"] + df["temperature_min"]) / 2

# df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(
#     lambda x: x.shift(1).rolling(7, min_periods=1).sum()
# )

# df["temp_5d_avg"] = df.groupby("district")["temp_avg"].transform(
#     lambda x: x.shift(1).rolling(5, min_periods=1).mean()
# )

# df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(
#     lambda x: x.shift(1).rolling(5, min_periods=1).mean()
# )

# df["rainfall_trend"] = df.groupby("district")["rainfall"].diff().fillna(0)
# df["temp_trend"] = df.groupby("district")["temp_avg"].diff().fillna(0)

# df["good_rain"] = (df["rainfall_7d_sum"] > 20).astype(int)

# df["ideal_temp"] = (
#     (df["temperature_min"] >= 18) &
#     (df["temperature_max"] <= 32)
# ).astype(int)

# df["soil_moisture_est"] = (
#     df["rainfall_7d_sum"] * 0.6 +
#     df["humidity_5d_avg"] * 0.3
# )

# # encoding 
# le_season = LabelEncoder()
# df["season"] = le_season.fit_transform(df["season"])

# le_district = LabelEncoder()
# df["district"] = le_district.fit_transform(df["district"])

# le_source = LabelEncoder()
# df["source_file"] = le_source.fit_transform(df["source_file"])

# df = df.fillna(0)

# # features list 
# FEATURES = [
#     'rainfall','temperature_max','temperature_min','humidity',
#     'rainfall_7d_sum','temp_5d_avg','humidity_5d_avg',
#     'rainfall_trend','temp_trend',
#     'good_rain','ideal_temp',
#     'month','day_of_year','season',
#     'soil_moisture_est','district','source_file'
# ]

# # train per crop 
# crops = df["crop"].unique()

# for crop in crops:

#     safe_crop = str(crop).replace(" ", "_").lower()
#     print(f"\n Training: {safe_crop}")

#     crop_df = df[df["crop"] == crop].copy()

#     #  small crop handling improved
#     if len(crop_df) < 50:
#         print(" Skipped (too low data)")
#         continue

#     X = crop_df[FEATURES]
#     y = crop_df["sowing_class"]

#     le_target = LabelEncoder()
#     y_enc = le_target.fit_transform(y)

#     # time split 
#     n = len(X)
#     train_end = int(n * 0.7)
#     val_end = int(n * 0.85)

#     X_train, X_val, X_test = X.iloc[:train_end], X.iloc[train_end:val_end], X.iloc[val_end:]
#     y_train, y_val, y_test = y_enc[:train_end], y_enc[train_end:val_end], y_enc[val_end:]

#     num_class = len(np.unique(y_enc))

#     # optuna 
#     def objective(trial):
#         params = {
#             "n_estimators": trial.suggest_int("n_estimators", 200, 400),
#             "max_depth": trial.suggest_int("max_depth", 3, 7),
#             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08),
#             "subsample": trial.suggest_float("subsample", 0.7, 1.0),
#             "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
#             "objective": "multi:softprob",
#             "num_class": num_class,
#             "eval_metric": "mlogloss",
#             "random_state": 42
#         }

#         model = xgb.XGBClassifier(**params)
#         model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

#         preds = model.predict(X_val)
#         return accuracy_score(y_val, preds)

#     study = optuna.create_study(direction="maximize")
#     study.optimize(objective, n_trials=10)

#     best_params = study.best_params
#     print("Best Params:", best_params)

#     # models 
#     xgb_model = xgb.XGBClassifier(**best_params)
#     cat_model = CatBoostClassifier(iterations=300, verbose=0)
#     lgb_model = LGBMClassifier(n_estimators=300)

#     xgb_model.fit(X_train, y_train)
#     cat_model.fit(X_train, y_train)
#     lgb_model.fit(X_train, y_train)

#     # shap
#     X_small = X_train.sample(frac=0.5, random_state=42)

#     explainer = shap.TreeExplainer(xgb_model)
#     shap_values = explainer.shap_values(X_small)

#     if isinstance(shap_values, list):
#         shap_values = np.mean(np.abs(shap_values), axis=0)
#     else:
#         shap_values = np.abs(shap_values)

#     importance = shap_values.mean(axis=0)

#     feat_imp = pd.DataFrame({
#         "feature": FEATURES,
#         "importance": importance
#     }).sort_values(by="importance", ascending=False)

#     top_features = feat_imp.head(10)["feature"].tolist()

#     # shap plot
#     shap.summary_plot(shap_values, X_small, show=False)
#     plt.savefig(f"{SHAP_DIR}/shap_{safe_crop}.png")
#     plt.close()

#     # stacking 
#     stack_model = StackingClassifier(
#         estimators=[
#             ("xgb", xgb_model),
#             ("cat", cat_model),
#             ("lgb", lgb_model)
#         ],
#         final_estimator=xgb.XGBClassifier(n_estimators=200),
#         n_jobs=-1
#     )

#     stack_model.fit(X_train[top_features], y_train)

#     # evaluation
#     preds = stack_model.predict(X_test[top_features])

#     print("Accuracy:", accuracy_score(y_test, preds))
#     print(classification_report(y_test, preds))

#     # save 
#     joblib.dump(stack_model, f"{MODEL_DIR}/model_{safe_crop}.pkl")
#     joblib.dump(le_target, f"{MODEL_DIR}/encoder_{safe_crop}.pkl")
#     joblib.dump(top_features, f"{MODEL_DIR}/features_{safe_crop}.pkl")

# print("\n ALL MODELS TRAINED SUCCESSFULLY")






# import pandas as pd
# import numpy as np
# import os
# import joblib
# import shap
# import optuna
# import matplotlib.pyplot as plt

# import xgboost as xgb
# from catboost import CatBoostClassifier
# from lightgbm import LGBMClassifier

# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report
# from sklearn.ensemble import StackingClassifier

# # path setup
# DATA_FOLDER = "data/processed"
# MODEL_DIR = "models"
# SHAP_DIR = "shap_outputs"

# os.makedirs(MODEL_DIR, exist_ok=True)
# os.makedirs(SHAP_DIR, exist_ok=True)

# # load csv files
# csv_files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(".csv")]

# if not csv_files:
#     raise Exception("no csv files found")

# print(f"total files found: {len(csv_files)}")

# df_list = []

# # required columns
# required_cols = [
#     "date", "district", "crop",
#     "rainfall", "temperature_max",
#     "temperature_min", "humidity",
#     "sowing_class"
# ]

# # column mapping (auto fix)
# column_mapping = {
#     "temp_max": "temperature_max",
#     "max_temp": "temperature_max",
#     "temp_min": "temperature_min",
#     "min_temp": "temperature_min",
#     "hum": "humidity",
#     "rain": "rainfall",
#     "label": "sowing_class",
#     "sowing": "sowing_class"
# }

# # read files
# for file in csv_files:
#     path = os.path.join(DATA_FOLDER, file)
#     print(f"\nloading: {file}")

#     try:
#         temp_df = pd.read_csv(path)
#     except Exception as e:
#         print(f"error reading {file}: {e}")
#         continue

#     # clean column names
#     temp_df.columns = temp_df.columns.str.strip().str.lower()

#     # rename columns automatically
#     temp_df.rename(columns=column_mapping, inplace=True)

#     print("columns:", temp_df.columns.tolist())

#     # check required columns
#     missing = [col for col in required_cols if col not in temp_df.columns]

#     if missing:
#         print(f"skipped {file}, missing columns: {missing}")
#         continue
#     else:
#         print(f"accepted {file}")

#     temp_df["source_file"] = file
#     df_list.append(temp_df)

# # safety check
# if not df_list:
#     raise Exception("no valid data found after filtering. check column names")

# # concat safely
# df = pd.concat(df_list, ignore_index=True).drop_duplicates()

# print(f"\ntotal data shape: {df.shape}")

# # date processing
# df["date"] = pd.to_datetime(df["date"], errors="coerce")
# df = df.dropna(subset=["date"])
# df = df.sort_values(by=["district", "date"])

# # feature engineering
# df["month"] = df["date"].dt.month
# df["day_of_year"] = df["date"].dt.dayofyear

# def get_season(m):
#     if m in [6,7,8,9]:
#         return "kharif"
#     elif m in [10,11,12,1]:
#         return "rabi"
#     else:
#         return "zaid"

# df["season"] = df["month"].apply(get_season)

# df["temp_avg"] = (df["temperature_max"] + df["temperature_min"]) / 2

# df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(
#     lambda x: x.shift(1).rolling(7, min_periods=1).sum()
# )

# df["temp_5d_avg"] = df.groupby("district")["temp_avg"].transform(
#     lambda x: x.shift(1).rolling(5, min_periods=1).mean()
# )

# df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(
#     lambda x: x.shift(1).rolling(5, min_periods=1).mean()
# )

# df["rainfall_trend"] = df.groupby("district")["rainfall"].diff().fillna(0)
# df["temp_trend"] = df.groupby("district")["temp_avg"].diff().fillna(0)

# df["good_rain"] = (df["rainfall_7d_sum"] > 20).astype(int)

# df["ideal_temp"] = (
#     (df["temperature_min"] >= 18) &
#     (df["temperature_max"] <= 32)
# ).astype(int)

# df["soil_moisture_est"] = (
#     df["rainfall_7d_sum"] * 0.6 +
#     df["humidity_5d_avg"] * 0.3
# )

# # encoding
# le_season = LabelEncoder()
# df["season"] = le_season.fit_transform(df["season"])

# le_district = LabelEncoder()
# df["district"] = le_district.fit_transform(df["district"])

# le_source = LabelEncoder()
# df["source_file"] = le_source.fit_transform(df["source_file"])

# df = df.fillna(0)

# # features
# FEATURES = [
#     'rainfall','temperature_max','temperature_min','humidity',
#     'rainfall_7d_sum','temp_5d_avg','humidity_5d_avg',
#     'rainfall_trend','temp_trend',
#     'good_rain','ideal_temp',
#     'month','day_of_year','season',
#     'soil_moisture_est','district','source_file'
# ]

# # training
# crops = df["crop"].unique()

# for crop in crops:

#     safe_crop = str(crop).replace(" ", "_").lower()
#     print(f"\ntraining: {safe_crop}")

#     crop_df = df[df["crop"] == crop].copy()

#     if len(crop_df) < 50:
#         print("skipped (low data)")
#         continue

#     X = crop_df[FEATURES]
#     y = crop_df["sowing_class"]

#     le_target = LabelEncoder()
#     y_enc = le_target.fit_transform(y)

#     n = len(X)
#     train_end = int(n * 0.7)
#     val_end = int(n * 0.85)

#     X_train, X_val, X_test = X.iloc[:train_end], X.iloc[train_end:val_end], X.iloc[val_end:]
#     y_train, y_val, y_test = y_enc[:train_end], y_enc[train_end:val_end], y_enc[val_end:]

#     num_class = len(np.unique(y_enc))

#     def objective(trial):
#         params = {
#             "n_estimators": trial.suggest_int("n_estimators", 200, 400),
#             "max_depth": trial.suggest_int("max_depth", 3, 7),
#             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08),
#             "subsample": trial.suggest_float("subsample", 0.7, 1.0),
#             "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
#             "objective": "multi:softprob",
#             "num_class": num_class,
#             "eval_metric": "mlogloss",
#             "random_state": 42
#         }

#         model = xgb.XGBClassifier(**params)
#         model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
#         preds = model.predict(X_val)
#         return accuracy_score(y_val, preds)

#     study = optuna.create_study(direction="maximize")
#     study.optimize(objective, n_trials=10)

#     best_params = study.best_params
#     print("best params:", best_params)

#     xgb_model = xgb.XGBClassifier(**best_params)
#     cat_model = CatBoostClassifier(iterations=300, verbose=0)
#     lgb_model = LGBMClassifier(n_estimators=300)

#     xgb_model.fit(X_train, y_train)
#     cat_model.fit(X_train, y_train)
#     lgb_model.fit(X_train, y_train)

#     # shap
#     X_small = X_train.sample(frac=0.5, random_state=42)

#     explainer = shap.TreeExplainer(xgb_model)
#     shap_values = explainer.shap_values(X_small)

#     if isinstance(shap_values, list):
#         shap_values = np.mean(np.abs(shap_values), axis=0)
#     else:
#         shap_values = np.abs(shap_values)

#     importance = shap_values.mean(axis=0)

#     feat_imp = pd.DataFrame({
#         "feature": FEATURES,
#         "importance": importance
#     }).sort_values(by="importance", ascending=False)

#     top_features = feat_imp.head(10)["feature"].tolist()

#     shap.summary_plot(shap_values, X_small, show=False)
#     plt.savefig(f"{SHAP_DIR}/shap_{safe_crop}.png")
#     plt.close()

#     # stacking
#     stack_model = StackingClassifier(
#         estimators=[
#             ("xgb", xgb_model),
#             ("cat", cat_model),
#             ("lgb", lgb_model)
#         ],
#         final_estimator=xgb.XGBClassifier(n_estimators=200),
#         n_jobs=-1
#     )

#     stack_model.fit(X_train[top_features], y_train)

#     preds = stack_model.predict(X_test[top_features])

#     print("accuracy:", accuracy_score(y_test, preds))
#     print(classification_report(y_test, preds))

#     joblib.dump(stack_model, f"{MODEL_DIR}/model_{safe_crop}.pkl")
#     joblib.dump(le_target, f"{MODEL_DIR}/encoder_{safe_crop}.pkl")
#     joblib.dump(top_features, f"{MODEL_DIR}/features_{safe_crop}.pkl")

# print("\nall models trained successfully")







import pandas as pd
import numpy as np
import os
import joblib
import xgboost as xgb

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# =========================
# 📁 PATHS
# =========================

DATA_FOLDER = "data/processed"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

# =========================
# 📥 LOAD DATA
# =========================

csv_files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(".csv")]

df_list = []

column_mapping = {
    "temp_max": "temperature_max",
    "max_temp": "temperature_max",
    "temp_min": "temperature_min",
    "min_temp": "temperature_min",
    "hum": "humidity",
    "rain": "rainfall"
}

for file in csv_files:
    path = os.path.join(DATA_FOLDER, file)
    print(f"\nLoading: {file}")

    try:
        df_temp = pd.read_csv(path)
    except:
        print("❌ Error reading file")
        continue

    df_temp.columns = df_temp.columns.str.strip().str.lower()
    df_temp.rename(columns=column_mapping, inplace=True)

    print("Columns:", df_temp.columns.tolist())

    required = ["date","district","crop","rainfall","temperature_max","temperature_min","humidity"]

    missing = [col for col in required if col not in df_temp.columns]

    if missing:
        print(f"❌ skipped {file}, missing: {missing}")
        continue

    print(f"✅ accepted {file}")
    df_list.append(df_temp)

# safety check
if not df_list:
    raise Exception("🚨 No valid data found. Check column names.")

# combine
df = pd.concat(df_list, ignore_index=True).drop_duplicates()

print("\nFinal Dataset Shape:", df.shape)

# =========================
# 🧹 CLEANING
# =========================

# remove useless columns
DROP_COLUMNS = [
    "temperature",
    "lat","long",
    "day","day_of_week","week_of_year",
    "ssoil_typeoil type",
    "behaviour","texture"
]

for col in DROP_COLUMNS:
    if col in df.columns:
        df.drop(columns=[col], inplace=True)

# date
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date"])

df["month"] = df["date"].dt.month
df["day_of_year"] = df["date"].dt.dayofyear

# season
def get_season(m):
    if m in [6,7,8,9]:
        return "kharif"
    elif m in [10,11,12,1]:
        return "rabi"
    else:
        return "zaid"

df["season"] = df["month"].apply(get_season)

# feature engineering
df["temp_range"] = df["temperature_max"] - df["temperature_min"]

df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(
    lambda x: x.shift(1).rolling(7, min_periods=1).sum()
)

df["temp_5d_avg"] = df.groupby("district")["temperature_max"].transform(
    lambda x: x.shift(1).rolling(5, min_periods=1).mean()
)

df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(
    lambda x: x.shift(1).rolling(5, min_periods=1).mean()
)

df["soil_moisture_est"] = (
    df["rainfall_7d_sum"] * 0.6 +
    df["humidity_5d_avg"] * 0.3
)

# 🔥 reduce overfitting
df["temp_5d_avg"] += np.random.normal(0, 0.5, len(df))
df["rainfall_7d_sum"] += np.random.normal(0, 1, len(df))

# encoding
le_season = LabelEncoder()
df["season"] = le_season.fit_transform(df["season"])

# ❌ REMOVE DISTRICT (VERY IMPORTANT)
# df["district"] = le_district.fit_transform(df["district"])

df = df.fillna(0)

# =========================
# 🎯 FEATURES
# =========================

FEATURES = [
    "rainfall",
    "temperature_max",
    "temperature_min",
    "humidity",
    "temp_range",
    "rainfall_7d_sum",
    "temp_5d_avg",
    "humidity_5d_avg",
    "soil_moisture_est",
    "month",
    "day_of_year",
    "season"
]

# target
le_crop = LabelEncoder()
df["crop_encoded"] = le_crop.fit_transform(df["crop"])

X = df[FEATURES]
y = df["crop_encoded"]

# =========================
# 🔀 SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# 🤖 MODEL
# =========================

model = xgb.XGBClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss",
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# 📊 EVALUATION
# =========================

preds = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, preds))
print(classification_report(y_test, preds))

# =========================
# 🌾 RECOMMENDATION
# =========================

def recommend_top_crops(input_df):

    probs = model.predict_proba(input_df)[0]

    # 🔥 FIX OVERCONFIDENCE
    probs = np.power(probs, 0.5)
    probs = probs + 0.05
    probs = probs / probs.sum()

    top_idx = np.argsort(probs)[-3:][::-1]

    crops = le_crop.inverse_transform(top_idx)
    scores = probs[top_idx]

    return list(zip(crops, scores))

# test
sample = X_test.iloc[[0]]
result = recommend_top_crops(sample)

print("\n🌾 Top Crop Recommendations:")
for crop, score in result:
    print(f"{crop} → {round(score,3)}")

# =========================
# 💾 SAVE
# =========================

joblib.dump(model, f"{MODEL_DIR}/multi_crop_model.pkl")
joblib.dump(le_crop, f"{MODEL_DIR}/crop_encoder.pkl")
joblib.dump(FEATURES, f"{MODEL_DIR}/features.pkl")

print("\n✅ Model saved successfully")