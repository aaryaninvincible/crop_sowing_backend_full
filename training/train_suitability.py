# import pandas as pd
# import numpy as np
# import os
# import joblib
# import shap

# import xgboost as xgb
# from catboost import CatBoostClassifier
# from lightgbm import LGBMClassifier

# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# from pathlib import Path

# # ==============================
# # PATH SETUP
# # ==============================
# BASE_DIR = Path(__file__).resolve().parent
# DATA_FOLDER = BASE_DIR.parent / "data"
# MODEL_PATH = BASE_DIR / "models" / "suitability_model.pkl"

# os.makedirs(BASE_DIR / "models", exist_ok=True)

# # ==============================
# # LOAD CSV FILES
# # ==============================
# csv_files = list(DATA_FOLDER.glob("*.csv"))

# if len(csv_files) == 0:
#     raise Exception("No CSV files found")

# required_cols = [
#     "date","district","rainfall",
#     "temperature_max","temperature_min",
#     "humidity"
# ]

# df_list = []

# for file in csv_files:
#     try:
#         print(f"Loading: {file.name}")
#         temp_df = pd.read_csv(file)

#         missing = [col for col in required_cols if col not in temp_df.columns]
#         if missing:
#             print(f"Skipped {file.name}, missing: {missing}")
#             continue

#         df_list.append(temp_df)

#     except Exception as e:
#         print(f"Error in {file.name}: {e}")

# if len(df_list) == 0:
#     raise Exception("No valid CSV data found")

# # ==============================
# # COMBINE DATA
# # ==============================
# data = pd.concat(df_list, ignore_index=True)
# data = data.drop_duplicates().reset_index(drop=True)

# print(f"Total rows loaded: {len(data)}")

# # ==============================
# # CREATE SUITABILITY CLASS
# # ==============================
# def create_suitability(df):
#     df = df.copy()

#     df["temp_avg"] = (df["temperature_max"] + df["temperature_min"]) / 2

#     def assign(row):
#         temp = row["temp_avg"]
#         rain = row["rainfall"]
#         humidity = row["humidity"]

#         if (20 <= temp <= 30) and (50 <= rain <= 200) and (40 <= humidity <= 80):
#             return "Highly Suitable"

#         elif (15 <= temp <= 35) and (20 <= rain <= 300):
#             return "Moderately Suitable"

#         else:
#             return "Not Suitable"

#     df["suitability_class"] = df.apply(assign, axis=1)
#     return df

# data = create_suitability(data)

# # ==============================
# # CLEANING
# # ==============================
# data["date"] = pd.to_datetime(data["date"])

# data = data[(data["rainfall"] >= 0) & (data["rainfall"] <= 500)]
# data = data[(data["temperature_max"] <= 60)]
# data = data[(data["temperature_min"] >= -10)]

# data = data.sort_values(["district", "date"]).reset_index(drop=True)

# # ==============================
# # TRAIN TEST SPLIT
# # ==============================
# split_idx = int(len(data) * 0.8)

# train_data = data.iloc[:split_idx].copy()
# test_data = data.iloc[split_idx:].copy()

# # ==============================
# # ENCODING
# # ==============================
# le_district = LabelEncoder()
# train_data["district"] = le_district.fit_transform(train_data["district"])
# test_data["district"] = le_district.transform(test_data["district"])

# # ==============================
# # FEATURE ENGINEERING
# # ==============================
# def create_features(df):
#     df = df.copy()

#     df["month"] = df["date"].dt.month
#     df["day_of_year"] = df["date"].dt.dayofyear

#     df["temp_avg"] = (df["temperature_max"] + df["temperature_min"]) / 2

#     df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.rolling(7, min_periods=3).sum()
#     )

#     df["temp_5d_avg"] = df.groupby("district")["temp_avg"].transform(
#         lambda x: x.rolling(5, min_periods=3).mean()
#     )

#     df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(
#         lambda x: x.rolling(5, min_periods=3).mean()
#     )

#     df["rainfall_trend"] = df.groupby("district")["rainfall"].diff()
#     df["temp_trend"] = df.groupby("district")["temp_avg"].diff()

#     for lag in [1, 2, 3]:
#         df[f"rainfall_lag{lag}"] = df.groupby("district")["rainfall"].shift(lag)
#         df[f"temp_lag{lag}"] = df.groupby("district")["temp_avg"].shift(lag)
#         df[f"humidity_lag{lag}"] = df.groupby("district")["humidity"].shift(lag)

#     df["gdd"] = df["temp_avg"] - 10
#     df["temp_range"] = df["temperature_max"] - df["temperature_min"]

#     df["rainfall_intensity"] = df["rainfall"] / (df["rainfall_7d_sum"] + 1)

#     df["good_rain"] = (df["rainfall"] > 5).astype(int)

#     df["ideal_temp"] = (
#         (df["temperature_min"] >= 18) &
#         (df["temperature_max"] <= 32)
#     ).astype(int)

#     df["soil_moisture_est"] = (
#         0.6 * df["rainfall_7d_sum"] +
#         0.25 * df["humidity_5d_avg"] -
#         0.15 * df["temperature_max"]
#     )

#     return df

# train_data = create_features(train_data)
# test_data = create_features(test_data)

# train_data = train_data.bfill().ffill()
# test_data = test_data.bfill().ffill()

# # ==============================
# # FEATURES
# # ==============================
# FEATURES = [
#     'rainfall','temperature_max','temperature_min','humidity',
#     'rainfall_7d_sum','temp_5d_avg','humidity_5d_avg',
#     'rainfall_trend','temp_trend',
#     'rainfall_lag1','rainfall_lag2','rainfall_lag3',
#     'temp_lag1','temp_lag2','temp_lag3',
#     'humidity_lag1','humidity_lag2','humidity_lag3',
#     'gdd','temp_range','rainfall_intensity',
#     'good_rain','ideal_temp',
#     'soil_moisture_est',
#     'month','day_of_year',
#     'district'
# ]

# train_data = train_data.dropna()
# test_data = test_data.dropna()

# X_train = train_data[FEATURES]
# X_test = test_data[FEATURES]

# # ==============================
# # TARGET
# # ==============================
# le_target = LabelEncoder()
# y_train = le_target.fit_transform(train_data["suitability_class"])
# y_test = le_target.transform(test_data["suitability_class"])

# # ==============================
# # MODELS
# # ==============================
# xgb_model = xgb.XGBClassifier(n_estimators=300)
# cat_model = CatBoostClassifier(iterations=300, verbose=0)
# lgb_model = LGBMClassifier(n_estimators=300)

# xgb_model.fit(X_train, y_train)
# cat_model.fit(X_train, y_train)
# lgb_model.fit(X_train, y_train)

# # ==============================
# # ENSEMBLE
# # ==============================
# xgb_p = xgb_model.predict_proba(X_test)
# cat_p = cat_model.predict_proba(X_test)
# lgb_p = lgb_model.predict_proba(X_test)

# y_pred = np.argmax(0.4*xgb_p + 0.3*cat_p + 0.3*lgb_p, axis=1)

# print("\nAccuracy:", accuracy_score(y_test, y_pred))
# print(classification_report(y_test, y_pred))

# print("\nConfusion Matrix:")
# print(confusion_matrix(y_test, y_pred))

# # ==============================
# # SAVE MODEL
# # ==============================
# joblib.dump({
#     "xgb": xgb_model,
#     "cat": cat_model,
#     "lgb": lgb_model,
#     "features": FEATURES,
#     "district_encoder": le_district,
#     "target_encoder": le_target
# }, MODEL_PATH)

# print("\nModel saved successfully")

# # ==============================
# # SAMPLE PREDICTION
# # ==============================
# sample = X_test.iloc[0]

# proba = (
#     0.4*xgb_model.predict_proba([sample]) +
#     0.3*cat_model.predict_proba([sample]) +
#     0.3*lgb_model.predict_proba([sample])
# )

# pred = np.argmax(proba)
# label = le_target.inverse_transform([pred])[0]

# print("\nFINAL RESULT")
# print("Suitability:", label)
# print("Probability:", proba[0][pred])



# import pandas as pd
# import numpy as np
# import os
# import joblib

# import xgboost as xgb
# from catboost import CatBoostClassifier
# from lightgbm import LGBMClassifier

# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report
# from sklearn.ensemble import StackingClassifier
# from sklearn.model_selection import StratifiedKFold
# from pathlib import Path
# import shap

# # ==============================
# # PATH SETUP
# # ==============================
# BASE_DIR = Path(__file__).resolve().parent
# DATA_FOLDER = BASE_DIR.parent / "data"
# MODEL_PATH = BASE_DIR / "models" / "ultimate_model.pkl"

# os.makedirs(BASE_DIR / "models", exist_ok=True)

# # ==============================
# # LOAD DATA
# # ==============================
# csv_files = list(DATA_FOLDER.glob("*.csv"))

# required_cols = [
#     "date","district","rainfall",
#     "temperature_max","temperature_min",
#     "humidity"
# ]

# df_list = []
# for file in csv_files:
#     df = pd.read_csv(file)
#     if all(col in df.columns for col in required_cols):
#         df_list.append(df)

# data = pd.concat(df_list).drop_duplicates()

# # ==============================
# # TARGET (SCORING BASED)
# # ==============================
# data["temp_avg"] = (data["temperature_max"] + data["temperature_min"]) / 2

# def assign_score(row):
#     score = 0

#     if 20 <= row["temp_avg"] <= 30:
#         score += 2
#     elif 15 <= row["temp_avg"] <= 35:
#         score += 1

#     if 60 <= row["rainfall"] <= 150:
#         score += 2
#     elif 30 <= row["rainfall"] <= 250:
#         score += 1

#     if 40 <= row["humidity"] <= 70:
#         score += 2
#     elif 30 <= row["humidity"] <= 80:
#         score += 1

#     if score >= 5:
#         return "Highly Suitable"
#     elif score >= 3:
#         return "Moderately Suitable"
#     else:
#         return "Not Suitable"

# data["suitability_class"] = data.apply(assign_score, axis=1)

# # ==============================
# # CLEAN
# # ==============================
# data["date"] = pd.to_datetime(data["date"])
# data = data.sort_values(["district", "date"])

# # ==============================
# # SPLIT
# # ==============================
# split_date = data["date"].quantile(0.8)
# train = data[data["date"] <= split_date]
# test = data[data["date"] > split_date]

# # ==============================
# # ENCODE
# # ==============================
# le_district = LabelEncoder()
# train["district"] = le_district.fit_transform(train["district"])

# def safe_encode(x):
#     return le_district.transform([x])[0] if x in le_district.classes_ else -1

# test["district"] = test["district"].apply(safe_encode)

# # ==============================
# # ADVANCED FEATURES
# # ==============================
# def create_features(df):
#     df = df.copy()

#     df["month"] = df["date"].dt.month
#     df["temp_avg"] = (df["temperature_max"] + df["temperature_min"]) / 2

#     df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.rolling(7, min_periods=1).sum()
#     )

#     df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(
#         lambda x: x.rolling(5, min_periods=1).mean()
#     )

#     df["soil_moisture_est"] = (
#         0.6 * df["rainfall_7d_sum"] +
#         0.25 * df["humidity_5d_avg"] -
#         0.15 * df["temperature_max"]
#     )

#     # 🔥 NEW FEATURES
#     df["temp_stress"] = np.abs(df["temp_avg"] - 25)

#     df["rainfall_variability"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.rolling(7, min_periods=1).std()
#     ).fillna(0)

#     df["humidity_temp_interaction"] = df["humidity"] * df["temp_avg"]

#     df["rainfall_temp_ratio"] = df["rainfall"] / (df["temp_avg"] + 1)

#     return df

# train = create_features(train).fillna(0)
# test = create_features(test).fillna(0)

# FEATURES = [
#     "rainfall","temperature_max","temperature_min","humidity",
#     "rainfall_7d_sum","humidity_5d_avg","soil_moisture_est",
#     "temp_stress","rainfall_variability",
#     "humidity_temp_interaction","rainfall_temp_ratio",
#     "month","district"
# ]

# X_train = train[FEATURES]
# X_test = test[FEATURES]

# le_target = LabelEncoder()
# y_train = le_target.fit_transform(train["suitability_class"])
# y_test = le_target.transform(test["suitability_class"])

# # ==============================
# # SHAP FEATURE SELECTION
# # ==============================
# xgb_base = xgb.XGBClassifier(n_estimators=300)
# xgb_base.fit(X_train, y_train)

# explainer = shap.TreeExplainer(xgb_base)
# shap_values = explainer.shap_values(X_train.sample(200))

# importance = np.abs(shap_values).mean(axis=0)

# feat_imp = pd.DataFrame({
#     "feature": FEATURES,
#     "importance": importance
# }).sort_values(by="importance", ascending=False)

# top_features = feat_imp.head(10)["feature"].tolist()

# print("\nTop Features:", top_features)

# X_train = X_train[top_features]
# X_test = X_test[top_features]

# # ==============================
# # STACKING (UPGRADED)
# # ==============================
# cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# stack_model = StackingClassifier(
#     estimators=[
#         ("xgb", xgb.XGBClassifier(n_estimators=300)),
#         ("cat", CatBoostClassifier(iterations=300, verbose=0)),
#         ("lgb", LGBMClassifier(n_estimators=300))
#     ],
#     final_estimator=xgb.XGBClassifier(n_estimators=200),  # 🔥 upgrade
#     cv=cv,
#     n_jobs=-1
# )

# stack_model.fit(X_train, y_train)

# # ==============================
# # EVALUATION
# # ==============================
# y_pred = stack_model.predict(X_test)

# print("\nAccuracy:", accuracy_score(y_test, y_pred))
# print(classification_report(y_test, y_pred))

# # ==============================
# # SAVE
# # ==============================
# joblib.dump({
#     "model": stack_model,
#     "features": top_features,
#     "district_encoder": le_district,
#     "target_encoder": le_target
# }, MODEL_PATH)

# print("\n🔥 MODEL READY (HIGH ACCURACY)")

# # ==============================
# # SAMPLE
# # ==============================
# sample = pd.DataFrame([X_test.iloc[0]])

# pred = stack_model.predict(sample)
# label = le_target.inverse_transform(pred)[0]

# print("\nFINAL RESULT:", label)











# import pandas as pd
# import numpy as np
# import os
# import joblib
# import matplotlib.pyplot as plt

# import xgboost as xgb
# from catboost import CatBoostClassifier
# from lightgbm import LGBMClassifier

# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report
# from sklearn.ensemble import StackingClassifier
# from sklearn.model_selection import StratifiedKFold
# from pathlib import Path
# import shap

# # path setup 
# BASE_DIR = Path(__file__).resolve().parent
# DATA_FOLDER = BASE_DIR.parent / "data"
# MODEL_PATH = BASE_DIR / "models" / "suitability_model.pkl"

# os.makedirs(BASE_DIR / "models", exist_ok=True)

# # loading data
# dataset_folder = "data/processed"

# csv_files = []
# for root, dirs, files in os.walk(dataset_folder):
#     for file in files:
#         if file.endswith(".csv"):
#             csv_files.append(os.path.join(root, file))

# df_list = []
# for file in csv_files:
#     print("Loading:", file)
#     temp_df = pd.read_csv(file, engine='python', encoding='latin1', on_bad_lines='skip')
#     df_list.append(temp_df)

# df = pd.concat(df_list, ignore_index=True)
# print("Dataset shape:", df.shape)

# required_cols = [
#     "date", "district", "rainfall",
#     "temperature_max", "temperature_min",
#     "humidity"
# ]

# df_list = []
# for file in csv_files:
#     try:
#         df = pd.read_csv(file)
#         if all(col in df.columns for col in required_cols):
#             df_list.append(df)
#     except:
#         continue

# data = pd.concat(df_list).drop_duplicates()

# # target creation 
# data["temp_avg"] = (data["temperature_max"] + data["temperature_min"]) / 2

# def assign_score(row):
#     score = 0

#     if 20 <= row["temp_avg"] <= 30:
#         score += 2
#     elif 15 <= row["temp_avg"] <= 35:
#         score += 1

#     if 60 <= row["rainfall"] <= 150:
#         score += 2
#     elif 30 <= row["rainfall"] <= 250:
#         score += 1

#     if 40 <= row["humidity"] <= 70:
#         score += 2
#     elif 30 <= row["humidity"] <= 80:
#         score += 1

#     if score >= 5:
#         return "Highly Suitable"
#     elif score >= 3:
#         return "Moderately Suitable"
#     else:
#         return "Not Suitable"

# data["suitability_class"] = data.apply(assign_score, axis=1)

# # cleanig and sorting 
# data["date"] = pd.to_datetime(data["date"])
# data = data.sort_values(["district", "date"]).reset_index(drop=True)

# # micro climate visualisation
# plt.figure()
# plt.plot(data["date"], data["rainfall"])
# plt.title("Rainfall Trend")
# plt.xlabel("Date")
# plt.ylabel("Rainfall")
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()

# plt.figure()
# plt.plot(data["date"], data["temp_avg"])
# plt.title("Temperature Trend")
# plt.xlabel("Date")
# plt.ylabel("Temperature")
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()

# # train test split 
# split_date = data["date"].quantile(0.8)
# train = data[data["date"] <= split_date].copy()
# test = data[data["date"] > split_date].copy()

# # encoding 
# le_district = LabelEncoder()
# train["district"] = le_district.fit_transform(train["district"])

# def safe_encode(x):
#     return le_district.transform([x])[0] if x in le_district.classes_ else 0

# test["district"] = test["district"].apply(safe_encode)

# # feature engineering 
# def create_features(df):
#     df = df.copy()

#     df["month"] = df["date"].dt.month
#     df["temp_avg"] = (df["temperature_max"] + df["temperature_min"]) / 2

#     df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.shift(1).rolling(7, min_periods=1).sum()
#     )

#     df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(
#         lambda x: x.shift(1).rolling(5, min_periods=1).mean()
#     )

#     df["soil_moisture_est"] = (
#         0.6 * df["rainfall_7d_sum"] +
#         0.25 * df["humidity_5d_avg"] -
#         0.15 * df["temperature_max"]
#     )

#     df["temp_stress"] = np.abs(df["temp_avg"] - 25)

#     df["rainfall_variability"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.shift(1).rolling(7, min_periods=1).std()
#     ).fillna(0)

#     df["humidity_temp_interaction"] = df["humidity"] * df["temp_avg"]
#     df["rainfall_temp_ratio"] = df["rainfall"] / (df["temp_avg"] + 1)

#     return df.fillna(0)

# train = create_features(train)
# test = create_features(test)

# FEATURES = [
#     "rainfall","temperature_max","temperature_min","humidity",
#     "rainfall_7d_sum","humidity_5d_avg","soil_moisture_est",
#     "temp_stress","rainfall_variability",
#     "humidity_temp_interaction","rainfall_temp_ratio",
#     "month","district"
# ]

# X_train = train[FEATURES]
# X_test = test[FEATURES]

# # target encode 
# le_target = LabelEncoder()
# y_train = le_target.fit_transform(train["suitability_class"])
# y_test = le_target.transform(test["suitability_class"])

# # shap feature seaction 
# xgb_base = xgb.XGBClassifier(n_estimators=200)
# xgb_base.fit(X_train, y_train)

# explainer = shap.TreeExplainer(xgb_base)
# X_sample = X_train.sample(min(200, len(X_train)))

# shap_values = explainer.shap_values(X_sample)

# importance = np.abs(shap_values).mean(axis=0)

# importance = np.array(importance).flatten()

# feat_imp = pd.DataFrame({
#     "feature": FEATURES,
#     "importance": importance
# }).sort_values(by="importance", ascending=False)

# #  Feature importance plot
# plt.figure()
# plt.barh(feat_imp["feature"], feat_imp["importance"])
# plt.title("Feature Importance (SHAP)")
# plt.xlabel("Importance")
# plt.gca().invert_yaxis()
# plt.tight_layout()
# plt.show()

# top_features = feat_imp.head(10)["feature"].tolist()

# X_train = X_train[top_features]
# X_test = X_test[top_features]

# # stacking model 
# cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# stack_model = StackingClassifier(
#     estimators=[
#         ("xgb", xgb.XGBClassifier(n_estimators=300)),
#         ("cat", CatBoostClassifier(iterations=300, verbose=0)),
#         ("lgb", LGBMClassifier(n_estimators=300))
#     ],
#     final_estimator=xgb.XGBClassifier(n_estimators=200),
#     cv=cv,
#     n_jobs=-1
# )

# stack_model.fit(X_train, y_train)

# # evaluation 
# y_pred = stack_model.predict(X_test)

# acc = accuracy_score(y_test, y_pred)
# print("\nAccuracy:", acc)
# print(classification_report(y_test, y_pred))

# # Accuracy plot
# plt.figure()
# plt.bar(["Accuracy"], [acc])
# plt.title("Model Accuracy")
# plt.ylabel("Score")
# plt.tight_layout()
# plt.show()

# # save model
# joblib.dump({
#     "model": stack_model,
#     "features": top_features,
#     "district_encoder": le_district,
#     "target_encoder": le_target
# }, MODEL_PATH)

# print("\n MODEL SAVED SUCCESSFULLY")

# # prediction function
# def predict_suitability(input_data, model_path=MODEL_PATH):
#     saved = joblib.load(model_path)

#     model = saved["model"]
#     features = saved["features"]
#     encoder = saved["target_encoder"]

#     df = pd.DataFrame([input_data])
#     df = df.reindex(columns=features, fill_value=0)

#     proba = model.predict_proba(df)
#     pred = np.argmax(proba, axis=1)

#     label = encoder.inverse_transform(pred)[0]
#     confidence = float(np.max(proba))

#     probs = {
#         encoder.inverse_transform([i])[0]: float(proba[0][i])
#         for i in range(len(proba[0]))
#     }

#     #  Prediction visualization
#     plt.figure()
#     plt.bar(probs.keys(), probs.values())
#     plt.title("Suitability Prediction Probabilities")
#     plt.xlabel("Classes")
#     plt.ylabel("Probability")
#     plt.tight_layout()
#     plt.show()

#     return {
#         "prediction": label,
#         "confidence": confidence,
#         "probabilities": probs
#     }




# import pandas as pd
# import numpy as np
# import os
# import joblib

# import xgboost as xgb
# from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, f1_score
# from pathlib import Path

# # ================= PATH =================
# BASE_DIR = Path(__file__).resolve().parent
# MODEL_PATH = BASE_DIR / "models" / "suitability_model.pkl"
# os.makedirs(BASE_DIR / "models", exist_ok=True)

# # ================= LOAD DATA =================
# dataset_folder = "data/processed"

# csv_files = [
#     os.path.join(root, file)
#     for root, _, files in os.walk(dataset_folder)
#     for file in files if file.endswith(".csv")
# ]

# required_cols = [
#     "date", "district", "rainfall",
#     "temperature_max", "temperature_min",
#     "humidity"
# ]

# df_list = []
# for file in csv_files:
#     try:
#         df = pd.read_csv(file)
#         if all(col in df.columns for col in required_cols):
#             df_list.append(df)
#     except:
#         continue

# data = pd.concat(df_list).drop_duplicates().reset_index(drop=True)
# print("Dataset shape:", data.shape)

# # ================= TARGET =================
# data["temp_avg"] = (data["temperature_max"] + data["temperature_min"]) / 2

# def assign_score(row):
#     score = 0

#     if 22 <= row["temp_avg"] <= 28:
#         score += 2
#     elif 18 <= row["temp_avg"] <= 32:
#         score += 1

#     if 70 <= row["rainfall"] <= 140:
#         score += 2
#     elif 40 <= row["rainfall"] <= 200:
#         score += 1

#     if 45 <= row["humidity"] <= 65:
#         score += 2
#     elif 35 <= row["humidity"] <= 75:
#         score += 1

#     if score >= 6:
#         return "Highly Suitable"
#     elif score >= 4:
#         return "Moderately Suitable"
#     else:
#         return "Not Suitable"

# data["suitability_class"] = data.apply(assign_score, axis=1)

# print("\nClass Distribution:\n", data["suitability_class"].value_counts())

# # ================= SORT =================
# data["date"] = pd.to_datetime(data["date"])
# data = data.sort_values(["district", "date"]).reset_index(drop=True)

# # ================= SPLIT =================
# split_date = data["date"].quantile(0.8)

# train = data[data["date"] <= split_date].copy()
# test = data[data["date"] > split_date].copy()

# # ================= ENCODING =================
# enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)

# train["district"] = enc.fit_transform(train[["district"]])
# test["district"] = enc.transform(test[["district"]])

# # ================= FEATURE ENGINEERING =================
# def create_features(df):
#     df = df.copy()

#     df["month"] = df["date"].dt.month

#     df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.shift(1).rolling(7, min_periods=1).sum()
#     )

#     df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(
#         lambda x: x.shift(1).rolling(5, min_periods=1).mean()
#     )

#     df["soil_moisture_est"] = (
#         0.6 * df["rainfall_7d_sum"] +
#         0.25 * df["humidity_5d_avg"] -
#         0.15 * df["temperature_max"]
#     )

#     df["rainfall_variability"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.shift(1).rolling(7, min_periods=1).std()
#     ).fillna(0)

#     df["humidity_temp_interaction"] = df["humidity"] * df["temperature_max"]
#     df["rainfall_temp_ratio"] = df["rainfall"] / (df["temperature_max"] + 1)

#     return df.fillna(0)

# train = create_features(train)
# test = create_features(test)

# FEATURES = [
#     "rainfall_7d_sum",
#     "humidity_5d_avg",
#     "soil_moisture_est",
#     "rainfall_variability",
#     "humidity_temp_interaction",
#     "rainfall_temp_ratio",
#     "month",
#     "district"
# ]

# X_train = train[FEATURES]
# X_test = test[FEATURES]

# # ================= TARGET =================
# le = LabelEncoder()
# y_train = le.fit_transform(train["suitability_class"])
# y_test = le.transform(test["suitability_class"])

# # ================= SAMPLE WEIGHT =================
# weights = np.where(y_train == 0, 3, 1)

# # ================= MODEL =================
# model = xgb.XGBClassifier(
#     n_estimators=400,
#     max_depth=6,
#     learning_rate=0.05,
#     subsample=0.8,
#     colsample_bytree=0.8,
#     random_state=42
# )

# model.fit(X_train, y_train, sample_weight=weights)

# # ================= PROBABILITY =================
# y_proba = model.predict_proba(X_test)[:, 1]

# # ================= AUTO THRESHOLD =================
# best_threshold = 0.5
# best_f1 = 0

# for t in np.arange(0.2, 0.8, 0.01):
#     preds = (y_proba > t).astype(int)
#     f1 = f1_score(y_test, preds)

#     if f1 > best_f1:
#         best_f1 = f1
#         best_threshold = t

# print("Best Threshold:", best_threshold)

# # 🔥 FINAL THRESHOLD (precision boost)
# final_threshold = min(best_threshold + 0.05, 0.9)

# print("Final Threshold:", final_threshold)

# # ================= FINAL PREDICTION =================
# y_pred = (y_proba > final_threshold).astype(int)

# # ================= EVALUATION =================
# print("\nAccuracy:", accuracy_score(y_test, y_pred))
# print("\nROC AUC:", roc_auc_score(y_test, y_proba))
# print("\nClassification Report:\n", classification_report(y_test, y_pred))
# print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# # ================= SAVE =================
# joblib.dump({
#     "model": model,
#     "features": FEATURES,
#     "encoder": enc,
#     "target_encoder": le,
#     "threshold": final_threshold
# }, MODEL_PATH)

# print("\nMODEL SAVED SUCCESSFULLY")

# # ================= PREDICT FUNCTION =================
# def predict_suitability(input_data):
#     saved = joblib.load(MODEL_PATH)

#     model = saved["model"]
#     features = saved["features"]
#     encoder = saved["target_encoder"]
#     threshold = saved["threshold"]

#     df = pd.DataFrame([input_data])
#     df = df.reindex(columns=features, fill_value=0)

#     proba = model.predict_proba(df)[0][1]
#     pred = int(proba > threshold)

#     label = encoder.inverse_transform([pred])[0]

#     return {
#         "prediction": label,
#         "confidence": float(proba)
#     }






# import pandas as pd
# import numpy as np
# import os
# import joblib

# import xgboost as xgb
# from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
# from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
# from sklearn.model_selection import StratifiedKFold
# from pathlib import Path

# # ================= PATH =================
# BASE_DIR = Path(__file__).resolve().parent
# MODEL_PATH = BASE_DIR / "models" / "suitability_model.pkl"
# os.makedirs(BASE_DIR / "models", exist_ok=True)

# # ================= LOAD DATA =================
# dataset_folder = "data/processed"

# csv_files = [
#     os.path.join(root, file)
#     for root, _, files in os.walk(dataset_folder)
#     for file in files if file.endswith(".csv")
# ]

# required_cols = [
#     "date", "district", "rainfall",
#     "temperature_max", "temperature_min",
#     "humidity"
# ]

# df_list = []
# for file in csv_files:
#     try:
#         df = pd.read_csv(file)
#         if all(col in df.columns for col in required_cols):
#             df_list.append(df)
#     except:
#         continue

# data = pd.concat(df_list).drop_duplicates().reset_index(drop=True)

# # ================= TARGET =================
# data["temp_avg"] = (data["temperature_max"] + data["temperature_min"]) / 2

# def assign_score(row):
#     score = 0
#     if 22 <= row["temp_avg"] <= 28: score += 2
#     elif 18 <= row["temp_avg"] <= 32: score += 1

#     if 70 <= row["rainfall"] <= 140: score += 2
#     elif 40 <= row["rainfall"] <= 200: score += 1

#     if 45 <= row["humidity"] <= 65: score += 2
#     elif 35 <= row["humidity"] <= 75: score += 1

#     return 1 if score >= 4 else 0

# data["target"] = data.apply(assign_score, axis=1)

# # ================= SORT =================
# data["date"] = pd.to_datetime(data["date"])
# data = data.sort_values(["district", "date"]).reset_index(drop=True)

# # ================= ENCODING =================
# enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
# data["district"] = enc.fit_transform(data[["district"]])

# # ================= FEATURE ENGINEERING =================
# def create_features(df):
#     df = df.copy()

#     df["month"] = df["date"].dt.month

#     df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.shift(1).rolling(7, min_periods=1).sum()
#     )

#     df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(
#         lambda x: x.shift(1).rolling(5, min_periods=1).mean()
#     )

#     df["soil_moisture_est"] = (
#         0.6 * df["rainfall_7d_sum"] +
#         0.25 * df["humidity_5d_avg"] -
#         0.15 * df["temperature_max"]
#     )

#     df["rainfall_variability"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.shift(1).rolling(7).std()
#     ).fillna(0)

#     return df.fillna(0)

# data = create_features(data)

# FEATURES = [
#     "rainfall_7d_sum",
#     "humidity_5d_avg",
#     "soil_moisture_est",
#     "rainfall_variability",
#     "month",
#     "district"
# ]

# X = data[FEATURES]
# y = data["target"]

# # ================= CROSS VALIDATION =================
# kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# f1_scores = []
# auc_scores = []

# for fold, (train_idx, test_idx) in enumerate(kf.split(X, y)):
#     print(f"\nFold {fold+1}")

#     X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
#     y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

#     # sample weight
#     weights = np.where(y_train == 0, 3, 1)

#     model = xgb.XGBClassifier(
#         n_estimators=300,
#         max_depth=6,
#         learning_rate=0.05,
#         subsample=0.8,
#         colsample_bytree=0.8,
#         random_state=42
#     )

#     model.fit(X_train, y_train, sample_weight=weights)

#     y_proba = model.predict_proba(X_test)[:, 1]
#     y_pred = (y_proba > 0.5).astype(int)

#     f1 = f1_score(y_test, y_pred)
#     auc = roc_auc_score(y_test, y_proba)

#     print("F1:", f1)
#     print("AUC:", auc)

#     f1_scores.append(f1)
#     auc_scores.append(auc)

# # ================= FINAL METRICS =================
# print("\nAvg F1:", np.mean(f1_scores))
# print("Avg AUC:", np.mean(auc_scores))

# # ================= FINAL MODEL TRAIN =================
# model.fit(X, y)

# joblib.dump({
#     "model": model,
#     "features": FEATURES,
#     "encoder": enc
# }, MODEL_PATH)

# print("\nMODEL SAVED")





# import pandas as pd
# import numpy as np
# import os
# import joblib
# import logging

# import xgboost as xgb
# from sklearn.preprocessing import OrdinalEncoder
# from sklearn.metrics import f1_score, roc_auc_score, precision_recall_fscore_support
# from sklearn.model_selection import StratifiedKFold
# from pathlib import Path

# # ================= LOGGING =================
# logging.basicConfig(
#     filename="training_log.log",
#     level=logging.INFO,
#     format="%(asctime)s - %(levelname)s - %(message)s"
# )

# logging.info("===== TRAINING STARTED =====")

# # ================= PATH =================
# BASE_DIR = Path(__file__).resolve().parent
# MODEL_PATH = BASE_DIR / "models" / "suitability_model.pkl"
# os.makedirs(BASE_DIR / "models", exist_ok=True)

# # ================= LOAD DATA =================
# dataset_folder = "data/processed"

# csv_files = [
#     os.path.join(root, file)
#     for root, _, files in os.walk(dataset_folder)
#     for file in files if file.endswith(".csv")
# ]

# required_cols = [
#     "date", "district", "rainfall",
#     "temperature", "temperature_max", "temperature_min",
#     "humidity"
# ]

# df_list = []
# for file in csv_files:
#     try:
#         df = pd.read_csv(file)
#         if all(col in df.columns for col in required_cols):
#             df_list.append(df)
#     except Exception as e:
#         logging.warning(f"Error loading {file}: {e}")

# data = pd.concat(df_list).drop_duplicates().reset_index(drop=True)
# logging.info(f"Dataset shape: {data.shape}")

# # ================= DATE FIX =================
# data["date"] = pd.to_datetime(data["date"], dayfirst=True, errors="coerce")
# data = data.dropna(subset=["date"])

# # ================= TARGET =================
# def assign_score(row):
#     score = 0

#     if 22 <= row["temperature"] <= 28: score += 2
#     elif 18 <= row["temperature"] <= 32: score += 1

#     if 70 <= row["rainfall"] <= 140: score += 2
#     elif 40 <= row["rainfall"] <= 200: score += 1

#     if 45 <= row["humidity"] <= 65: score += 2
#     elif 35 <= row["humidity"] <= 75: score += 1

#     return 1 if score >= 4 else 0

# data["target"] = data.apply(assign_score, axis=1)

# # ================= SORT =================
# data = data.sort_values(["district", "date"]).reset_index(drop=True)

# # ================= ENCODING =================
# enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
# data["district"] = enc.fit_transform(data[["district"]])

# # ================= FEATURE ENGINEERING =================
# def create_features(df):
#     df = df.copy()

#     df["month"] = df["date"].dt.month

#     df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.shift(1).rolling(7, min_periods=1).sum()
#     )

#     df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(
#         lambda x: x.shift(1).rolling(5, min_periods=1).mean()
#     )

#     df["soil_moisture_est"] = (
#         0.6 * df["rainfall_7d_sum"] +
#         0.25 * df["humidity_5d_avg"] -
#         0.15 * df["temperature_max"]
#     )

#     df["rainfall_variability"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.shift(1).rolling(7).std()
#     ).fillna(0)

#     # 🔥 IMPORTANT NEW FEATURES
#     df["temp_range"] = df["temperature_max"] - df["temperature_min"]
#     df["rainfall_intensity"] = df["rainfall"] / 7
#     df["humidity_temp_ratio"] = df["humidity"] / (df["temperature"] + 1)

#     return df.fillna(0)

# data = create_features(data)

# # ================= FEATURES =================
# FEATURES = [
#     "rainfall_7d_sum",
#     "humidity_5d_avg",
#     "soil_moisture_est",
#     "rainfall_variability",
#     "month",
#     "district"
# ]

# X = data[FEATURES]
# y = data["target"]

# # ================= CROSS VALIDATION =================
# kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# f1_scores = []
# auc_scores = []

# for fold, (train_idx, test_idx) in enumerate(kf.split(X, y)):
#     print(f"\nFold {fold+1}")
#     logging.info(f"Fold {fold+1} started")

#     X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
#     y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

#     # 🔥 IMPROVED WEIGHT
#     weights = np.where(y_train == 0, 5, 1)

#     model = xgb.XGBClassifier(
#         n_estimators=300,
#         max_depth=6,
#         learning_rate=0.05,
#         subsample=0.8,
#         colsample_bytree=0.8,
#         random_state=42
#     )

#     model.fit(X_train, y_train, sample_weight=weights)

#     y_proba = model.predict_proba(X_test)[:, 1]

#     # 🔥 SMART THRESHOLD TUNING
#     best_t = 0.5
#     best_score = 0

#     for t in np.arange(0.15, 0.5, 0.01):
#         preds = (y_proba > t).astype(int)

#         precision, recall, f1, _ = precision_recall_fscore_support(
#             y_test, preds, average="binary"
#         )

#         score = (0.7 * f1) + (0.3 * recall)

#         if score > best_score:
#             best_score = score
#             best_t = t

#     print("Best Threshold:", best_t)

#     y_pred = (y_proba > best_t).astype(int)

#     f1_val = f1_score(y_test, y_pred)
#     auc_val = roc_auc_score(y_test, y_proba)

#     print("F1:", f1_val, "AUC:", auc_val)

#     f1_scores.append(f1_val)
#     auc_scores.append(auc_val)

#     logging.info(f"Fold {fold+1} F1: {f1_val}, AUC: {auc_val}")

# # ================= FINAL METRICS =================
# avg_f1 = np.mean(f1_scores)
# avg_auc = np.mean(auc_scores)

# print("\nAvg F1:", avg_f1)
# print("Avg AUC:", avg_auc)

# logging.info(f"Final Avg F1: {avg_f1}")
# logging.info(f"Final Avg AUC: {avg_auc}")

# # ================= FINAL MODEL =================
# model.fit(X, y)

# joblib.dump({
#     "model": model,
#     "features": FEATURES,
#     "encoder": enc
# }, MODEL_PATH)

# print("\nMODEL SAVED SUCCESSFULLY")
# logging.info("MODEL SAVED SUCCESSFULLY")







# import pandas as pd
# import numpy as np
# import os
# import joblib
# import logging

# import xgboost as xgb
# from sklearn.preprocessing import OrdinalEncoder
# from sklearn.metrics import f1_score, roc_auc_score, precision_recall_fscore_support
# from sklearn.model_selection import StratifiedKFold
# from pathlib import Path

# # ================= LOGGING =================
# logging.basicConfig(
#     filename="training_log.log",
#     level=logging.INFO,
#     format="%(asctime)s - %(levelname)s - %(message)s"
# )

# logging.info("===== TRAINING STARTED =====")

# # ================= PATH =================
# BASE_DIR = Path(__file__).resolve().parent
# MODEL_PATH = BASE_DIR / "models" / "suitability_model.pkl"
# os.makedirs(BASE_DIR / "models", exist_ok=True)

# # ================= LOAD DATA =================
# dataset_folder = "data/processed"

# csv_files = [
#     os.path.join(root, file)
#     for root, _, files in os.walk(dataset_folder)
#     for file in files if file.endswith(".csv")
# ]

# required_cols = [
#     "date", "district", "rainfall",
#     "temperature", "temperature_max", "temperature_min",
#     "humidity"
# ]

# df_list = []
# for file in csv_files:
#     try:
#         df = pd.read_csv(file)
#         if all(col in df.columns for col in required_cols):
#             df_list.append(df)
#     except Exception as e:
#         logging.warning(f"Error loading {file}: {e}")

# data = pd.concat(df_list).drop_duplicates().reset_index(drop=True)
# logging.info(f"Dataset shape: {data.shape}")

# # ================= DATE FIX =================
# data["date"] = pd.to_datetime(data["date"], dayfirst=True, errors="coerce")
# data = data.dropna(subset=["date"])

# # ================= TARGET =================
# def assign_score(row):
#     score = 0

#     if 22 <= row["temperature"] <= 28: score += 2
#     elif 18 <= row["temperature"] <= 32: score += 1

#     if 70 <= row["rainfall"] <= 140: score += 2
#     elif 40 <= row["rainfall"] <= 200: score += 1

#     if 45 <= row["humidity"] <= 65: score += 2
#     elif 35 <= row["humidity"] <= 75: score += 1

#     return 1 if score >= 4 else 0

# data["target"] = data.apply(assign_score, axis=1)

# # ================= SORT =================
# data = data.sort_values(["district", "date"]).reset_index(drop=True)

# # ================= ENCODING =================
# enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
# data["district"] = enc.fit_transform(data[["district"]])

# # ================= FEATURE ENGINEERING =================
# def create_features(df):
#     df = df.copy()

#     df["month"] = df["date"].dt.month

#     df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.shift(1).rolling(7, min_periods=1).sum()
#     )

#     df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(
#         lambda x: x.shift(1).rolling(5, min_periods=1).mean()
#     )

#     df["soil_moisture_est"] = (
#         0.6 * df["rainfall_7d_sum"] +
#         0.25 * df["humidity_5d_avg"] -
#         0.15 * df["temperature_max"]
#     )

#     df["rainfall_variability"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.shift(1).rolling(7).std()
#     ).fillna(0)

#     # trends
#     df["temp_trend"] = df.groupby("district")["temperature_max"].transform(
#         lambda x: x.shift(1).rolling(3, min_periods=1).mean()
#     )

#     df["rainfall_trend"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.shift(1).rolling(3, min_periods=1).mean()
#     )

#     df["humidity_trend"] = df.groupby("district")["humidity"].transform(
#         lambda x: x.shift(1).rolling(3, min_periods=1).mean()
#     )

#     # ADD HERE
#     df["weather_stability"] = (
#         df["rainfall_variability"] + 
#         abs(df["temp_trend"] - df["humidity_trend"])
#     )

#     return df.fillna(0)

# data = create_features(data)

# # ================= FEATURES =================
# FEATURES = [
#     "rainfall_7d_sum",
#     "humidity_5d_avg",
#     "soil_moisture_est",
#     "rainfall_variability",
#     "month",
#     "district",
#     "temp_trend",
#     "rainfall_trend",
#     "humidity_trend",
#     "weather_stability"   
# ]

# X = data[FEATURES]
# y = data["target"]

# # ================= CROSS VALIDATION =================
# kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# f1_scores = []
# auc_scores = []

# for fold, (train_idx, test_idx) in enumerate(kf.split(X, y)):
#     print(f"\nFold {fold+1}")

#     X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
#     y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

#     #  STRONGER WEIGHT
#     weights = np.where(y_train == 0, 3, 1)

#     model = xgb.XGBClassifier(
#         n_estimators=300,
#         max_depth=6,
#         learning_rate=0.05,
#         subsample=0.8,
#         colsample_bytree=0.8,
#         random_state=42
#     )

#     model.fit(X_train, y_train, sample_weight=weights)

#     y_proba = model.predict_proba(X_test)[:, 1]

#     #  SMART THRESHOLD
#     best_t = 0.5
#     best_score = 0

#     for t in np.arange(0.2, 0.6, 0.01):
#         preds = (y_proba > t).astype(int)

#         precision, recall, f1, _ = precision_recall_fscore_support(
#             y_test, preds, average="binary"
#         )

#         score = (0.6 * f1) + (0.4 * precision)

#         if score > best_score:
#             best_score = score
#             best_t = t

#     print("Best Threshold:", best_t)

#     y_pred = (y_proba > best_t).astype(int)

#     f1_val = f1_score(y_test, y_pred)
#     auc_val = roc_auc_score(y_test, y_proba)

#     print("F1:", f1_val, "AUC:", auc_val)

#     f1_scores.append(f1_val)
#     auc_scores.append(auc_val)

# # ================= FINAL METRICS =================
# print("\nAvg F1:", np.mean(f1_scores))
# print("Avg AUC:", np.mean(auc_scores))

# # ================= FINAL MODEL =================
# model.fit(X, y)

# joblib.dump({
#     "model": model,
#     "features": FEATURES,
#     "encoder": enc
# }, MODEL_PATH)

# print("\nMODEL SAVED SUCCESSFULLY")









# import pandas as pd
# import numpy as np
# import os
# import joblib
# import logging

# import xgboost as xgb
# import matplotlib.pyplot as plt
# import shap

# from sklearn.preprocessing import OrdinalEncoder
# from sklearn.metrics import (
#     f1_score, roc_auc_score,
#     precision_recall_fscore_support,
#     confusion_matrix, roc_curve
# )
# from sklearn.model_selection import StratifiedKFold
# from pathlib import Path

# # logging setup
# logging.basicConfig(
#     filename="training_log.log",
#     level=logging.INFO,
#     format="%(asctime)s - %(levelname)s - %(message)s"
# )

# logging.info("training started")

# # path setup
# BASE_DIR = Path(__file__).resolve().parent
# MODEL_PATH = BASE_DIR / "models" / "suitability_model.pkl"
# os.makedirs(BASE_DIR / "models", exist_ok=True)

# # load data
# dataset_folder = "data/processed"

# csv_files = [
#     os.path.join(root, file)
#     for root, _, files in os.walk(dataset_folder)
#     for file in files if file.endswith(".csv")
# ]

# required_cols = [
#     "date", "district", "rainfall",
#     "temperature", "temperature_max", "temperature_min",
#     "humidity"
# ]

# df_list = []
# for file in csv_files:
#     try:
#         df = pd.read_csv(file)
#         if all(col in df.columns for col in required_cols):
#             df_list.append(df)
#     except Exception as e:
#         logging.warning(f"error loading {file}: {e}")

# data = pd.concat(df_list).drop_duplicates().reset_index(drop=True)

# # date fix
# data["date"] = pd.to_datetime(data["date"], dayfirst=True, errors="coerce")
# data = data.dropna(subset=["date"])

# # target creation
# def assign_score(row):
#     score = 0

#     if 22 <= row["temperature"] <= 28:
#         score += 2
#     elif 18 <= row["temperature"] <= 32:
#         score += 1

#     if 70 <= row["rainfall"] <= 140:
#         score += 2
#     elif 40 <= row["rainfall"] <= 200:
#         score += 1

#     if 45 <= row["humidity"] <= 65:
#         score += 2
#     elif 35 <= row["humidity"] <= 75:
#         score += 1

#     return 1 if score >= 4 else 0

# data["target"] = data.apply(assign_score, axis=1)

# # sort
# data = data.sort_values(["district", "date"]).reset_index(drop=True)

# # encoding
# enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
# data["district"] = enc.fit_transform(data[["district"]])

# # feature engineering
# def create_features(df):
#     df = df.copy()

#     df["month"] = df["date"].dt.month

#     df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.shift(1).rolling(7, min_periods=1).sum()
#     )

#     df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(
#         lambda x: x.shift(1).rolling(5, min_periods=1).mean()
#     )

#     df["soil_moisture_est"] = (
#         0.6 * df["rainfall_7d_sum"] +
#         0.25 * df["humidity_5d_avg"] -
#         0.15 * df["temperature_max"]
#     )

#     df["rainfall_variability"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.shift(1).rolling(7).std()
#     ).fillna(0)

#     df["temp_trend"] = df.groupby("district")["temperature_max"].transform(
#         lambda x: x.shift(1).rolling(3, min_periods=1).mean()
#     )

#     df["rainfall_trend"] = df.groupby("district")["rainfall"].transform(
#         lambda x: x.shift(1).rolling(3, min_periods=1).mean()
#     )

#     df["humidity_trend"] = df.groupby("district")["humidity"].transform(
#         lambda x: x.shift(1).rolling(3, min_periods=1).mean()
#     )

#     df["weather_stability"] = (
#         df["rainfall_variability"] +
#         abs(df["temp_trend"] - df["humidity_trend"])
#     )

#     return df.fillna(0)

# data = create_features(data)

# # features
# FEATURES = [
#     "rainfall_7d_sum",
#     "humidity_5d_avg",
#     "soil_moisture_est",
#     "rainfall_variability",
#     "month",
#     "district",
#     "temp_trend",
#     "rainfall_trend",
#     "humidity_trend",
#     "weather_stability"
# ]

# X = data[FEATURES]
# y = data["target"]

# # cross validation
# kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# f1_scores = []
# auc_scores = []

# for fold, (train_idx, test_idx) in enumerate(kf.split(X, y)):
#     print(f"\nfold {fold+1}")

#     X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
#     y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

#     weights = np.where(y_train == 0, 3, 1)

#     model = xgb.XGBClassifier(
#         n_estimators=300,
#         max_depth=6,
#         learning_rate=0.05,
#         subsample=0.8,
#         colsample_bytree=0.8,
#         random_state=42
#     )

#     model.fit(X_train, y_train, sample_weight=weights)

#     y_proba = model.predict_proba(X_test)[:, 1]

#     best_t = 0.5
#     best_score = 0

#     for t in np.arange(0.2, 0.6, 0.01):
#         preds = (y_proba > t).astype(int)

#         precision, recall, f1, _ = precision_recall_fscore_support(
#             y_test, preds, average="binary"
#         )

#         score = (0.6 * f1) + (0.4 * precision)

#         if score > best_score:
#             best_score = score
#             best_t = t

#     print("best threshold:", best_t)

#     y_pred = (y_proba > best_t).astype(int)

#     f1_val = f1_score(y_test, y_pred)
#     auc_val = roc_auc_score(y_test, y_proba)

#     print("f1:", f1_val, "auc:", auc_val)

#     f1_scores.append(f1_val)
#     auc_scores.append(auc_val)

# # final metrics
# print("\navg f1:", np.mean(f1_scores))
# print("avg auc:", np.mean(auc_scores))

# # confusion matrix
# cm = confusion_matrix(y_test, y_pred)
# plt.imshow(cm)
# plt.title("confusion matrix")
# plt.show()

# # roc curve
# fpr, tpr, _ = roc_curve(y_test, y_proba)
# plt.plot(fpr, tpr)
# plt.title("roc curve")
# plt.show()

# # feature importance
# importance = model.feature_importances_
# plt.barh(FEATURES, importance)
# plt.title("feature importance")
# plt.show()

# # shap
# explainer = shap.TreeExplainer(model)
# X_sample = X.sample(500, random_state=42)
# shap_values = explainer.shap_values(X_sample)

# shap.summary_plot(shap_values, X_sample)
# shap.summary_plot(shap_values, X_sample, plot_type="bar")

# # save model
# model.fit(X, y)

# joblib.dump({
#     "model": model,
#     "features": FEATURES,
#     "encoder": enc
# }, MODEL_PATH)

# print("\nmodel saved successfully")










# import pandas as pd
# import numpy as np
# import os
# import joblib
# import shap
# import matplotlib.pyplot as plt

# import xgboost as xgb
# from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, classification_report

# # paths
# data_folder = "data/processed"
# model_dir = "models"

# os.makedirs(model_dir, exist_ok=True)

# # load data
# csv_files = [f for f in os.listdir(data_folder) if f.endswith(".csv")]

# df_list = []

# column_mapping = {
#     "temp_max": "temperature_max",
#     "max_temp": "temperature_max",
#     "temp_min": "temperature_min",
#     "min_temp": "temperature_min",
#     "hum": "humidity",
#     "rain": "rainfall"
# }

# for file in csv_files:
#     path = os.path.join(data_folder, file)
#     print("loading:", file)

#     try:
#         df_temp = pd.read_csv(path)
#     except:
#         print("error reading file")
#         continue

#     df_temp.columns = df_temp.columns.str.strip().str.lower()
#     df_temp.rename(columns=column_mapping, inplace=True)

#     required = [
#         "date","district","rainfall",
#         "temperature_max","temperature_min",
#         "humidity","soil_moisture"
#     ]

#     missing = [col for col in required if col not in df_temp.columns]

#     if missing:
#         print("skipped:", file, "missing:", missing)
#         continue

#     df_list.append(df_temp)

# # safety
# if not df_list:
#     raise Exception("no valid data")

# df = pd.concat(df_list, ignore_index=True).drop_duplicates()

# print("dataset shape:", df.shape)

# # create suitability class if not present
# def get_suitability(score):
#     if score >= 0.7:
#         return "Suitable"
#     elif score >= 0.4:
#         return "Moderate"
#     else:
#         return "Not Suitable"

# if "suitability_class" not in df.columns:
#     if "crop_score" in df.columns:
#         df["suitability_class"] = df["crop_score"].apply(get_suitability)
#     elif "wheat_score" in df.columns:
#         df["suitability_class"] = df[["wheat_score","rice_score","maize_score"]].max(axis=1).apply(get_suitability)
#     else:
#         raise Exception("no suitability data found")

# # cleaning
# df["date"] = pd.to_datetime(df["date"], errors="coerce")
# df = df.dropna(subset=["date"])

# df["month"] = df["date"].dt.month
# df["day_of_year"] = df["date"].dt.dayofyear

# # season function
# def get_season(m):
#     if m in [6,7,8,9]:
#         return "kharif"
#     elif m in [10,11,12,1]:
#         return "rabi"
#     else:
#         return "zaid"

# df["season"] = df["month"].apply(get_season)

# # feature engineering
# df["temp_range"] = df["temperature_max"] - df["temperature_min"]

# df["rainfall_7d_sum"] = df.groupby("district")["rainfall"].transform(
#     lambda x: x.shift(1).rolling(7, min_periods=1).sum()
# )

# df["temp_5d_avg"] = df.groupby("district")["temperature_max"].transform(
#     lambda x: x.shift(1).rolling(5, min_periods=1).mean()
# )

# df["humidity_5d_avg"] = df.groupby("district")["humidity"].transform(
#     lambda x: x.shift(1).rolling(5, min_periods=1).mean()
# )

# df["soil_moisture_est"] = (
#     df["rainfall_7d_sum"] * 0.6 +
#     df["humidity_5d_avg"] * 0.3
# )

# # reduce overfitting
# df["temp_5d_avg"] += np.random.normal(0, 0.5, len(df))

# # encoding
# le_season = LabelEncoder()
# df["season"] = le_season.fit_transform(df["season"])

# df = df.fillna(0)

# # features
# features = [
#     "rainfall",
#     "temperature_max",
#     "temperature_min",
#     "humidity",
#     "soil_moisture",
#     "temp_range",
#     "rainfall_7d_sum",
#     "temp_5d_avg",
#     "humidity_5d_avg",
#     "soil_moisture_est",
#     "month",
#     "day_of_year",
#     "season"
# ]

# # target
# le = LabelEncoder()
# df["target"] = le.fit_transform(df["suitability_class"])

# X = df[features]
# y = df["target"]

# # split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y
# )

# # model
# model = xgb.XGBClassifier(
#     n_estimators=400,
#     max_depth=6,
#     learning_rate=0.05,
#     subsample=0.8,
#     colsample_bytree=0.8,
#     eval_metric="mlogloss",
#     random_state=42
# )

# model.fit(X_train, y_train)

# # evaluation
# preds = model.predict(X_test)

# print("accuracy:", accuracy_score(y_test, preds))
# print(classification_report(y_test, preds))

# # shap
# explainer = shap.TreeExplainer(model)
# X_sample = X_test.sample(100)

# shap_values = explainer.shap_values(X_sample)
# shap.summary_plot(shap_values, X_sample)

# # save
# joblib.dump(model, f"{model_dir}/suitability_model.pkl")
# joblib.dump(le, f"{model_dir}/suitability_encoder.pkl")
# joblib.dump(features, f"{model_dir}/suitability_features.pkl")

# print("model saved successfully")


# import pandas as pd
# import numpy as np
# import os
# import joblib

# import xgboost as xgb
# from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, classification_report
# from sklearn.utils.class_weight import compute_class_weight

# # paths
# data_folder = "data/outputified"
# model_dir = "models"

# os.makedirs(model_dir, exist_ok=True)

# # load data
# csv_files = [f for f in os.listdir(data_folder) if f.endswith(".csv")]

# df_list = []

# column_mapping = {
#     "temp_max": "temperature_max",
#     "max_temp": "temperature_max",
#     "temp_min": "temperature_min",
#     "min_temp": "temperature_min",
#     "hum": "humidity",
#     "rain": "rainfall"
# }

# for file in csv_files:
#     path = os.path.join(data_folder, file)
#     print("loading:", file)

#     try:
#         df_temp = pd.read_csv(path)
#     except:
#         print("error reading file")
#         continue

#     df_temp.columns = df_temp.columns.str.strip().str.lower()
#     df_temp.rename(columns=column_mapping, inplace=True)

#     required = [
#         "date","rainfall",
#         "temperature_max","temperature_min",
#         "humidity","soil_moisture"
#     ]

#     missing = [col for col in required if col not in df_temp.columns]

#     if missing:
#         print("skipped:", file, "missing:", missing)
#         continue

#     df_list.append(df_temp)

# # safety
# if not df_list:
#     raise Exception("no valid data")

# df = pd.concat(df_list, ignore_index=True).drop_duplicates()

# print("dataset shape:", df.shape)

# # date
# df["date"] = pd.to_datetime(df["date"], errors="coerce")
# df = df.dropna(subset=["date"])

# df["month"] = df["date"].dt.month
# df["day_of_year"] = df["date"].dt.dayofyear

# # feature engineering
# df["temp_range"] = df["temperature_max"] - df["temperature_min"]

# df["rainfall_7d_sum"] = df["rainfall"].rolling(7, min_periods=1).sum()
# df["temp_5d_avg"] = df["temperature_max"].rolling(5, min_periods=1).mean()
# df["humidity_5d_avg"] = df["humidity"].rolling(5, min_periods=1).mean()

# df["soil_moisture_est"] = (
#     df["rainfall_7d_sum"] * 0.6 +
#     df["humidity_5d_avg"] * 0.3
# )

# df["rainfall_trend"] = df["rainfall"].diff().fillna(0)
# df["temp_trend"] = df["temperature_max"].diff().fillna(0)
# df["humidity_trend"] = df["humidity"].diff().fillna(0)

# df["weather_stability"] = (
#     abs(df["rainfall_trend"]) +
#     abs(df["temp_trend"]) +
#     abs(df["humidity_trend"])
# )

# # target creation using raw values
# def assign_suitability(row):

#     score = 0

#     avg_temp = (row["temperature_max"] + row["temperature_min"]) / 2

#     if 22 <= avg_temp <= 30:
#         score += 2
#     elif 18 <= avg_temp <= 35:
#         score += 1

#     if 70 <= row["rainfall"] <= 150:
#         score += 2
#     elif 40 <= row["rainfall"] <= 200:
#         score += 1

#     if 45 <= row["humidity"] <= 70:
#         score += 2
#     elif 35 <= row["humidity"] <= 80:
#         score += 1

#     if row["soil_moisture"] >= 0.3:
#         score += 1

#     if score >= 5:
#         return "Suitable"
#     elif score >= 3:
#         return "Moderate"
#     else:
#         return "Not Suitable"

# df["suitability_class"] = df.apply(assign_suitability, axis=1)

# # encode
# le = LabelEncoder()
# df["target"] = le.fit_transform(df["suitability_class"])

# # use only derived features
# features = [
#     "rainfall_7d_sum",
#     "temp_5d_avg",
#     "humidity_5d_avg",
#     "soil_moisture_est",
#     "rainfall_trend",
#     "temp_trend",
#     "humidity_trend",
#     "weather_stability",
#     "month",
#     "day_of_year"
# ]

# # remove nulls
# df = df.dropna(subset=features)

# # add noise to avoid memorization
# df["rainfall_7d_sum"] += np.random.normal(0, 1, len(df))
# df["temp_5d_avg"] += np.random.normal(0, 0.5, len(df))

# X = df[features]
# y = df["target"]

# # split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y
# )

# # class weights
# class_weights = compute_class_weight(
#     class_weight="balanced",
#     classes=np.unique(y_train),
#     y=y_train
# )

# weights = {i: class_weights[i] for i in range(len(class_weights))}
# sample_weights = [weights[val] for val in y_train]

# # model
# model = xgb.XGBClassifier(
#     objective="multi:softprob",
#     num_class=len(np.unique(y)),
#     n_estimators=400,
#     max_depth=6,
#     learning_rate=0.05,
#     subsample=0.8,
#     colsample_bytree=0.8,
#     eval_metric="mlogloss",
#     random_state=42
# )

# model.fit(X_train, y_train, sample_weight=sample_weights)

# # evaluation
# preds = model.predict(X_test)

# print("accuracy:", accuracy_score(y_test, preds))
# print(classification_report(y_test, preds))

# # save
# joblib.dump(model, f"{model_dir}/suitability_model.pkl")
# joblib.dump(le, f"{model_dir}/suitability_encoder.pkl")
# joblib.dump(features, f"{model_dir}/suitability_features.pkl")

# print("model saved successfully")











import pandas as pd
import numpy as np
import os
import joblib
import shap
import matplotlib.pyplot as plt

import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils.class_weight import compute_class_weight

# paths
data_folder = "data/outputified"
model_dir = "models"

os.makedirs(model_dir, exist_ok=True)

# load data
csv_files = [f for f in os.listdir(data_folder) if f.endswith(".csv")]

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
    path = os.path.join(data_folder, file)
    print("loading:", file)

    try:
        df_temp = pd.read_csv(path)
    except:
        continue

    df_temp.columns = df_temp.columns.str.strip().str.lower()
    df_temp.rename(columns=column_mapping, inplace=True)

    required = [
        "date","rainfall",
        "temperature_max","temperature_min",
        "humidity","soil_moisture"
    ]

    if any(col not in df_temp.columns for col in required):
        continue

    df_list.append(df_temp)

if not df_list:
    raise Exception("no valid data")

df = pd.concat(df_list, ignore_index=True).drop_duplicates()

print("dataset shape:", df.shape)

# date
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date"])
df = df.sort_values("date")

df["month"] = df["date"].dt.month
df["day_of_year"] = df["date"].dt.dayofyear

# feature engineering
df["temp_range"] = df["temperature_max"] - df["temperature_min"]

df["rainfall_7d_sum"] = df["rainfall"].rolling(7, min_periods=1).mean()
df["temp_5d_avg"] = df["temperature_max"].rolling(5, min_periods=1).mean()
df["humidity_5d_avg"] = df["humidity"].rolling(5, min_periods=1).mean()

df["soil_moisture_est"] = (
    df["rainfall_7d_sum"] * 0.6 +
    df["humidity_5d_avg"] * 0.3
)

df["rainfall_trend"] = df["rainfall"].diff().fillna(0)
df["temp_trend"] = df["temperature_max"].diff().fillna(0)
df["humidity_trend"] = df["humidity"].diff().fillna(0)

df["weather_stability"] = (
    abs(df["rainfall_trend"]) +
    abs(df["temp_trend"]) +
    abs(df["humidity_trend"])
)

# target creation
def assign_suitability(row):
    score = 0
    avg_temp = (row["temperature_max"] + row["temperature_min"]) / 2

    if 22 <= avg_temp <= 30:
        score += 2
    elif 18 <= avg_temp <= 35:
        score += 1

    if 70 <= row["rainfall"] <= 150:
        score += 2
    elif 40 <= row["rainfall"] <= 200:
        score += 1

    if 45 <= row["humidity"] <= 70:
        score += 2
    elif 35 <= row["humidity"] <= 80:
        score += 1

    if row["soil_moisture"] >= 0.3:
        score += 1

    if score >= 5:
        return "Suitable"
    elif score >= 3:
        return "Moderate"
    else:
        return "Not Suitable"

df["suitability_class"] = df.apply(assign_suitability, axis=1)

print(df["suitability_class"].value_counts())

# encoding
le = LabelEncoder()
df["target"] = le.fit_transform(df["suitability_class"])

print("classes:", le.classes_)

# features
features = [
    "rainfall_7d_sum",
    "temp_5d_avg",
    "humidity_5d_avg",
    "soil_moisture_est",
    "rainfall_trend",
    "temp_trend",
    "humidity_trend",
    "weather_stability",
    "month",
    "day_of_year"
]

df = df.dropna(subset=features)

# add noise
df["rainfall_7d_sum"] += np.random.normal(0, 1, len(df))
df["temp_5d_avg"] += np.random.normal(0, 0.5, len(df))

X = df[features]
y = df["target"]

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# class weights
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

weights = {i: class_weights[i] for i in range(len(class_weights))}

# balanced boost
weights[2] *= 1.5

sample_weights = np.array([weights[val] for val in y_train])

# model
model = xgb.XGBClassifier(
    objective="multi:softprob",
    num_class=len(np.unique(y)),
    n_estimators=600,
    max_depth=7,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    gamma=0.1,
    reg_lambda=2,
    reg_alpha=1,
    max_delta_step=1,
    eval_metric="mlogloss",
    random_state=42
)

model.fit(X_train, y_train, sample_weight=sample_weights)

# prediction with strict threshold
probs = model.predict_proba(X_test)

preds = []
for p in probs:
    if p[2] > 0.7:
        preds.append(2)
    else:
        preds.append(np.argmax(p))

preds = np.array(preds)

# evaluation
print("accuracy:", accuracy_score(y_test, preds))
print(classification_report(y_test, preds))

# shap
explainer = shap.TreeExplainer(model)
sample = X_test.sample(100)

shap_values = explainer.shap_values(sample)
shap.summary_plot(shap_values, sample)

# save
joblib.dump(model, f"{model_dir}/suitability_model.pkl")
joblib.dump(le, f"{model_dir}/suitability_encoder.pkl")
joblib.dump(features, f"{model_dir}/suitability_features.pkl")

print("model saved successfully")