# import pandas as pd
# import numpy as np
# import joblib
# import xgboost as xgb
# import shap
# import os

# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report

# from app.config import RISK_MODEL_PATH
# from pathlib import Path

# # loading csv files
# BASE_DIR = Path(__file__).resolve().parent
# DATA_FOLDER = BASE_DIR / "data"

# csv_files = []

# for root, dirs, files in os.walk(DATA_FOLDER):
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

# # date sorting
# df["date"] = pd.to_datetime(df["date"])
# df = df.sort_values(by=["district","date"])

# # time features
# df["month"] = df["date"].dt.month

# # rolling features
# df["rainfall_3d_sum"] = df.groupby("district")["rainfall"].transform(lambda x: x.rolling(3).sum())
# df["rainfall_10d_sum"] = df.groupby("district")["rainfall"].transform(lambda x: x.rolling(10).sum())

# # dry and wet spell
# df["dry_day"] = (df["rainfall"] < 1).astype(int)
# df["wet_day"] = (df["rainfall"] > 5).astype(int)

# df["dry_spell_7d"] = df.groupby("district")["dry_day"].transform(lambda x: x.rolling(7).sum())
# df["wet_spell_7d"] = df.groupby("district")["wet_day"].transform(lambda x: x.rolling(7).sum())

# # extreme conditions
# df["heavy_rain"] = (df["rainfall"] > 20).astype(int)
# df["no_rain"] = (df["rainfall"] == 0).astype(int)

# df["high_temp"] = (df["temperature"] > 35).astype(int)
# df["low_temp"] = (df["temperature"] < 15).astype(int)

# # temp risk
# df["temp_variation"] = df.groupby("district")["temperature"].transform(lambda x: x.rolling(3).std())
# df["heatwave"] = (df["temperature"] > 38).astype(int)

# # humidity
# df["high_humidity"] = (df["humidity"] > 80).astype(int)
# df["low_humidity"] = (df["humidity"] < 30).astype(int)

# # trend 
# df["rainfall_trend"] = df.groupby("district")["rainfall"].diff()
# df["temp_trend"] = df.groupby("district")["temperature"].diff()

# # soil
# df["soil_moisture_est"] = (
#     df["rainfall_10d_sum"] * 0.5 +
#     df["humidity"] * 0.3
# )

# # encode disstrict
# le_dist = LabelEncoder()
# df["district"] = le_dist.fit_transform(df["district"])

# # drop na 
# df = df.dropna()

# # features
# FEATURES = [
#     'rainfall','temperature','humidity',

#     'rainfall_3d_sum','rainfall_10d_sum',

#     'dry_spell_7d','wet_spell_7d',

#     'heavy_rain','no_rain',
#     'high_temp','low_temp',

#     'temp_variation','heatwave',

#     'high_humidity','low_humidity',

#     'soil_moisture_est',

#     'rainfall_trend','temp_trend',

#     'month','district'
# ]

# X = df[FEATURES]
# y = df["risk_level"]

# # encode target
# le = LabelEncoder()
# y_enc = le.fit_transform(y)

# #split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y_enc,
#     test_size=0.2,
#     random_state=42,
#     stratify=y_enc
# )

# # model
# model = xgb.XGBClassifier(
#     objective="multi:softprob",
#     num_class=3,
#     n_estimators=400,
#     max_depth=6,
#     learning_rate=0.05,
#     subsample=0.85,
#     colsample_bytree=0.85,
#     random_state=42,
#     eval_metric="mlogloss"
# )

# model.fit(X_train, y_train, verbose=False)

# # evaluation
# y_pred = model.predict(X_test)

# print("Accuracy:", accuracy_score(y_test, y_pred))
# print(classification_report(y_test, y_pred))

# # shap
# print("\n Running SHAP...")

# explainer = shap.TreeExplainer(model)
# shap_values = explainer.shap_values(X_test)

# # Summary plot
# shap.summary_plot(shap_values, X_test)

# # Single prediction
# sample = X_test.iloc[0:1]

# shap.force_plot(
#     explainer.expected_value[0],
#     shap_values[0][0],
#     sample,
#     matplotlib=True
# )

# # save
# joblib.dump(model, RISK_MODEL_PATH)
# joblib.dump(le, RISK_MODEL_PATH.with_name('risk_label_encoder.pkl'))
# joblib.dump(le_dist, RISK_MODEL_PATH.with_name('risk_district_encoder.pkl'))
# print("\nRisk model saved ")



# import pandas as pd
# import numpy as np
# import joblib
# import xgboost as xgb
# import shap
# import os

# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report

# from app.config import RISK_MODEL_PATH
# from pathlib import Path

# #  LOAD DATA
# BASE_DIR = Path(__file__).resolve().parent
# DATA_FOLDER = BASE_DIR / "data"

# csv_files = []
# for root, dirs, files in os.walk(DATA_FOLDER):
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

# #  DATE PROCESSING
# df["date"] = pd.to_datetime(df["date"])
# df = df.sort_values(by=["district","date"]).reset_index(drop=True)

# df["month"] = df["date"].dt.month

# #  FEATURE ENGINEERING (FIXED)
# df["rainfall_3d_sum"] = df.groupby("district")["rainfall"].transform(
#     lambda x: x.shift(1).rolling(3, min_periods=1).sum()
# )

# df["rainfall_10d_sum"] = df.groupby("district")["rainfall"].transform(
#     lambda x: x.shift(1).rolling(10, min_periods=1).sum()
# )

# df["dry_day"] = (df["rainfall"] < 1).astype(int)
# df["wet_day"] = (df["rainfall"] > 5).astype(int)

# df["dry_spell_7d"] = df.groupby("district")["dry_day"].transform(
#     lambda x: x.shift(1).rolling(7, min_periods=1).sum()
# )

# df["wet_spell_7d"] = df.groupby("district")["wet_day"].transform(
#     lambda x: x.shift(1).rolling(7, min_periods=1).sum()
# )

# df["heavy_rain"] = (df["rainfall"] > 20).astype(int)
# df["no_rain"] = (df["rainfall"] == 0).astype(int)

# df["high_temp"] = (df["temperature"] > 35).astype(int)
# df["low_temp"] = (df["temperature"] < 15).astype(int)

# df["temp_variation"] = df.groupby("district")["temperature"].transform(
#     lambda x: x.shift(1).rolling(3, min_periods=1).std()
# ).fillna(0)

# df["heatwave"] = (df["temperature"] > 38).astype(int)

# df["high_humidity"] = (df["humidity"] > 80).astype(int)
# df["low_humidity"] = (df["humidity"] < 30).astype(int)

# df["rainfall_trend"] = df.groupby("district")["rainfall"].diff().fillna(0)
# df["temp_trend"] = df.groupby("district")["temperature"].diff().fillna(0)

# df["soil_moisture_est"] = (
#     df["rainfall_10d_sum"] * 0.5 +
#     df["humidity"] * 0.3
# )

# #  SAFE ENCODING
# le_dist = LabelEncoder()
# df["district"] = le_dist.fit_transform(df["district"])

# #  CLEAN
# df = df.dropna()

# #  FEATURES
# FEATURES = [
#     'rainfall','temperature','humidity',
#     'rainfall_3d_sum','rainfall_10d_sum',
#     'dry_spell_7d','wet_spell_7d',
#     'heavy_rain','no_rain',
#     'high_temp','low_temp',
#     'temp_variation','heatwave',
#     'high_humidity','low_humidity',
#     'soil_moisture_est',
#     'rainfall_trend','temp_trend',
#     'month','district'
# ]

# X = df[FEATURES]
# y = df["risk_level"]

# # ENCODING TARGET
# le = LabelEncoder()
# y_enc = le.fit_transform(y)

# #  SPLIT
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y_enc,
#     test_size=0.2,
#     random_state=42,
#     stratify=y_enc
# )

# #  MODEL
# model = xgb.XGBClassifier(
#     objective="multi:softprob",
#     num_class=len(np.unique(y_enc)),
#     n_estimators=400,
#     max_depth=6,
#     learning_rate=0.05,
#     subsample=0.85,
#     colsample_bytree=0.85,
#     random_state=42,
#     eval_metric="mlogloss"
# )

# model.fit(X_train, y_train, verbose=False)

# #  EVALUATION
# y_pred = model.predict(X_test)

# print("Accuracy:", accuracy_score(y_test, y_pred))
# print(classification_report(y_test, y_pred))

# #  SHAP
# print("\nRunning SHAP...")

# explainer = shap.TreeExplainer(model)
# shap_values = explainer.shap_values(X_test)

# shap.summary_plot(shap_values, X_test)

# sample = X_test.iloc[0:1]

# shap.force_plot(
#     explainer.expected_value[0],
#     shap_values[0][0],
#     sample,
#     matplotlib=True
# )

# #  SAVE
# joblib.dump(model, RISK_MODEL_PATH)
# joblib.dump(le, RISK_MODEL_PATH.with_name('risk_label_encoder.pkl'))
# joblib.dump(le_dist, RISK_MODEL_PATH.with_name('risk_district_encoder.pkl'))
# joblib.dump(FEATURES, RISK_MODEL_PATH.with_name('risk_features.pkl'))

# print("\n Risk model saved successfully")

# #  PREDICTION FUNCTION
# def predict_risk(input_data, model, encoder, features):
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

#     return {
#         "prediction": label,
#         "confidence": confidence,
#         "probabilities": probs
#     }





# import pandas as pd
# import numpy as np
# import joblib
# import xgboost as xgb
# import shap
# import os
# import matplotlib.pyplot as plt

# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# from app.config import RISK_MODEL_PATH
# from pathlib import Path

# # loading data 
# BASE_DIR = Path(__file__).resolve().parent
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

# # date processing 
# df["date"] = pd.to_datetime(df["date"])
# df = df.sort_values(by=["district","date"]).reset_index(drop=True)

# df["month"] = df["date"].dt.month

# # micro climate visualisation 
# plt.figure()
# plt.plot(df["date"], df["rainfall"])
# plt.title("Rainfall Trend")
# plt.xlabel("Date")
# plt.ylabel("Rainfall")
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()

# plt.figure()
# plt.plot(df["date"], df["temperature"])
# plt.title("Temperature Trend")
# plt.xlabel("Date")
# plt.ylabel("Temperature")
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()

# # feature engineering 
# df["rainfall_3d_sum"] = df.groupby("district")["rainfall"].transform(
#     lambda x: x.shift(1).rolling(3, min_periods=1).sum()
# )

# df["rainfall_10d_sum"] = df.groupby("district")["rainfall"].transform(
#     lambda x: x.shift(1).rolling(10, min_periods=1).sum()
# )

# df["dry_day"] = (df["rainfall"] < 1).astype(int)
# df["wet_day"] = (df["rainfall"] > 5).astype(int)

# df["dry_spell_7d"] = df.groupby("district")["dry_day"].transform(
#     lambda x: x.shift(1).rolling(7, min_periods=1).sum()
# )

# df["wet_spell_7d"] = df.groupby("district")["wet_day"].transform(
#     lambda x: x.shift(1).rolling(7, min_periods=1).sum()
# )

# df["heavy_rain"] = (df["rainfall"] > 20).astype(int)
# df["no_rain"] = (df["rainfall"] == 0).astype(int)

# df["high_temp"] = (df["temperature"] > 35).astype(int)
# df["low_temp"] = (df["temperature"] < 15).astype(int)

# df["temp_variation"] = df.groupby("district")["temperature"].transform(
#     lambda x: x.shift(1).rolling(3, min_periods=1).std()
# ).fillna(0)

# df["heatwave"] = (df["temperature"] > 38).astype(int)

# df["high_humidity"] = (df["humidity"] > 80).astype(int)
# df["low_humidity"] = (df["humidity"] < 30).astype(int)

# df["rainfall_trend"] = df.groupby("district")["rainfall"].diff().fillna(0)
# df["temp_trend"] = df.groupby("district")["temperature"].diff().fillna(0)

# df["soil_moisture_est"] = (
#     df["rainfall_10d_sum"] * 0.5 +
#     df["humidity"] * 0.3
# )

# # encoding 
# le_dist = LabelEncoder()
# df["district"] = le_dist.fit_transform(df["district"])

# df = df.dropna()

# # features list 
# FEATURES = [
#     'rainfall','temperature','humidity',
#     'rainfall_3d_sum','rainfall_10d_sum',
#     'dry_spell_7d','wet_spell_7d',
#     'heavy_rain','no_rain',
#     'high_temp','low_temp',
#     'temp_variation','heatwave',
#     'high_humidity','low_humidity',
#     'soil_moisture_est',
#     'rainfall_trend','temp_trend',
#     'month','district'
# ]

# X = df[FEATURES]
# y = df["risk_level"]

# # encode target 
# le = LabelEncoder()
# y_enc = le.fit_transform(y)

# # split 
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y_enc,
#     test_size=0.2,
#     random_state=42,
#     stratify=y_enc
# )

# # model 
# model = xgb.XGBClassifier(
#     objective="multi:softprob",
#     num_class=len(np.unique(y_enc)),
#     n_estimators=400,
#     max_depth=6,
#     learning_rate=0.05,
#     subsample=0.85,
#     colsample_bytree=0.85,
#     random_state=42,
#     eval_metric="mlogloss"
# )

# model.fit(X_train, y_train, verbose=False)

# # evaluation
# y_pred = model.predict(X_test)

# acc = accuracy_score(y_test, y_pred)
# print("Accuracy:", acc)
# print(classification_report(y_test, y_pred))

# #  Accuracy graph
# plt.figure()
# plt.bar(["Accuracy"], [acc])
# plt.title("Risk Model Accuracy")
# plt.ylabel("Score")
# plt.tight_layout()
# plt.show()

# # Confusion matrix
# cm = confusion_matrix(y_test, y_pred)
# plt.figure()
# plt.imshow(cm)
# plt.title("Confusion Matrix")
# plt.colorbar()
# plt.tight_layout()
# plt.show()

# # shap
# print("\nRunning SHAP...")

# explainer = shap.TreeExplainer(model)
# shap_values = explainer.shap_values(X_test)

# shap.summary_plot(shap_values, X_test)

# # save
# joblib.dump(model, RISK_MODEL_PATH)
# joblib.dump(le, RISK_MODEL_PATH.with_name('risk_label_encoder.pkl'))
# joblib.dump(le_dist, RISK_MODEL_PATH.with_name('risk_district_encoder.pkl'))
# joblib.dump(FEATURES, RISK_MODEL_PATH.with_name('risk_features.pkl'))

# print("\n Risk model saved successfully")









# import pandas as pd
# import numpy as np
# import joblib
# import xgboost as xgb
# import shap
# import os
# import matplotlib.pyplot as plt

# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report
# from sklearn.utils.class_weight import compute_class_weight

# # path
# data_folder = "data/outputified"
# model_dir = "models"

# os.makedirs(model_dir, exist_ok=True)

# # load data
# csv_files = []
# for root, dirs, files in os.walk(data_folder):
#     for file in files:
#         if file.endswith(".csv"):
#             csv_files.append(os.path.join(root, file))

# df_list = []
# for file in csv_files:
#     print("loading:", file)
#     try:
#         temp_df = pd.read_csv(file)
#         df_list.append(temp_df)
#     except:
#         continue

# if not df_list:
#     raise Exception("no data found")

# df = pd.concat(df_list, ignore_index=True).drop_duplicates()

# print("dataset shape:", df.shape)

# # date
# df["date"] = pd.to_datetime(df["date"], errors="coerce")
# df = df.dropna(subset=["date"])
# df = df.sort_values("date")

# df["month"] = df["date"].dt.month

# # feature engineering (safe)
# df["rainfall_3d_sum"] = df["rainfall"].rolling(3).mean()
# df["rainfall_10d_sum"] = df["rainfall"].rolling(10).mean()

# df["temp_5d_avg"] = df["temperature"].rolling(5).mean()
# df["humidity_5d_avg"] = df["humidity"].rolling(5).mean()

# df["rainfall_trend"] = df["rainfall"].diff().fillna(0)
# df["temp_trend"] = df["temperature"].diff().fillna(0)

# df["weather_stability"] = (
#     abs(df["rainfall_trend"]) +
#     abs(df["temp_trend"])
# )

# df["soil_moisture_est"] = (
#     df["rainfall_10d_sum"] * 0.5 +
#     df["humidity_5d_avg"] * 0.3
# )

# # remove leakage features
# FEATURES = [
#     "rainfall_3d_sum",
#     "rainfall_10d_sum",
#     "temp_5d_avg",
#     "humidity_5d_avg",
#     "rainfall_trend",
#     "temp_trend",
#     "weather_stability",
#     "soil_moisture_est",
#     "month"
# ]

# df = df.dropna(subset=FEATURES)

# X = df[FEATURES]
# y = df["risk_level"]

# # encode
# le = LabelEncoder()
# y_enc = le.fit_transform(y)

# # split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y_enc,
#     test_size=0.2,
#     random_state=42,
#     stratify=y_enc
# )

# # class weights
# class_weights = compute_class_weight(
#     class_weight="balanced",
#     classes=np.unique(y_train),
#     y=y_train
# )

# weights = {i: class_weights[i] for i in range(len(class_weights))}
# sample_weights = np.array([weights[val] for val in y_train])

# # model
# model = xgb.XGBClassifier(
#     objective="multi:softprob",
#     num_class=len(np.unique(y_enc)),
#     n_estimators=500,
#     max_depth=6,
#     learning_rate=0.05,
#     subsample=0.85,
#     colsample_bytree=0.85,
#     reg_lambda=2,
#     reg_alpha=1,
#     eval_metric="mlogloss",
#     random_state=42
# )

# model.fit(X_train, y_train, sample_weight=sample_weights)

# # prediction
# preds = model.predict(X_test)

# # evaluation
# print("accuracy:", accuracy_score(y_test, preds))
# print(classification_report(y_test, preds))

# # shap (safe)
# explainer = shap.TreeExplainer(model)
# sample = X_test.sample(100)

# shap_values = explainer.shap_values(sample)
# shap.summary_plot(shap_values, sample)

# # save
# joblib.dump(model, f"{model_dir}/risk_model.pkl")
# joblib.dump(le, f"{model_dir}/risk_label_encoder.pkl")
# joblib.dump(FEATURES, f"{model_dir}/risk_features.pkl")

# print("risk model saved successfully")









import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
import shap
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# paths
data_folder = "data/outputified"
model_dir = "models"

os.makedirs(model_dir, exist_ok=True)

# loading data 

csv_files = []
for root, dirs, files in os.walk(data_folder):
    for file in files:
        if file.endswith(".csv"):
            csv_files.append(os.path.join(root, file))

df_list = []
for file in csv_files:
    print("loading:", file)
    try:
        temp_df = pd.read_csv(file)
        df_list.append(temp_df)
    except:
        continue

df = pd.concat(df_list, ignore_index=True).drop_duplicates()
print("dataset shape:", df.shape)

# date  and basic feature 

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date"])
df = df.sort_values("date")

df["month"] = df["date"].dt.month

# avg temp
df["avg_temp"] = (df["temperature_max"] + df["temperature_min"]) / 2

# creating risk class

def assign_risk(row):
    score = 0

    if row["rainfall"] > 180 or row["rainfall"] < 5:
        score += 2

    if row["avg_temp"] > 40 or row["avg_temp"] < 8:
        score += 2

    if row["humidity"] > 95 or row["humidity"] < 15:
        score += 1

    if row["soil_moisture"] < 0.15:
        score += 2

    if score >= 5:
        return "High Risk"
    elif score >= 3:
        return "Medium Risk"
    else:
        return "Low Risk"

df["risk_level"] = df.apply(assign_risk, axis=1)

print("\nOriginal Distribution:\n", df["risk_level"].value_counts())

# smart sampling 

df_high = df[df["risk_level"] == "High Risk"]
df_medium = df[df["risk_level"] == "Medium Risk"]

df_high_upsampled = df_high.sample(
    # n=int(0.4 * len(df_medium)),
    n= 1049,
    replace=True,
    random_state=42
)

df = pd.concat([df, df_high_upsampled])

print("\nBalanced Distribution:\n", df["risk_level"].value_counts())

# visualization 

plt.figure()
df["risk_level"].value_counts().plot(kind="bar")
plt.title("Risk Distribution")
plt.show()

# feature engineering 

df["rainfall_3d_sum"] = df["rainfall"].rolling(3, min_periods=1).mean()
df["rainfall_10d_sum"] = df["rainfall"].rolling(10, min_periods=1).mean()

df["temp_5d_avg"] = df["avg_temp"].rolling(5, min_periods=1).mean()
df["humidity_5d_avg"] = df["humidity"].rolling(5, min_periods=1).mean()

df["rainfall_trend"] = df["rainfall"].diff().fillna(0)
df["temp_trend"] = df["avg_temp"].diff().fillna(0)

df["weather_stability"] = (
    abs(df["rainfall_trend"]) +
    abs(df["temp_trend"])
)

df["soil_moisture_est"] = (
    df["rainfall_10d_sum"] * 0.5 +
    df["humidity_5d_avg"] * 0.3
)

FEATURES = [
    "rainfall_3d_sum",
    "rainfall_10d_sum",
    "temp_5d_avg",
    "humidity_5d_avg",
    "rainfall_trend",
    "temp_trend",
    "weather_stability",
    "soil_moisture_est",
    "month"
]

df = df.dropna(subset=FEATURES)

X = df[FEATURES]
y = df["risk_level"]

# encoding  

le = LabelEncoder()
y_enc = le.fit_transform(y)

# split 

X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc,
    test_size=0.2,
    random_state=42,
    stratify=y_enc
)

# class weight 

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

weights = {i: class_weights[i] for i in range(len(class_weights))}

# moderate boost
weights[2] *= 1

sample_weights = np.array([weights[val] for val in y_train])

# model

model = xgb.XGBClassifier(
    objective="multi:softprob",
    num_class=len(np.unique(y_enc)),
    n_estimators=600,
    max_depth=7,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_lambda=2,
    reg_alpha=1,
    eval_metric="mlogloss",
    random_state=42
)

model.fit(X_train, y_train, sample_weight=sample_weights)

# threshold prediction 

probs = model.predict_proba(X_test)

preds = []
for p in probs:
    if p[2] > 0.90:
        preds.append(2)
    else:
        preds.append(np.argmax(p))

preds = np.array(preds)

# evaluation 

print("\nAccuracy:", accuracy_score(y_test, preds))
print(classification_report(y_test, preds))

# confusion matrix
cm = confusion_matrix(y_test, preds)
plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()
plt.show()

#shap

explainer = shap.TreeExplainer(model)
sample = X_test.sample(100)

shap_values = explainer.shap_values(sample)
shap.summary_plot(shap_values, sample)

# save 
joblib.dump(model, f"{model_dir}/risk_model.pkl")
joblib.dump(le, f"{model_dir}/risk_label_encoder.pkl")
joblib.dump(FEATURES, f"{model_dir}/risk_features.pkl")

df.to_csv("data/processed_with_risk.csv", index=False)

print("\n FINAL RISK MODEL READY")