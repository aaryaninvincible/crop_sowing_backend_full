# import pandas as pd
# import xgboost as xgb
# import joblib
# import os
# import numpy as np
# import shap
# import matplotlib.pyplot as plt

# from sklearn.model_selection import train_test_split, cross_val_score
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# # loading data
# dataset_folder = "file_path"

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

# # date sort
# df["date"] = pd.to_datetime(df[["year","month","day"]])
# df = df.sort_values(by=["district","date"])

# # timme features
# df["day_of_year"] = df["date"].dt.dayofyear
# df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

# # lag features
# for lag in [1,2,3]:
#     df[f"temp_lag{lag}"] = df.groupby("district")["temperature"].shift(lag)
#     df[f"rainfall_lag{lag}"] = df.groupby("district")["rainfall"].shift(lag)
#     df[f"humidity_lag{lag}"] = df.groupby("district")["humidity"].shift(lag)

# # rolling features
# df["rainfall_3d_avg"] = df.groupby("district")["rainfall"].transform(lambda x: x.rolling(3).mean())
# df["rainfall_7d_avg"] = df.groupby("district")["rainfall"].transform(lambda x: x.rolling(7).mean())

# df["temp_3d_avg"] = df.groupby("district")["temperature"].transform(lambda x: x.rolling(3).mean())
# df["temp_7d_avg"] = df.groupby("district")["temperature"].transform(lambda x: x.rolling(7).mean())

# df["humidity_3d_avg"] = df.groupby("district")["humidity"].transform(lambda x: x.rolling(3).mean())
# df["humidity_7d_avg"] = df.groupby("district")["humidity"].transform(lambda x: x.rolling(7).mean())

# # trend features
# df["rainfall_trend"] = df.groupby("district")["rainfall"].diff()
# df["temp_trend"] = df.groupby("district")["temperature"].diff()
# df["humidity_trend"] = df.groupby("district")["humidity"].diff()

# # initial extreme
# df["heavy_rain"] = 0
# df["hot_day"] = 0
# df["humid_day"] = 0

# # agriculture features
# df["humidity_index"] = df["humidity"] / 100

# # cyclic features
# df["sin_day"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
# df["cos_day"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

# df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
# df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

# # encode district
# district_encoder = LabelEncoder()
# df["district"] = district_encoder.fit_transform(df["district"])

# # drop na 
# df = df.dropna()

# # features
# FEATURES = [
#     'year','month','day',
#     'day_of_year','week_of_year',

#     'temperature','rainfall','humidity','soil_moisture',

#     'temp_lag1','temp_lag2','temp_lag3',
#     'rainfall_lag1','rainfall_lag2','rainfall_lag3',
#     'humidity_lag1','humidity_lag2','humidity_lag3',

#     'rainfall_3d_avg','rainfall_7d_avg',
#     'temp_3d_avg','temp_7d_avg',
#     'humidity_3d_avg','humidity_7d_avg',

#     'rainfall_trend','temp_trend','humidity_trend',

#     'heavy_rain','hot_day','humid_day',

#     'humidity_index',

#     'sin_day','cos_day',
#     'month_sin','month_cos',

#     'district'
# ]

# # threshold tuning
# def find_best_thresholds(df, FEATURES):
#     best_score = 0
#     best_params = {}

#     for r in [10,15,20]:
#         for t in [30,32,35]:
#             for h in [70,75,80]:

#                 temp_df = df.copy()

#                 temp_df["heavy_rain"] = (temp_df["rainfall"] > r).astype(int)
#                 temp_df["hot_day"] = (temp_df["temperature"] > t).astype(int)
#                 temp_df["humid_day"] = (temp_df["humidity"] > h).astype(int)

#                 temp_df = temp_df.dropna()

#                 X_temp = temp_df[FEATURES]
#                 y_temp = temp_df["sowing_class"]

#                 le_temp = LabelEncoder()
#                 y_temp = le_temp.fit_transform(y_temp)

#                 X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(
#                     X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
#                 )

#                 model_temp = xgb.XGBClassifier(eval_metric="mlogloss")
#                 model_temp.fit(X_train_t, y_train_t, verbose=False)

#                 acc = accuracy_score(y_test_t, model_temp.predict(X_test_t))

#                 if acc > best_score:
#                     best_score = acc
#                     best_params = {"rain": r, "temp": t, "humid": h}

#     print("Best thresholds:", best_params)
#     return best_params

# print("\n Finding best thresholds...")
# best = find_best_thresholds(df, FEATURES)

# df["heavy_rain"] = (df["rainfall"] > best["rain"]).astype(int)
# df["hot_day"] = (df["temperature"] > best["temp"]).astype(int)
# df["humid_day"] = (df["humidity"] > best["humid"]).astype(int)

# # model data
# X = df[FEATURES]
# y = df["sowing_class"]

# le = LabelEncoder()
# y_encoded = le.fit_transform(y)

# X_train, X_test, y_train, y_test = train_test_split(
#     X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
# )

# # model
# model = xgb.XGBClassifier(
#     objective="multi:softprob",
#     num_class=3,
#     n_estimators=800,
#     max_depth=8,
#     learning_rate=0.02,
#     subsample=0.9,
#     colsample_bytree=0.9,
#     gamma=0.2,
#     reg_lambda=2,
#     reg_alpha=0.5,
#     random_state=42,
#     eval_metric="mlogloss"
# )

# model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=True)

# # evaluation
# y_pred = model.predict(X_test)

# print("\nAccuracy:", accuracy_score(y_test, y_pred))
# print("\nClassification Report:\n", classification_report(y_test, y_pred))
# print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# cv_scores = cross_val_score(model, X, y_encoded, cv=5)
# print("\nCV Accuracy:", cv_scores.mean())

# # shap explainability
# print("\n Running SHAP...")

# explainer = shap.TreeExplainer(model)
# shap_values = explainer.shap_values(X_test)

# # Summary plot
# shap.summary_plot(shap_values, X_test)

# # Single prediction explain
# shap.force_plot(
#     explainer.expected_value,
#     shap_values[0],
#     X_test.iloc[0],
#     matplotlib=True
# )

# plt.show()

# # save
# joblib.dump(model, "sowing_xgboost_model.pkl")
# joblib.dump(le, "sowing_label_encoder.pkl")
# joblib.dump(district_encoder, "district_encoder.pkl")

# print("\nModel saved successfully")












# import pandas as pd
# import xgboost as xgb
# import joblib
# import os
# import numpy as np
# import shap
# import matplotlib.pyplot as plt

# from sklearn.model_selection import train_test_split, cross_val_score
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# from sklearn.utils.class_weight import compute_class_weight

# # loading data
# dataset_folder = "file_path"

# csv_files = []
# for root, dirs, files in os.walk(dataset_folder):
#     for file in files:
#         if file.endswith(".csv"):
#             csv_files.append(os.path.join(root, file))

# df_list = []
# for file in csv_files:
#     try:
#         print("Loading:", file)
#         temp_df = pd.read_csv(file, engine='python', encoding='latin1', on_bad_lines='skip')
#         df_list.append(temp_df)
#     except:
#         continue

# df = pd.concat(df_list, ignore_index=True)
# print("Dataset shape:", df.shape)

# # date processing 
# df["date"] = pd.to_datetime(df[["year","month","day"]])
# df = df.sort_values(by=["district","date"]).reset_index(drop=True)

# df["day_of_year"] = df["date"].dt.dayofyear
# df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

# # feature engineering 
# for lag in [1,2,3]:
#     df[f"temp_lag{lag}"] = df.groupby("district")["temperature"].shift(lag)
#     df[f"rainfall_lag{lag}"] = df.groupby("district")["rainfall"].shift(lag)
#     df[f"humidity_lag{lag}"] = df.groupby("district")["humidity"].shift(lag)

# df["rainfall_3d_avg"] = df.groupby("district")["rainfall"].transform(lambda x: x.rolling(3).mean())
# df["rainfall_7d_avg"] = df.groupby("district")["rainfall"].transform(lambda x: x.rolling(7).mean())

# df["temp_3d_avg"] = df.groupby("district")["temperature"].transform(lambda x: x.rolling(3).mean())
# df["temp_7d_avg"] = df.groupby("district")["temperature"].transform(lambda x: x.rolling(7).mean())

# df["humidity_3d_avg"] = df.groupby("district")["humidity"].transform(lambda x: x.rolling(3).mean())
# df["humidity_7d_avg"] = df.groupby("district")["humidity"].transform(lambda x: x.rolling(7).mean())

# df["rainfall_trend"] = df.groupby("district")["rainfall"].diff()
# df["temp_trend"] = df.groupby("district")["temperature"].diff()
# df["humidity_trend"] = df.groupby("district")["humidity"].diff()

# df["heavy_rain"] = 0
# df["hot_day"] = 0
# df["humid_day"] = 0

# df["humidity_index"] = df["humidity"] / 100

# # cyclic
# df["sin_day"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
# df["cos_day"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

# df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
# df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

# # encode district
# district_encoder = LabelEncoder()
# df["district"] = district_encoder.fit_transform(df["district"])

# df = df.dropna()

# # features list 
# FEATURES = [
#     'month','day_of_year','week_of_year',
#     'temperature','rainfall','humidity','soil_moisture',
#     'temp_lag1','temp_lag2','temp_lag3',
#     'rainfall_lag1','rainfall_lag2','rainfall_lag3',
#     'humidity_lag1','humidity_lag2','humidity_lag3',
#     'rainfall_3d_avg','rainfall_7d_avg',
#     'temp_3d_avg','temp_7d_avg',
#     'humidity_3d_avg','humidity_7d_avg',
#     'rainfall_trend','temp_trend','humidity_trend',
#     'heavy_rain','hot_day','humid_day',
#     'humidity_index',
#     'sin_day','cos_day','month_sin','month_cos',
#     'district'
# ]

# # threshold tuning
# def find_best_thresholds(df, FEATURES):
#     best_score = 0
#     best_params = {}

#     for r in [5,10,15]:
#         for t in [30,33,36]:
#             for h in [60,70,80]:

#                 temp_df = df.copy()
#                 temp_df["heavy_rain"] = (temp_df["rainfall"] > r).astype(int)
#                 temp_df["hot_day"] = (temp_df["temperature"] > t).astype(int)
#                 temp_df["humid_day"] = (temp_df["humidity"] > h).astype(int)

#                 temp_df = temp_df.dropna()

#                 X_temp = temp_df[FEATURES]
#                 y_temp = LabelEncoder().fit_transform(temp_df["sowing_class"])

#                 X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(
#                     X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
#                 )

#                 model_temp = xgb.XGBClassifier(eval_metric="mlogloss")
#                 model_temp.fit(X_train_t, y_train_t, verbose=False)

#                 acc = accuracy_score(y_test_t, model_temp.predict(X_test_t))

#                 if acc > best_score:
#                     best_score = acc
#                     best_params = {"rain": r, "temp": t, "humid": h}

#     print("Best thresholds:", best_params)
#     return best_params

# best = find_best_thresholds(df, FEATURES)

# df["heavy_rain"] = (df["rainfall"] > best["rain"]).astype(int)
# df["hot_day"] = (df["temperature"] > best["temp"]).astype(int)
# df["humid_day"] = (df["humidity"] > best["humid"]).astype(int)

# # model trainging 
# X = df[FEATURES]
# y = df["sowing_class"]

# le = LabelEncoder()
# y_encoded = le.fit_transform(y)

# # class weights
# class_weights = compute_class_weight(
#     class_weight='balanced',
#     classes=np.unique(y_encoded),
#     y=y_encoded
# )

# weights = {i: class_weights[i] for i in range(len(class_weights))}
# sample_weight = [weights[label] for label in y_encoded]

# X_train, X_test, y_train, y_test = train_test_split(
#     X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
# )

# sample_weight_train = [weights[label] for label in y_train]

# model = xgb.XGBClassifier(
#     objective="multi:softprob",
#     num_class=len(np.unique(y_encoded)),
#     n_estimators=600,
#     max_depth=6,
#     learning_rate=0.03,
#     subsample=0.8,
#     colsample_bytree=0.8,
#     gamma=0.1,
#     reg_lambda=1.5,
#     reg_alpha=0.3,
#     min_child_weight=3,
#     random_state=42,
#     eval_metric="mlogloss"
# )

# model.fit(X_train, y_train, sample_weight=sample_weight_train,
#           eval_set=[(X_test, y_test)], verbose=True)

# # evaluation 
# y_pred = model.predict(X_test)
# y_proba = model.predict_proba(X_test)

# print("Accuracy:", accuracy_score(y_test, y_pred))
# print(classification_report(y_test, y_pred))
# print(confusion_matrix(y_test, y_pred))

# print("CV Score:", cross_val_score(model, X, y_encoded, cv=5).mean())

# # predicction function
# def predict_with_confidence(model, X, label_encoder):
#     pred_encoded = model.predict(X)
#     pred_label = label_encoder.inverse_transform(pred_encoded)

#     proba = model.predict_proba(X)
#     confidence = np.max(proba, axis=1)

#     class_probs = []
#     for i in range(len(X)):
#         probs = {
#             label_encoder.inverse_transform([j])[0]: float(proba[i][j])
#             for j in range(len(proba[i]))
#         }
#         class_probs.append(probs)

#     return pred_label, class_probs, confidence

# # shap
# explainer = shap.TreeExplainer(model)

# X_sample = X_test.sample(100)
# shap_values = explainer.shap_values(X_sample)

# shap.summary_plot(shap_values, X_sample)

# shap.force_plot(
#     explainer.expected_value,
#     shap_values[0],
#     X_sample.iloc[0],
#     matplotlib=True
# )

# plt.show()

# # feature importance 
# feature_importance = pd.DataFrame({
#     "feature": FEATURES,
#     "importance": model.feature_importances_
# }).sort_values(by="importance", ascending=False)

# print(feature_importance.head(10))

# # saving
# joblib.dump(model, "sowing_model.pkl")
# joblib.dump(le, "label_encoder.pkl")
# joblib.dump(district_encoder, "district_encoder.pkl")

# print("Model saved successfully")












# import pandas as pd
# import xgboost as xgb
# from catboost import CatBoostClassifier
# from lightgbm import LGBMClassifier
# import joblib
# import os
# import numpy as np
# import shap
# import matplotlib.pyplot as plt

# from sklearn.model_selection import train_test_split, cross_val_score
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# from sklearn.utils.class_weight import compute_class_weight

# # loading files
# dataset_folder = "data/outputified"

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
# df["date"] = pd.to_datetime(df[["year","month","day"]])
# df = df.sort_values(by=["district","date"]).reset_index(drop=True)

# df["day_of_year"] = df["date"].dt.dayofyear
# df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

# # feature engineering
# for lag in [1,2,3]:
#     df[f"temp_lag{lag}"] = df.groupby("district")["temperature"].shift(lag)
#     df[f"rainfall_lag{lag}"] = df.groupby("district")["rainfall"].shift(lag)
#     df[f"humidity_lag{lag}"] = df.groupby("district")["humidity"].shift(lag)

# df["rainfall_3d_avg"] = df.groupby("district")["rainfall"].transform(lambda x: x.rolling(3).mean())
# df["rainfall_7d_avg"] = df.groupby("district")["rainfall"].transform(lambda x: x.rolling(7).mean())

# df["temp_3d_avg"] = df.groupby("district")["temperature"].transform(lambda x: x.rolling(3).mean())
# df["temp_7d_avg"] = df.groupby("district")["temperature"].transform(lambda x: x.rolling(7).mean())

# df["humidity_3d_avg"] = df.groupby("district")["humidity"].transform(lambda x: x.rolling(3).mean())
# df["humidity_7d_avg"] = df.groupby("district")["humidity"].transform(lambda x: x.rolling(7).mean())

# df["rainfall_trend"] = df.groupby("district")["rainfall"].diff()
# df["temp_trend"] = df.groupby("district")["temperature"].diff()
# df["humidity_trend"] = df.groupby("district")["humidity"].diff()

# df["heavy_rain"] = 0
# df["hot_day"] = 0
# df["humid_day"] = 0

# df["humidity_index"] = df["humidity"] / 100

# # cyclic
# df["sin_day"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
# df["cos_day"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

# df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
# df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

# # encode district
# district_encoder = LabelEncoder()
# df["district"] = district_encoder.fit_transform(df["district"])

# df = df.dropna()

# # features list
# FEATURES = [
#     'month','day_of_year','week_of_year',
#     'temperature','rainfall','humidity','soil_moisture',
#     'temp_lag1','temp_lag2','temp_lag3',
#     'rainfall_lag1','rainfall_lag2','rainfall_lag3',
#     'humidity_lag1','humidity_lag2','humidity_lag3',
#     'rainfall_3d_avg','rainfall_7d_avg',
#     'temp_3d_avg','temp_7d_avg',
#     'humidity_3d_avg','humidity_7d_avg',
#     'rainfall_trend','temp_trend','humidity_trend',
#     'heavy_rain','hot_day','humid_day',
#     'humidity_index',
#     'sin_day','cos_day','month_sin','month_cos',
#     'district'
# ]

# # threshold tuning
# def find_best_thresholds(df, FEATURES):
#     best_score = 0
#     best_params = {}

#     for r in [5,10,15]:
#         for t in [30,33,36]:
#             for h in [60,70,80]:

#                 temp_df = df.copy()
#                 temp_df["heavy_rain"] = (temp_df["rainfall"] > r).astype(int)
#                 temp_df["hot_day"] = (temp_df["temperature"] > t).astype(int)
#                 temp_df["humid_day"] = (temp_df["humidity"] > h).astype(int)

#                 temp_df = temp_df.dropna()

#                 X_temp = temp_df[FEATURES]
#                 y_temp = LabelEncoder().fit_transform(temp_df["sowing_class"])

#                 X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(
#                     X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
#                 )

#                 model_temp = xgb.XGBClassifier(eval_metric="mlogloss")
#                 model_temp.fit(X_train_t, y_train_t, verbose=False)

#                 acc = accuracy_score(y_test_t, model_temp.predict(X_test_t))

#                 if acc > best_score:
#                     best_score = acc
#                     best_params = {"rain": r, "temp": t, "humid": h}

#     print("Best thresholds:", best_params)
#     return best_params

# best = find_best_thresholds(df, FEATURES)

# df["heavy_rain"] = (df["rainfall"] > best["rain"]).astype(int)
# df["hot_day"] = (df["temperature"] > best["temp"]).astype(int)
# df["humid_day"] = (df["humidity"] > best["humid"]).astype(int)

# # model training 
# X = df[FEATURES]
# y = df["sowing_class"]

# le = LabelEncoder()
# y_encoded = le.fit_transform(y)

# # class weights
# class_weights = compute_class_weight(
#     class_weight='balanced',
#     classes=np.unique(y_encoded),
#     y=y_encoded
# )

# weights = {i: class_weights[i] for i in range(len(class_weights))}
# sample_weight_train = [weights[label] for label in y_encoded]

# X_train, X_test, y_train, y_test = train_test_split(
#     X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
# )

# sample_weight_train = [weights[label] for label in y_train]

# # XGBoost
# model_xgb = xgb.XGBClassifier(
#     objective="multi:softprob",
#     num_class=len(np.unique(y_encoded)),
#     n_estimators=500,
#     max_depth=6,
#     learning_rate=0.03,
#     subsample=0.8,
#     colsample_bytree=0.8,
#     random_state=42,
#     eval_metric="mlogloss"
# )

# # LightGBM
# model_lgb = LGBMClassifier(
#     n_estimators=500,
#     max_depth=6,
#     learning_rate=0.03,
#     random_state=42
# )

# # CatBoost
# model_cat = CatBoostClassifier(
#     iterations=500,
#     depth=6,
#     learning_rate=0.03,
#     loss_function='MultiClass',
#     verbose=False,
#     random_state=42
# )

# # train
# model_xgb.fit(X_train, y_train, sample_weight=sample_weight_train)
# model_lgb.fit(X_train, y_train)
# model_cat.fit(X_train, y_train)

# # ensemble prediction
# def ensemble_predict(models, X, label_encoder):
#     model_xgb, model_lgb, model_cat = models

#     proba_xgb = model_xgb.predict_proba(X)
#     proba_lgb = model_lgb.predict_proba(X)
#     proba_cat = model_cat.predict_proba(X)

#     final_proba = (proba_xgb + proba_lgb + proba_cat) / 3

#     pred_encoded = np.argmax(final_proba, axis=1)
#     pred_label = label_encoder.inverse_transform(pred_encoded)

#     confidence = np.max(final_proba, axis=1)

#     return pred_label, final_proba, confidence

# # evaluation
# pred, probs, conf = ensemble_predict(
#     (model_xgb, model_lgb, model_cat), X_test, le
# )

# y_pred = le.transform(pred)

# print("Accuracy:", accuracy_score(y_test, y_pred))
# print(classification_report(y_test, y_pred))
# print(confusion_matrix(y_test, y_pred))

# # shap xgboost only 
# explainer = shap.TreeExplainer(model_xgb)

# X_sample = X_test.sample(100)
# shap_values = explainer.shap_values(X_sample)

# shap.summary_plot(shap_values, X_sample)

# # save
# joblib.dump(model_xgb, "xgb_model.pkl")
# joblib.dump(model_lgb, "lgb_model.pkl")
# joblib.dump(model_cat, "cat_model.pkl")
# joblib.dump(le, "label_encoder.pkl")
# joblib.dump(district_encoder, "district_encoder.pkl")

# print("Model saved successfully")











import pandas as pd
import xgboost as xgb
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import numpy as np
import os
import joblib
import shap
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# load data
dataset_folder = "data/outputified"

files = []
for root, dirs, f in os.walk(dataset_folder):
    for file in f:
        if file.endswith(".csv"):
            files.append(os.path.join(root, file))

df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
print("dataset shape:", df.shape)

# date
df["date"] = pd.to_datetime(df[["year","month","day"]])
df = df.sort_values(["district","date"])

# avg temp
df["avg_temp"] = (df["temperature_max"] + df["temperature_min"]) / 2

# lag features
for lag in [1,2,3]:
    df[f"temp_lag{lag}"] = df.groupby("district")["avg_temp"].shift(lag)
    df[f"rain_lag{lag}"] = df.groupby("district")["rainfall"].shift(lag)
    df[f"hum_lag{lag}"] = df.groupby("district")["humidity"].shift(lag)

# rolling
df["rain_7d"] = df.groupby("district")["rainfall"].shift(1).rolling(7).mean()
df["temp_7d"] = df.groupby("district")["avg_temp"].shift(1).rolling(7).mean()
df["hum_7d"] = df.groupby("district")["humidity"].shift(1).rolling(7).mean()

# trends
df["rain_trend"] = df.groupby("district")["rainfall"].diff()
df["temp_trend"] = df.groupby("district")["avg_temp"].diff()

# stability
df["stability"] = abs(df["rain_trend"]) + abs(df["temp_trend"])

# interaction
df["rain_temp_interaction"] = df["rain_7d"] * df["temp_7d"]

# confidence
df["confidence_index"] = (
    (df["rain_7d"]/100) +
    (df["temp_7d"]/35) +
    (df["hum_7d"]/100)
)

# improved score
def rule_score(row):
    score = 0

    if 15 <= row["rain_7d"] <= 120:
        score += 2

    if 18 <= row["temp_7d"] <= 32:
        score += 2

    if row["hum_7d"] > 45:
        score += 1

    # extra boost for strong sowing condition
    if row["rain_7d"] > 60 and row["temp_7d"] > 24:
        score += 1

    return score

df["score"] = df.apply(rule_score, axis=1)

# class mapping
def convert_class(score):
    if score >= 4:
        return 2
    elif score >= 2:
        return 1
    else:
        return 0

df["temp_target"] = df["score"].apply(convert_class)

# future shift
df["sowing_class"] = df.groupby("district")["temp_target"].shift(-3)

df = df.dropna()

# class distribution
print("\nclass distribution:\n", df["sowing_class"].value_counts())

# boost class 2 if needed
class_counts = df["sowing_class"].value_counts()
if 2 not in class_counts or class_counts[2] < 100:
    df_class2 = df[df["sowing_class"] == 2]
    df = pd.concat([df, df_class2.sample(300, replace=True, random_state=42)])

# encoding
le_dist = LabelEncoder()
df["district"] = le_dist.fit_transform(df["district"])

features = [
    "rain_lag1","rain_lag2","rain_lag3",
    "temp_lag1","temp_lag2","temp_lag3",
    "hum_lag1","hum_lag2","hum_lag3",
    "rain_trend","temp_trend",
    "stability","rain_temp_interaction",
    "confidence_index","score","district"
]

X = df[features]
y = df["sowing_class"]

le = LabelEncoder()
y_enc = le.fit_transform(y)

# time split
split = int(len(df)*0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y_enc[:split]
y_test = y_enc[split:]

print("train classes:", np.unique(y_train))

# improved class weights
weights = {0:1.0, 1:1.7, 2:3.2}
sample_weights = [weights[i] for i in y_train]

# models
model_xgb = xgb.XGBClassifier(n_estimators=300, max_depth=5)
model_lgb = LGBMClassifier(n_estimators=300)
model_cat = CatBoostClassifier(iterations=300, verbose=False)

model_xgb.fit(X_train, y_train, sample_weight=sample_weights)
model_lgb.fit(X_train, y_train)
model_cat.fit(X_train, y_train)

# improved prediction logic
def predict(models, X):
    p1 = models[0].predict_proba(X)
    p2 = models[1].predict_proba(X)
    p3 = models[2].predict_proba(X)

    probs = (p1 + p2 + p3) / 3

    preds = []
    for p in probs:

        if len(p) == 3:
            if p[2] > 0.28:
                preds.append(2)
            elif p[1] > 0.45:
                preds.append(1)
            else:
                preds.append(np.argmax(p))
        else:
            preds.append(np.argmax(p))

    return np.array(preds)

pred = predict((model_xgb, model_lgb, model_cat), X_test)

# results
print("\naccuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

# plots
plt.figure()
df["sowing_class"].value_counts().plot(kind="bar")
plt.title("Final Class Distribution")
plt.show()

xgb.plot_importance(model_xgb)
plt.show()

# shap
explainer = shap.TreeExplainer(model_xgb)
sample = X_test.sample(100)
shap_values = explainer.shap_values(sample)
shap.summary_plot(shap_values, sample)

# save
joblib.dump(model_xgb, "xgb_model.pkl")
joblib.dump(model_lgb, "lgb_model.pkl")
joblib.dump(model_cat, "cat_model.pkl")
joblib.dump(le, "label_encoder.pkl")

print("\nfinal optimized model ready")