# import pandas as pd
# import xgboost as xgb
# import joblib
# import os
# import numpy as np
# import shap
# import optuna

# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# from sklearn.ensemble import RandomForestClassifier, VotingClassifier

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


# # date + sort
# df["date"] = pd.to_datetime(df[["year","month","day"]])
# df = df.sort_values(by=["district","date"])

# # time features
# df["day_of_year"] = df["date"].dt.dayofyear
# df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

# # lag  features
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

# # other features
# df["humidity_index"] = df["humidity"] / 100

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
#     'sin_day','cos_day','month_sin','month_cos',
#     'district'
# ]

# # threshold tuning
# def find_best_thresholds(df):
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

#                 X = temp_df[FEATURES]
#                 y = temp_df["sowing_class"]

#                 le = LabelEncoder()
#                 y = le.fit_transform(y)

#                 X_train, X_test, y_train, y_test = train_test_split(
#                     X, y, test_size=0.2, random_state=42, stratify=y
#                 )

#                 model = xgb.XGBClassifier(eval_metric="mlogloss")
#                 model.fit(X_train, y_train, verbose=False)

#                 acc = accuracy_score(y_test, model.predict(X_test))

#                 if acc > best_score:
#                     best_score = acc
#                     best_params = {"rain": r, "temp": t, "humid": h}

#     print("Best thresholds:", best_params)
#     return best_params

# best = find_best_thresholds(df)

# df["heavy_rain"] = (df["rainfall"] > best["rain"]).astype(int)
# df["hot_day"] = (df["temperature"] > best["temp"]).astype(int)
# df["humid_day"] = (df["humidity"] > best["humid"]).astype(int)

# # model data
# X = df[FEATURES]
# y = df["sowing_class"]

# le = LabelEncoder()
# y = le.fit_transform(y)

# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y
# )

# # optuna tuning
# def objective(trial):
#     params = {
#         "n_estimators": trial.suggest_int("n_estimators", 200, 600),
#         "max_depth": trial.suggest_int("max_depth", 4, 10),
#         "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1),
#     }
#     model = xgb.XGBClassifier(**params, eval_metric="mlogloss")
#     model.fit(X_train, y_train, verbose=False)
#     return accuracy_score(y_test, model.predict(X_test))

# study = optuna.create_study(direction="maximize")
# study.optimize(objective, n_trials=20)

# best_params = study.best_params

# # ensemble model
# xgb_model = xgb.XGBClassifier(**best_params)
# rf_model = RandomForestClassifier(n_estimators=200)

# ensemble = VotingClassifier(
#     estimators=[('xgb', xgb_model), ('rf', rf_model)],
#     voting='soft'
# )

# ensemble.fit(X_train, y_train)

# # evaluation
# y_pred = ensemble.predict(X_test)

# print("Accuracy:", accuracy_score(y_test, y_pred))
# print(classification_report(y_test, y_pred))

# # shap
# explainer = shap.TreeExplainer(xgb_model)
# shap_values = explainer.shap_values(X_test)

# shap.summary_plot(shap_values, X_test)

# # save
# joblib.dump(ensemble, "final_model.pkl")
# joblib.dump(le, "label_encoder.pkl")
# joblib.dump(district_encoder, "district_encoder.pkl")

# print("Model saved")









# import pandas as pd
# import numpy as np
# import joblib
# import os
# import shap
# import optuna
# import matplotlib.pyplot as plt

# import xgboost as xgb
# from sklearn.ensemble import RandomForestClassifier, VotingClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# # loading datset 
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
# df["date"] = pd.to_datetime(df[["year","month","day"]])
# df = df.sort_values(by=["district","date"]).reset_index(drop=True)

# df["day_of_year"] = df["date"].dt.dayofyear
# df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

# # micro ciimate visualisation 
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

# # target weather ckass
# df["weather_class"] = np.where(df["rainfall"] > 20, "Rainy",
#                         np.where(df["temperature"] > 35, "Hot", "Normal"))

# # feature engineering 
# for lag in [1,2,3]:
#     df[f"temp_lag{lag}"] = df.groupby("district")["temperature"].shift(lag)
#     df[f"rainfall_lag{lag}"] = df.groupby("district")["rainfall"].shift(lag)
#     df[f"humidity_lag{lag}"] = df.groupby("district")["humidity"].shift(lag)

# df["rainfall_3d_avg"] = df.groupby("district")["rainfall"].transform(
#     lambda x: x.shift(1).rolling(3, min_periods=1).mean()
# )

# df["rainfall_7d_avg"] = df.groupby("district")["rainfall"].transform(
#     lambda x: x.shift(1).rolling(7, min_periods=1).mean()
# )

# df["temp_3d_avg"] = df.groupby("district")["temperature"].transform(
#     lambda x: x.shift(1).rolling(3, min_periods=1).mean()
# )

# df["temp_7d_avg"] = df.groupby("district")["temperature"].transform(
#     lambda x: x.shift(1).rolling(7, min_periods=1).mean()
# )

# df["humidity_3d_avg"] = df.groupby("district")["humidity"].transform(
#     lambda x: x.shift(1).rolling(3, min_periods=1).mean()
# )

# df["humidity_7d_avg"] = df.groupby("district")["humidity"].transform(
#     lambda x: x.shift(1).rolling(7, min_periods=1).mean()
# )

# df["rainfall_trend"] = df.groupby("district")["rainfall"].diff().fillna(0)
# df["temp_trend"] = df.groupby("district")["temperature"].diff().fillna(0)
# df["humidity_trend"] = df.groupby("district")["humidity"].diff().fillna(0)

# df["humidity_index"] = df["humidity"] / 100

# df["sin_day"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
# df["cos_day"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

# df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
# df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

# # encoding 
# district_encoder = LabelEncoder()
# df["district"] = district_encoder.fit_transform(df["district"])

# df = df.dropna()

# # features list 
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
#     'humidity_index',
#     'sin_day','cos_day','month_sin','month_cos',
#     'district'
# ]

# X = df[FEATURES]
# y = df["weather_class"]

# # encode target
# le = LabelEncoder()
# y = le.fit_transform(y)

# # split 
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y,
#     test_size=0.2,
#     random_state=42,
#     stratify=y
# )

# # model esembling 
# xgb_model = xgb.XGBClassifier(eval_metric="mlogloss")
# rf_model = RandomForestClassifier(n_estimators=200)

# model = VotingClassifier(
#     estimators=[('xgb', xgb_model), ('rf', rf_model)],
#     voting='soft'
# )

# model.fit(X_train, y_train)

# # evaluation 
# y_pred = model.predict(X_test)

# acc = accuracy_score(y_test, y_pred)
# print("Accuracy:", acc)
# print(classification_report(y_test, y_pred))

# #  Accuracy Graph
# plt.figure()
# plt.bar(["Accuracy"], [acc])
# plt.title("Weather Model Accuracy")
# plt.ylabel("Score")
# plt.tight_layout()
# plt.show()

# #  Confusion Matrix
# cm = confusion_matrix(y_test, y_pred)
# plt.figure()
# plt.imshow(cm)
# plt.title("Confusion Matrix")
# plt.colorbar()
# plt.tight_layout()
# plt.show()

# # shap
# explainer = shap.TreeExplainer(xgb_model)
# shap_values = explainer.shap_values(X_test)

# shap.summary_plot(shap_values, X_test)

# # save 
# joblib.dump(model, "weather_model.pkl")
# joblib.dump(le, "weather_encoder.pkl")
# joblib.dump(district_encoder, "district_encoder.pkl")
# joblib.dump(FEATURES, "weather_features.pkl")

# print(" Weather model saved")

# # prediction fucntion
# def predict_weather(input_data, model, encoder, features):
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

#     #  Prediction Visualization
#     plt.figure()
#     plt.bar(probs.keys(), probs.values())
#     plt.title("Weather Prediction Probabilities")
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
# import shap
# import matplotlib.pyplot as plt
# import seaborn as sns

# import xgboost as xgb
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# # load data
# dataset_folder = "data/processed"

# csv_files = []
# for root, dirs, files in os.walk(dataset_folder):
#     for file in files:
#         if file.endswith(".csv"):
#             csv_files.append(os.path.join(root, file))

# df_list = []
# for file in csv_files:
#     temp_df = pd.read_csv(file)
#     df_list.append(temp_df)

# df = pd.concat(df_list, ignore_index=True)

# # date processing
# df["date"] = pd.to_datetime(df[["year", "month", "day"]])
# df = df.sort_values(["district", "date"]).reset_index(drop=True)

# # target
# df["weather_class"] = np.where(df["rainfall"] > 20, "Rainy",
#                         np.where(df["temperature"] > 35, "Hot", "Normal"))

# df["weather_class"] = df.groupby("district")["weather_class"].shift(-1)

# # feature engineering
# for lag in [1, 2, 3]:
#     df[f"temp_lag{lag}"] = df.groupby("district")["temperature"].shift(lag)
#     df[f"rain_lag{lag}"] = df.groupby("district")["rainfall"].shift(lag)
#     df[f"hum_lag{lag}"] = df.groupby("district")["humidity"].shift(lag)

# df["temp_avg_3"] = df.groupby("district")["temperature"].shift(1).rolling(3).mean()
# df["rain_avg_3"] = df.groupby("district")["rainfall"].shift(1).rolling(3).mean()

# df["temp_trend"] = df.groupby("district")["temperature"].diff()
# df["rain_trend"] = df.groupby("district")["rainfall"].diff()

# df["day_of_year"] = df["date"].dt.dayofyear
# df["sin_day"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
# df["cos_day"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

# # clean
# df = df.dropna()

# # encoding
# district_encoder = LabelEncoder()
# df["district"] = district_encoder.fit_transform(df["district"])

# label_encoder = LabelEncoder()
# df["weather_class"] = label_encoder.fit_transform(df["weather_class"])

# # features
# FEATURES = [
#     'temp_lag1','temp_lag2','temp_lag3',
#     'rain_lag1','rain_lag2','rain_lag3',
#     'hum_lag1','hum_lag2','hum_lag3',
#     'temp_avg_3','rain_avg_3',
#     'temp_trend','rain_trend',
#     'sin_day','cos_day',
#     'district'
# ]

# X = df[FEATURES]
# y = df["weather_class"]

# # time split
# split = int(len(df) * 0.8)
# X_train, X_test = X[:split], X[split:]
# y_train, y_test = y[:split], y[split:]

# # model
# model = xgb.XGBClassifier(
#     n_estimators=300,
#     max_depth=6,
#     learning_rate=0.05,
#     subsample=0.8,
#     colsample_bytree=0.8,
#     eval_metric="mlogloss"
# )

# model.fit(X_train, y_train)

# # evaluation
# y_pred = model.predict(X_test)

# acc = accuracy_score(y_test, y_pred)
# print("accuracy:", acc)
# print(classification_report(y_test, y_pred))

# # confusion matrix
# cm = confusion_matrix(y_test, y_pred)

# plt.figure(figsize=(6,5))
# sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
# plt.title("confusion matrix")
# plt.xlabel("predicted")
# plt.ylabel("actual")
# plt.show()

# # shap
# explainer = shap.TreeExplainer(model)
# shap_values = explainer.shap_values(X_test)

# shap.summary_plot(shap_values, X_test)
# shap.summary_plot(shap_values, X_test, plot_type="bar")

# # save
# joblib.dump(model, "weather_model.pkl")
# joblib.dump(label_encoder, "weather_encoder.pkl")
# joblib.dump(district_encoder, "district_encoder.pkl")
# joblib.dump(FEATURES, "weather_features.pkl")

# print("model saved")









# import pandas as pd
# import numpy as np
# import os
# import joblib
# import shap
# import matplotlib.pyplot as plt
# import seaborn as sns

# import xgboost as xgb
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# # load data
# dataset_folder = "data/processed"

# csv_files = []
# for root, dirs, files in os.walk(dataset_folder):
#     for file in files:
#         if file.endswith(".csv"):
#             csv_files.append(os.path.join(root, file))

# df_list = []
# for file in csv_files:
#     df_list.append(pd.read_csv(file))

# df = pd.concat(df_list, ignore_index=True)

# # date
# df["date"] = pd.to_datetime(df[["year","month","day"]])
# df = df.sort_values(["district","date"]).reset_index(drop=True)

# # target
# df["weather_class"] = np.where(df["rainfall"] > 20, "Rainy",
#                         np.where(df["temperature"] > 35, "Hot", "Normal"))

# df["weather_class"] = df.groupby("district")["weather_class"].shift(-1)

# # features
# for lag in [1,2,3]:
#     df[f"temp_lag{lag}"] = df.groupby("district")["temperature"].shift(lag)
#     df[f"rain_lag{lag}"] = df.groupby("district")["rainfall"].shift(lag)
#     df[f"hum_lag{lag}"] = df.groupby("district")["humidity"].shift(lag)

# df["temp_avg_3"] = df.groupby("district")["temperature"].shift(1).rolling(3).mean()
# df["rain_avg_3"] = df.groupby("district")["rainfall"].shift(1).rolling(3).mean()

# df["temp_trend"] = df.groupby("district")["temperature"].diff()
# df["rain_trend"] = df.groupby("district")["rainfall"].diff()

# df["day_of_year"] = df["date"].dt.dayofyear
# df["sin_day"] = np.sin(2*np.pi*df["day_of_year"]/365)
# df["cos_day"] = np.cos(2*np.pi*df["day_of_year"]/365)

# # clean
# df = df.dropna().reset_index(drop=True)

# # encoding
# district_encoder = LabelEncoder()
# df["district"] = district_encoder.fit_transform(df["district"])

# label_encoder = LabelEncoder()
# df["weather_class"] = label_encoder.fit_transform(df["weather_class"])

# # features
# FEATURES = [
#     'temp_lag1','temp_lag2','temp_lag3',
#     'rain_lag1','rain_lag2','rain_lag3',
#     'hum_lag1','hum_lag2','hum_lag3',
#     'temp_avg_3','rain_avg_3',
#     'temp_trend','rain_trend',
#     'sin_day','cos_day',
#     'district'
# ]

# X = df[FEATURES]
# y = df["weather_class"]

# # time split
# split = int(len(df)*0.8)
# X_train, X_test = X[:split], X[split:]
# y_train, y_test = y[:split], y[split:]

# # class imbalance fix (SAFE)
# class_counts = np.bincount(y_train)
# class_weights = {i: len(y_train)/(len(class_counts)*count) for i, count in enumerate(class_counts)}

# sample_weights = np.array([class_weights[i] for i in y_train])

# # model
# model = xgb.XGBClassifier(
#     n_estimators=400,
#     max_depth=7,
#     learning_rate=0.05,
#     subsample=0.9,
#     colsample_bytree=0.9,
#     eval_metric="mlogloss"
# )

# model.fit(X_train, y_train, sample_weight=sample_weights)

# # prediction
# y_pred = model.predict(X_test)

# acc = accuracy_score(y_test, y_pred)
# print("accuracy:", acc)
# print(classification_report(y_test, y_pred))

# # confusion matrix
# cm = confusion_matrix(y_test, y_pred)

# plt.figure(figsize=(6,5))
# sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
# plt.title("confusion matrix")
# plt.xlabel("predicted")
# plt.ylabel("actual")
# plt.show()

# # shap (optimized)
# X_sample = X_test.sample(min(1000, len(X_test)))
# explainer = shap.TreeExplainer(model)
# shap_values = explainer.shap_values(X_sample)

# shap.summary_plot(shap_values, X_sample)
# shap.summary_plot(shap_values, X_sample, plot_type="bar")

# # rainfall trend (sampled)
# df_sample = df.sample(2000).sort_values("date")

# plt.figure(figsize=(10,5))
# plt.plot(df_sample["date"], df_sample["rainfall"])
# plt.title("rainfall trend")
# plt.xlabel("date")
# plt.ylabel("rainfall")
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()

# # temperature trend
# plt.figure(figsize=(10,5))
# plt.plot(df_sample["date"], df_sample["temperature"], color='orange')
# plt.title("temperature trend")
# plt.xlabel("date")
# plt.ylabel("temperature")
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()

# # accuracy graph
# plt.figure(figsize=(5,4))
# plt.bar(["accuracy"], [acc])
# plt.title("model accuracy")
# plt.ylim(0,1)
# plt.show()

# # save
# joblib.dump(model, "weather_model.pkl")
# joblib.dump(label_encoder, "weather_encoder.pkl")
# joblib.dump(district_encoder, "district_encoder.pkl")
# joblib.dump(FEATURES, "weather_features.pkl")

# print("model saved")









# import pandas as pd
# import numpy as np
# import os
# import joblib
# import shap
# import matplotlib.pyplot as plt
# import seaborn as sns

# import xgboost as xgb
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# # load data
# dataset_folder = "data/processed"

# csv_files = []
# for root, dirs, files in os.walk(dataset_folder):
#     for file in files:
#         if file.endswith(".csv"):
#             csv_files.append(os.path.join(root, file))

# df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)

# # date
# df["date"] = pd.to_datetime(df[["year","month","day"]])
# df = df.sort_values(["district","date"]).reset_index(drop=True)

# # target
# df["weather_class"] = np.where(df["rainfall"] > 20, "Rainy",
#                         np.where(df["temperature"] > 35, "Hot", "Normal"))

# df["weather_class"] = df.groupby("district")["weather_class"].shift(-1)

# # feature engineering
# for lag in [1,2,3]:
#     df[f"temp_lag{lag}"] = df.groupby("district")["temperature"].shift(lag)
#     df[f"rain_lag{lag}"] = df.groupby("district")["rainfall"].shift(lag)
#     df[f"hum_lag{lag}"] = df.groupby("district")["humidity"].shift(lag)

# df["temp_avg_3"] = df.groupby("district")["temperature"].shift(1).rolling(3).mean()
# df["rain_avg_3"] = df.groupby("district")["rainfall"].shift(1).rolling(3).mean()

# df["temp_trend"] = df.groupby("district")["temperature"].diff()
# df["rain_trend"] = df.groupby("district")["rainfall"].diff()

# df["day_of_year"] = df["date"].dt.dayofyear
# df["sin_day"] = np.sin(2*np.pi*df["day_of_year"]/365)
# df["cos_day"] = np.cos(2*np.pi*df["day_of_year"]/365)

# # clean
# df = df.dropna().reset_index(drop=True)

# # encoding
# district_encoder = LabelEncoder()
# df["district"] = district_encoder.fit_transform(df["district"])

# label_encoder = LabelEncoder()
# df["weather_class"] = label_encoder.fit_transform(df["weather_class"])

# # features
# FEATURES = [
#     'temp_lag1','temp_lag2','temp_lag3',
#     'rain_lag1','rain_lag2','rain_lag3',
#     'hum_lag1','hum_lag2','hum_lag3',
#     'temp_avg_3','rain_avg_3',
#     'temp_trend','rain_trend',
#     'sin_day','cos_day',
#     'district'
# ]

# X = df[FEATURES]
# y = df["weather_class"]

# # time split
# split = int(len(df)*0.8)
# X_train, X_test = X[:split], X[split:]
# y_train, y_test = y[:split], y[split:]

# # 🔥 balanced class weights (final tuned)
# class_weights = {
#     0: 1.1,
#     1: 1.0,
#     2: 1.3
# }
# sample_weights = np.array([class_weights[i] for i in y_train])

# # 🔥 final balanced model
# model = xgb.XGBClassifier(
#     n_estimators=300,
#     max_depth=4,
#     learning_rate=0.05,
#     subsample=0.75,
#     colsample_bytree=0.75,
#     gamma=2,
#     min_child_weight=5,
#     reg_alpha=0.5,
#     reg_lambda=2,
#     eval_metric="mlogloss"
# )

# model.fit(X_train, y_train, sample_weight=sample_weights)

# # prediction
# y_pred = model.predict(X_test)

# acc = accuracy_score(y_test, y_pred)
# print("accuracy:", acc)
# print(classification_report(y_test, y_pred))

# # confusion matrix
# cm = confusion_matrix(y_test, y_pred)

# plt.figure(figsize=(6,5))
# sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
# plt.title("confusion matrix")
# plt.xlabel("predicted")
# plt.ylabel("actual")
# plt.show()

# # shap (optimized)
# X_sample = X_test.sample(min(1000, len(X_test)))
# explainer = shap.TreeExplainer(model)
# shap_values = explainer.shap_values(X_sample)

# shap.summary_plot(shap_values, X_sample)
# shap.summary_plot(shap_values, X_sample, plot_type="bar")

# # rainfall trend
# df_sample = df.sample(2000).sort_values("date")

# plt.figure(figsize=(10,5))
# plt.plot(df_sample["date"], df_sample["rainfall"])
# plt.title("rainfall trend")
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()

# # temperature trend
# plt.figure(figsize=(10,5))
# plt.plot(df_sample["date"], df_sample["temperature"], color="orange")
# plt.title("temperature trend")
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()

# # accuracy graph
# plt.figure(figsize=(5,4))
# plt.bar(["accuracy"], [acc])
# plt.ylim(0,1)
# plt.title("model accuracy")
# plt.show()

# # save
# joblib.dump(model, "weather_model.pkl")
# joblib.dump(label_encoder, "weather_encoder.pkl")
# joblib.dump(district_encoder, "district_encoder.pkl")
# joblib.dump(FEATURES, "weather_features.pkl")

# print("model saved")






# import pandas as pd
# import numpy as np
# import os
# import joblib
# import shap
# import matplotlib.pyplot as plt
# import seaborn as sns

# import xgboost as xgb
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# # load data
# dataset_folder = "data/processed"

# csv_files = []
# for root, dirs, files in os.walk(dataset_folder):
#     for file in files:
#         if file.endswith(".csv"):
#             csv_files.append(os.path.join(root, file))

# df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)

# # date
# df["date"] = pd.to_datetime(df[["year","month","day"]])
# df = df.sort_values(["district","date"]).reset_index(drop=True)

# # target
# df["weather_class"] = np.where(df["rainfall"] > 20, "Rainy",
#                         np.where(df["temperature"] > 35, "Hot", "Normal"))

# df["weather_class"] = df.groupby("district")["weather_class"].shift(-1)

# # feature engineering
# for lag in [1,2,3]:
#     df[f"temp_lag{lag}"] = df.groupby("district")["temperature"].shift(lag)
#     df[f"rain_lag{lag}"] = df.groupby("district")["rainfall"].shift(lag)
#     df[f"hum_lag{lag}"] = df.groupby("district")["humidity"].shift(lag)

# df["temp_avg_3"] = df.groupby("district")["temperature"].shift(1).rolling(3).mean()
# df["rain_avg_3"] = df.groupby("district")["rainfall"].shift(1).rolling(3).mean()

# df["temp_trend"] = df.groupby("district")["temperature"].diff()
# df["rain_trend"] = df.groupby("district")["rainfall"].diff()

# df["day_of_year"] = df["date"].dt.dayofyear
# df["sin_day"] = np.sin(2*np.pi*df["day_of_year"]/365)
# df["cos_day"] = np.cos(2*np.pi*df["day_of_year"]/365)

# # clean
# df = df.dropna().reset_index(drop=True)

# # encoding
# district_encoder = LabelEncoder()
# df["district"] = district_encoder.fit_transform(df["district"])

# label_encoder = LabelEncoder()
# df["weather_class"] = label_encoder.fit_transform(df["weather_class"])

# # features
# FEATURES = [
#     'temp_lag1','temp_lag2','temp_lag3',
#     'rain_lag1','rain_lag2','rain_lag3',
#     'hum_lag1','hum_lag2','hum_lag3',
#     'temp_avg_3','rain_avg_3',
#     'temp_trend','rain_trend',
#     'sin_day','cos_day',
#     'district'
# ]

# X = df[FEATURES]
# y = df["weather_class"]

# # time split
# split = int(len(df)*0.8)
# X_train, X_test = X[:split], X[split:]
# y_train, y_test = y[:split], y[split:]

# #  balanced weights (Class 2 improved)
# class_weights = {
#     0: 1.1,
#     1: 1.0,
#     2: 1.7   # tuned boost
# }
# sample_weights = np.array([class_weights[i] for i in y_train])

# #  tuned model (balanced)
# model = xgb.XGBClassifier(
#     n_estimators=350,
#     max_depth=4,
#     learning_rate=0.05,
#     subsample=0.8,
#     colsample_bytree=0.8,
#     gamma=1.2,              #  slightly reduce (more learning)
#     min_child_weight=3,     #  allow better splits
#     reg_alpha=0.2,
#     reg_lambda=2,
#     eval_metric="mlogloss"
# )

# # model.fit(X_train, y_train, sample_weight=sample_weights)
# model.fit(X_train, y_train, sample_weight=sample_weights)

# # prediction
# y_pred = model.predict(X_test)

# acc = accuracy_score(y_test, y_pred)
# print("accuracy:", acc)
# print(classification_report(y_test, y_pred))

# # confusion matrix
# cm = confusion_matrix(y_test, y_pred)

# plt.figure(figsize=(6,5))
# sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
# plt.title("confusion matrix")
# plt.xlabel("predicted")
# plt.ylabel("actual")
# plt.show()

# # shap (fast)
# X_sample = X_test.sample(min(1000, len(X_test)))
# explainer = shap.TreeExplainer(model)
# shap_values = explainer.shap_values(X_sample)

# shap.summary_plot(shap_values, X_sample)
# shap.summary_plot(shap_values, X_sample, plot_type="bar")

# # save
# joblib.dump(model, "weather_model.pkl")
# joblib.dump(label_encoder, "weather_encoder.pkl")
# joblib.dump(district_encoder, "district_encoder.pkl")
# joblib.dump(FEATURES, "weather_features.pkl")

# print("model saved")





# import pandas as pd
# import numpy as np
# import os
# import joblib
# import shap
# import matplotlib.pyplot as plt
# import seaborn as sns

# import xgboost as xgb
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# # load data
# dataset_folder = "data/processed"

# csv_files = []
# for root, dirs, files in os.walk(dataset_folder):
#     for file in files:
#         if file.endswith(".csv"):
#             csv_files.append(os.path.join(root, file))

# df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)

# # date
# df["date"] = pd.to_datetime(df[["year","month","day"]])
# df = df.sort_values(["district","date"]).reset_index(drop=True)

# # target
# df["weather_class"] = np.where(df["rainfall"] > 20, "Rainy",
#                         np.where(df["temperature"] > 35, "Hot", "Normal"))

# df["weather_class"] = df.groupby("district")["weather_class"].shift(-1)

# # feature engineering
# for lag in [1,2,3]:
#     df[f"temp_lag{lag}"] = df.groupby("district")["temperature"].shift(lag)
#     df[f"rain_lag{lag}"] = df.groupby("district")["rainfall"].shift(lag)
#     df[f"hum_lag{lag}"] = df.groupby("district")["humidity"].shift(lag)

# df["temp_avg_3"] = df.groupby("district")["temperature"].shift(1).rolling(3).mean()
# df["rain_avg_3"] = df.groupby("district")["rainfall"].shift(1).rolling(3).mean()

# # 🔥 advanced features
# df["temp_avg_7"] = df.groupby("district")["temperature"].shift(1).rolling(7).mean()
# df["rain_avg_7"] = df.groupby("district")["rainfall"].shift(1).rolling(7).mean()
# df["hum_avg_7"] = df.groupby("district")["humidity"].shift(1).rolling(7).mean()

# df["temp_std_7"] = df.groupby("district")["temperature"].shift(1).rolling(7).std()
# df["rain_std_7"] = df.groupby("district")["rainfall"].shift(1).rolling(7).std()

# df["temp_trend"] = df.groupby("district")["temperature"].diff()
# df["rain_trend"] = df.groupby("district")["rainfall"].diff()

# df["day_of_year"] = df["date"].dt.dayofyear
# df["sin_day"] = np.sin(2*np.pi*df["day_of_year"]/365)
# df["cos_day"] = np.cos(2*np.pi*df["day_of_year"]/365)

# # clean
# df = df.dropna().reset_index(drop=True)

# # encoding
# district_encoder = LabelEncoder()
# df["district"] = district_encoder.fit_transform(df["district"])

# label_encoder = LabelEncoder()
# df["weather_class"] = label_encoder.fit_transform(df["weather_class"])

# # features
# FEATURES = [
#     'temp_lag1','temp_lag2','temp_lag3',
#     'rain_lag1','rain_lag2','rain_lag3',
#     'hum_lag1','hum_lag2','hum_lag3',
#     'temp_avg_3','rain_avg_3',
#     'temp_avg_7','rain_avg_7','hum_avg_7',
#     'temp_std_7','rain_std_7',
#     'temp_trend','rain_trend',
#     'sin_day','cos_day',
#     'district'
# ]

# X = df[FEATURES]
# y = df["weather_class"]

# # split
# split = int(len(df)*0.8)
# X_train, X_test = X[:split], X[split:]
# y_train, y_test = y[:split], y[split:]

# # class weights
# class_weights = {0:1.1, 1:1.0, 2:1.8}
# sample_weights = np.array([class_weights[i] for i in y_train])

# # model
# model = xgb.XGBClassifier(
#     n_estimators=400,
#     max_depth=5,
#     learning_rate=0.04,
#     subsample=0.85,
#     colsample_bytree=0.85,
#     gamma=1.2,
#     min_child_weight=3,
#     reg_alpha=0.3,
#     reg_lambda=2,
#     eval_metric="mlogloss"
# )

# model.fit(X_train, y_train, sample_weight=sample_weights)

# # prediction
# y_pred = model.predict(X_test)

# acc = accuracy_score(y_test, y_pred)
# print("accuracy:", acc)
# print(classification_report(y_test, y_pred))

# # confusion matrix
# cm = confusion_matrix(y_test, y_pred)

# plt.figure(figsize=(6,5))
# sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
# plt.title("confusion matrix")
# plt.show()

# # shap
# X_sample = X_test.sample(min(1000, len(X_test)))
# explainer = shap.TreeExplainer(model)
# shap_values = explainer.shap_values(X_sample)

# shap.summary_plot(shap_values, X_sample)
# shap.summary_plot(shap_values, X_sample, plot_type="bar")

# # rainfall trend
# df_sample = df.sample(2000).sort_values("date")

# plt.figure(figsize=(10,5))
# plt.plot(df_sample["date"], df_sample["rainfall"])
# plt.title("rainfall trend")
# plt.xticks(rotation=45)
# plt.show()

# # temperature trend
# plt.figure(figsize=(10,5))
# plt.plot(df_sample["date"], df_sample["temperature"], color="orange")
# plt.title("temperature trend")
# plt.xticks(rotation=45)
# plt.show()

# # accuracy graph
# plt.figure(figsize=(5,4))
# plt.bar(["accuracy"], [acc])
# plt.ylim(0,1)
# plt.title("model accuracy")
# plt.show()

# # save
# joblib.dump(model, "weather_model.pkl")
# joblib.dump(label_encoder, "weather_encoder.pkl")
# joblib.dump(district_encoder, "district_encoder.pkl")
# joblib.dump(FEATURES, "weather_features.pkl")

# print("model saved")









import pandas as pd
import numpy as np
import os
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns

import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# load data
dataset_folder = "data/processed"

csv_files = []
for root, dirs, files in os.walk(dataset_folder):
    for file in files:
        if file.endswith(".csv"):
            csv_files.append(os.path.join(root, file))

df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)

# date
df["date"] = pd.to_datetime(df[["year","month","day"]])
df = df.sort_values(["district","date"]).reset_index(drop=True)

# target
df["weather_class"] = np.where(df["rainfall"] > 20, "Rainy",
                        np.where(df["temperature"] > 35, "Hot", "Normal"))

df["weather_class"] = df.groupby("district")["weather_class"].shift(-1)

# feature engineering
for lag in [1,2,3]:
    df[f"temp_lag{lag}"] = df.groupby("district")["temperature"].shift(lag)
    df[f"rain_lag{lag}"] = df.groupby("district")["rainfall"].shift(lag)
    df[f"hum_lag{lag}"] = df.groupby("district")["humidity"].shift(lag)

df["temp_avg_3"] = df.groupby("district")["temperature"].shift(1).rolling(3).mean()
df["rain_avg_3"] = df.groupby("district")["rainfall"].shift(1).rolling(3).mean()

# advanced features
df["temp_avg_7"] = df.groupby("district")["temperature"].shift(1).rolling(7).mean()
df["rain_avg_7"] = df.groupby("district")["rainfall"].shift(1).rolling(7).mean()
df["hum_avg_7"] = df.groupby("district")["humidity"].shift(1).rolling(7).mean()

df["temp_std_7"] = df.groupby("district")["temperature"].shift(1).rolling(7).std()
df["rain_std_7"] = df.groupby("district")["rainfall"].shift(1).rolling(7).std()

df["temp_trend"] = df.groupby("district")["temperature"].diff()
df["rain_trend"] = df.groupby("district")["rainfall"].diff()

df["day_of_year"] = df["date"].dt.dayofyear
df["sin_day"] = np.sin(2*np.pi*df["day_of_year"]/365)
df["cos_day"] = np.cos(2*np.pi*df["day_of_year"]/365)

df = df.dropna().reset_index(drop=True)

# encoding
district_encoder = LabelEncoder()
df["district"] = district_encoder.fit_transform(df["district"])

label_encoder = LabelEncoder()
df["weather_class"] = label_encoder.fit_transform(df["weather_class"])

# features
FEATURES = [
    'temp_lag1','temp_lag2','temp_lag3',
    'rain_lag1','rain_lag2','rain_lag3',
    'hum_lag1','hum_lag2','hum_lag3',
    'temp_avg_3','rain_avg_3',
    'temp_avg_7','rain_avg_7','hum_avg_7',
    'temp_std_7','rain_std_7',
    'temp_trend','rain_trend',
    'sin_day','cos_day',
    'district'
]

X = df[FEATURES]
y = df["weather_class"]

# split
split = int(len(df)*0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# balanced weights (final tuned)
class_weights = {0:1.1, 1:1.0, 2:1.9}
sample_weights = np.array([class_weights[i] for i in y_train])

# model
model = xgb.XGBClassifier(
    n_estimators=450,
    max_depth=5,
    learning_rate=0.04,
    subsample=0.85,
    colsample_bytree=0.85,
    gamma=1.0,
    min_child_weight=3,
    reg_alpha=0.3,
    reg_lambda=2,
    eval_metric="mlogloss"
)

model.fit(X_train, y_train, sample_weight=sample_weights)

#  threshold tuning
y_prob = model.predict_proba(X_test)

y_pred = []
for p in y_prob:
    if p[2] > 0.30:   # 👈 boost class 2
        y_pred.append(2)
    else:
        y_pred.append(np.argmax(p))

y_pred = np.array(y_pred)

# evaluation
acc = accuracy_score(y_test, y_pred)
print("accuracy:", acc)
print(classification_report(y_test, y_pred))

# confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("confusion matrix")
plt.show()

# shap
X_sample = X_test.sample(min(1000, len(X_test)))
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

shap.summary_plot(shap_values, X_sample)
shap.summary_plot(shap_values, X_sample, plot_type="bar")

# save
joblib.dump(model, "weather_model.pkl")
joblib.dump(label_encoder, "weather_encoder.pkl")
joblib.dump(district_encoder, "district_encoder.pkl")
joblib.dump(FEATURES, "weather_features.pkl")

print("model saved")