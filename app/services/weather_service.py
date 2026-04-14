# # Weather forecasting logic
# import pandas as pd
# from prophet import Prophet
# import joblib
# from app.config import WEATHER_MODEL_PATH

# class WeatherForecaster:
#     def __init__(self):
#         # Load pre-trained Prophet model (saved with joblib)
#         self.model = joblib.load(WEATHER_MODEL_PATH)

#     def forecast(self, days=15):
#         # Create future dataframe
#         future = self.model.make_future_dataframe(periods=days)
#         forecast = self.model.predict(future)
#         # Return relevant columns: ds, yhat (temperature, etc.)
#         # In practice, you might have separate models for each variable.
#         # For simplicity, we assume model predicts temperature.
#         return forecast[['ds', 'yhat']].tail(days).to_dict(orient='records')
# ---------------------------------------------------------------------------------------
# import pandas as pd
# import joblib
# from app.config import WEATHER_MODEL_PATH
# class WeatherForecaster:
#     def __init__(self):
#         # Load three separate Prophet models (temperature, humidity, rainfall)
#         # Assume model files are named accordingly
#         self.temp_model = joblib.load(WEATHER_MODEL_PATH.with_name("weather_model_temp.pkl"))
#         self.humidity_model = joblib.load(WEATHER_MODEL_PATH.with_name("weather_model_humidity.pkl"))
#         self.rain_model = joblib.load(WEATHER_MODEL_PATH.with_name("weather_model_rain.pkl"))

#     def forecast(self, days=15):
#         # Create future dataframe for each model
#         future_temp = self.temp_model.make_future_dataframe(periods=days)
#         future_humidity = self.humidity_model.make_future_dataframe(periods=days)
#         future_rain = self.rain_model.make_future_dataframe(periods=days)

#         # Get predictions
#         forecast_temp = self.temp_model.predict(future_temp)[['ds', 'yhat']].tail(days)
#         forecast_humidity = self.humidity_model.predict(future_humidity)[['ds', 'yhat']].tail(days)
#         forecast_rain = self.rain_model.predict(future_rain)[['ds', 'yhat']].tail(days)

#         # Merge into single DataFrame
#         forecast = forecast_temp.rename(columns={'yhat': 'temperature'})
#         forecast['humidity'] = forecast_humidity['yhat'].values
#         forecast['rainfall'] = forecast_rain['yhat'].values
#         return forecast
#  ---------------------------------------------------------------------------------------------------------------

# import pandas as pd
# import joblib
# import requests
# from app.config import WEATHER_MODEL_PATH

# API_KEY = "YOUR_API_KEY"   # OpenWeatherMap key

# class WeatherForecaster:

#     def __init__(self):
#         # Prophet models
#         self.temp_model = joblib.load(WEATHER_MODEL_PATH.with_name("weather_model_temp.pkl"))
#         self.humidity_model = joblib.load(WEATHER_MODEL_PATH.with_name("weather_model_humidity.pkl"))
#         self.rain_model = joblib.load(WEATHER_MODEL_PATH.with_name("weather_model_rain.pkl"))

#     # real time weather
#     def get_current_weather(self, lat, lon):
#         url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={API_KEY}&units=metric"

#         res = requests.get(url).json()

#         return {
#             "temperature": res["main"]["temp"],
#             "humidity": res["main"]["humidity"],
#             "rainfall": res.get("rain", {}).get("1h", 0),
#             "wind_speed": res["wind"]["speed"]
#         }

#     # forecast prophet
#     def forecast(self, days=15):

#         future_temp = self.temp_model.make_future_dataframe(periods=days)
#         future_humidity = self.humidity_model.make_future_dataframe(periods=days)
#         future_rain = self.rain_model.make_future_dataframe(periods=days)

#         forecast_temp = self.temp_model.predict(future_temp)[['ds', 'yhat']].tail(days)
#         forecast_humidity = self.humidity_model.predict(future_humidity)[['ds', 'yhat']].tail(days)
#         forecast_rain = self.rain_model.predict(future_rain)[['ds', 'yhat']].tail(days)

#         forecast = forecast_temp.rename(columns={'yhat': 'temperature'})
#         forecast['humidity'] = forecast_humidity['yhat'].values
#         forecast['rainfall'] = forecast_rain['yhat'].values

#         return forecast

#     # hybrid real + forecast
#     def get_full_weather(self, lat, lon, days=15):

#         # 🔥 1. Real-time weather
#         current = self.get_current_weather(lat, lon)

#         # 🔥 2. Future forecast
#         forecast_df = self.forecast(days)

#         # 🔥 3. Add current as first row
#         today = pd.DataFrame([{
#             "ds": pd.Timestamp.today(),
#             "temperature": current["temperature"],
#             "humidity": current["humidity"],
#             "rainfall": current["rainfall"]
#         }])

#         full_weather = pd.concat([today, forecast_df], ignore_index=True)

#         return full_weather






import joblib
import numpy as np
import pandas as pd
import logging
from pathlib import Path

# loging setup
logging.basicConfig(level=logging.INFO)

# path setup
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models/weather_model.pkl"
ENCODER_PATH = BASE_DIR / "models/weather_encoder.pkl"
FEATURES_PATH = BASE_DIR / "models/weather_features.pkl"

# safe model loading 
try:
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    features = joblib.load(FEATURES_PATH)
    logging.info(" Weather model loaded successfully")

except Exception as e:
    raise RuntimeError(f" Failed to load weather model: {e}")

# input validation
def validate_input(data: dict):
    if not isinstance(data, dict):
        raise ValueError("Input must be a dictionary")

    missing = [f for f in features if f not in data]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    for k, v in data.items():
        if not isinstance(v, (int, float)):
            raise ValueError(f"{k} must be numeric")

# prepare dataframe 
def prepare_df(input_data: dict):
    validate_input(input_data)
    df = pd.DataFrame([input_data])
    return df[features]

# main prediction function
def predict_weather(input_data: dict):

    try:
        logging.info(" Weather prediction started")

        df = prepare_df(input_data)

        # prediction
        proba = model.predict_proba(df)
        pred = np.argmax(proba, axis=1)

        label = encoder.inverse_transform(pred)[0]
        confidence = float(np.max(proba))

        probs = {
            encoder.inverse_transform([i])[0]: float(proba[0][i])
            for i in range(len(proba[0]))
        }

        full_weather = {
            "prediction": label,
            "confidence": confidence,
            "probabilities": probs
        }

        logging.info(f" Prediction done: {label}")

        return {
            "status": "success",
            "data": full_weather
        }

    except Exception as e:
        logging.error(f" Prediction failed: {e}")

        return {
            "status": "error",
            "message": str(e)
        }