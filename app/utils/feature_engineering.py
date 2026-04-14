# # Feature engineering
# import pandas as pd
# import numpy as np

# def build_feature_vector(historical_df: pd.DataFrame, forecast_df: pd.DataFrame) -> dict:
#     # historical_df: past 30 days of sensor readings
#     # forecast_df: future weather predictions (from Prophet)

#     # Average temperature (last 7 days)
#     avg_temp = historical_df['temperature'].tail(7).mean()
#     avg_humidity = historical_df['humidity'].tail(7).mean()

#     # Soil moisture trend (slope over last 14 days)
#     soil_moisture_series = historical_df['soil_moisture'].tail(14).values
#     x = np.arange(len(soil_moisture_series))
#     if len(x) > 1:
#         slope = np.polyfit(x, soil_moisture_series, 1)[0]
#     else:
#         slope = 0
#     soil_moisture_trend = slope

#     # Rainfall forecast (total predicted rainfall next 7 days)
#     rainfall_forecast = forecast_df['rainfall'].sum() if 'rainfall' in forecast_df else 0

#     # Latest wind speed and solar radiation
#     wind_speed = historical_df['wind_speed'].iloc[-1]
#     solar_radiation = historical_df['solar_radiation'].iloc[-1]

#     return {
#         "avg_temp": avg_temp,
#         "avg_humidity": avg_humidity,
#         "soil_moisture_trend": soil_moisture_trend,
#         "rainfall_forecast": rainfall_forecast,
#         "wind_speed": wind_speed,
#         "solar_radiation": solar_radiation
#     }




import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

def build_feature_vector(historical_df: pd.DataFrame, forecast_df: pd.DataFrame) -> dict:
    """
    Builds ML-ready feature vector from historical + forecast data
    """

    # validation
    
    if historical_df is None or historical_df.empty:
        raise ValueError("Historical data is empty")

    required_cols = [
        'temperature',
        'humidity',
        'soil_moisture',
        'wind_speed',
        'solar_radiation'
    ]

    for col in required_cols:
        if col not in historical_df.columns:
            raise ValueError(f"Missing column: {col}")

    # data cleaning
    historical_df = historical_df.copy()
    historical_df = historical_df.ffill().fillna(0)

    if forecast_df is not None and not forecast_df.empty:
        forecast_df = forecast_df.copy().fillna(0)
    else:
        forecast_df = pd.DataFrame()

    # average features
    window_7 = min(7, len(historical_df))

    avg_temp = float(historical_df['temperature'].tail(window_7).mean())
    avg_humidity = float(historical_df['humidity'].tail(window_7).mean())

    # Outlier control
    avg_temp = float(np.clip(avg_temp, -10, 50))
    avg_humidity = float(np.clip(avg_humidity, 0, 100))

    # soil moisture trend 
    window_14 = min(14, len(historical_df))
    soil_series = historical_df['soil_moisture'].tail(window_14).values

    if len(soil_series) > 1:
        x = np.arange(len(soil_series))
        slope = np.polyfit(x, soil_series, 1)[0]
    else:
        slope = 0.0

    # Noise control
    slope = float(np.clip(slope, -5, 5))
    soil_moisture_trend = slope

    # rainfall forecast 
    if 'rainfall' in forecast_df.columns:
        rainfall_forecast = float(forecast_df['rainfall'].sum())
    else:
        rainfall_forecast = 0.0

    # Limit extreme forecast
    rainfall_forecast = float(np.clip(rainfall_forecast, 0, 500))

    # latest condition 
    wind_speed = float(historical_df['wind_speed'].iloc[-1])
    solar_radiation = float(historical_df['solar_radiation'].iloc[-1])

    # return features 
    features = {
        "avg_temp": avg_temp,
        "avg_humidity": avg_humidity,
        "soil_moisture_trend": soil_moisture_trend,
        "rainfall_forecast": rainfall_forecast,
        "wind_speed": wind_speed,
        "solar_radiation": solar_radiation
    }

    logger.info(f"Features built: {features}")

    return features