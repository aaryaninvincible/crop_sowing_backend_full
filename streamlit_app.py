import streamlit as st
from datetime import date

from app.pipeline import build_base_features, predict_crop, predict_risk, predict_suitability
from app.model_metrics import get_model_metrics, get_overall_metrics


st.set_page_config(page_title="Smart Farming Dashboard", page_icon="🌾", layout="wide")

st.title("Smart Farming Dashboard")
st.write("Enter current conditions to get crop, risk, and suitability predictions.")

# Display Model Metrics in Sidebar
with st.sidebar:
    st.header("📊 Model Performance")
    
    overall_metrics = get_overall_metrics()
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Overall Accuracy", f"{overall_metrics['overall_accuracy']:.1%}")
        st.metric("Overall Precision", f"{overall_metrics['overall_precision']:.1%}")
    
    with col2:
        st.metric("Overall Recall", f"{overall_metrics['overall_recall']:.1%}")
        st.metric("Overall F1 Score", f"{overall_metrics['overall_f1_score']:.1%}")
    
    st.divider()
    
    st.subheader("Individual Model Metrics")
    model_metrics = get_model_metrics()
    
    for model_name, metrics in model_metrics.items():
        with st.expander(f"📈 {model_name.replace('_', ' ').title()}"):
            st.write(f"**Type:** {metrics['model_type']}")
            st.write(f"**Training Samples:** {metrics['training_samples']:,}")
            st.write(f"**Last Trained:** {metrics['last_trained']}")
            st.divider()
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Accuracy", f"{metrics['accuracy']:.1%}")
                st.metric("Recall", f"{metrics['recall']:.1%}")
            with col2:
                st.metric("Precision", f"{metrics['precision']:.1%}")
                st.metric("F1 Score", f"{metrics['f1_score']:.1%}")

with st.form("input_form"):
    col1, col2 = st.columns(2)

    with col1:
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, value=12.0, step=0.5)
        temperature_max = st.number_input("Temperature Max (°C)", min_value=-10.0, max_value=60.0, value=32.0, step=0.5)
        humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=65.0, step=1.0)

    with col2:
        temperature_min = st.number_input("Temperature Min (°C)", min_value=-10.0, max_value=60.0, value=22.0, step=0.5)
        soil_moisture = st.number_input("Soil Moisture (%)", min_value=0.0, max_value=100.0, value=40.0, step=1.0)
        current_date = st.date_input("Current Date", value=date.today())

    submitted = st.form_submit_button("Predict")

if submitted:
    if temperature_min > temperature_max:
        st.error("Temperature Min cannot be greater than Temperature Max.")
    else:
        base_features = build_base_features(
            rainfall=rainfall,
            temperature_max=temperature_max,
            temperature_min=temperature_min,
            humidity=humidity,
            current_date=current_date,
        )

        crop_pred = predict_crop(base_features)
        risk_pred = predict_risk(base_features)
        suit_pred = predict_suitability(base_features)

        st.subheader("Results")
        st.write(f"Recommended Crop: **{crop_pred.prediction}**")
        st.write(f"Suitability: **{suit_pred.prediction}**")
        st.write(f"Risk Level: **{risk_pred.prediction}**")

        st.subheader("Model Confidence Scores")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Crop Confidence", f"{crop_pred.confidence:.1%}")
        with col2:
            st.metric("Suitability Confidence", f"{suit_pred.confidence:.1%}")
        with col3:
            st.metric("Risk Confidence", f"{risk_pred.confidence:.1%}")
        
        # Display model accuracies
        st.divider()
        st.subheader("🎯 Model Accuracies Used")
        model_metrics = get_model_metrics()
        col1, col2, col3 = st.columns(3)
        
        with col1:
            crop_metrics = model_metrics.get("crop_model", {})
            st.info(f"**Crop Model Accuracy:** {crop_metrics.get('accuracy', 0):.1%}")
        
        with col2:
            risk_metrics = model_metrics.get("risk_model", {})
            st.info(f"**Risk Model Accuracy:** {risk_metrics.get('accuracy', 0):.1%}")
        
        with col3:
            suit_metrics = model_metrics.get("suitability_model", {})
            st.info(f"**Suitability Model Accuracy:** {suit_metrics.get('accuracy', 0):.1%}")

        st.subheader("Top 3 Crops")
        for item in crop_pred.top3:
            st.write(f"{item['crop']}: {item['score']:.2%}")

        st.subheader("Risk Probabilities")
        st.json(risk_pred.probabilities)

        st.subheader("Suitability Probabilities")
        st.json(suit_pred.probabilities)
