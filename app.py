# app.py
import streamlit as st
import pandas as pd
from pycaret.classification import load_model, predict_model
from Patients import Patient

# Load the trained model
try:
    model = load_model('best_classification_model')
except Exception as e:
    st.error(f"Error loading model 'best_classification_model': {e}")
    st.stop()

st.title("💓 Heart Disease Risk Predictor")
st.header("📝 Patient Information")

# Required Inputs Only
age = st.slider("Age", 1, 120, 40)
sex = st.radio("Sex", ["Female", "Male"], index=1)
cp = st.selectbox("Chest Pain Type", [
    "Typical angina (0)", 
    "Atypical angina (1)", 
    "Non-anginal (2)", 
    "Asymptomatic (3)"], index=0)
trestbps = st.slider("Resting Blood Pressure (mm Hg)", 80, 250, 120)
chol = st.slider("Cholesterol (mg/dL)", 100, 600, 200)
fbs = st.radio("Fasting Blood Sugar >120 mg/dl?", ["No", "Yes"], index=0)
restecg = st.selectbox("Resting ECG", [
    "Normal (0)", 
    "Left ventricular hypertrophy (1)", 
    "ST-T abnormality (2)"], index=0)
thalach = st.slider("Max Heart Rate Achieved", 60, 250, 150)
exang = st.radio("Exercise-Induced Angina", ["No", "Yes"], index=0)
oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 10.0, 1.0, 0.1)
slope = st.selectbox("Slope of Peak Exercise ST", [
    "Upsloping (0)", 
    "Flat (1)", 
    "Downsloping (2)"], index=1)
ca = st.selectbox("Major Vessels colored by Fluoroscopy", [0, 1, 2, 3, 4], index=0)
thal = st.selectbox("Thalassemia", [
    "Normal (0)", 
    "Fixed defect (1)", 
    "Reversible defect (2)"], index=0)

# Value Conversion
sex_val = 0 if sex == "Female" else 1
fbs_val = 1 if fbs == "Yes" else 0
exang_val = 1 if exang == "Yes" else 0
cp_val = int(cp.split("(")[1][0])
restecg_val = int(restecg.split("(")[1][0])
slope_val = int(slope.split("(")[1][0])
thal_val = int(thal.split("(")[1][0])

# Predict
if st.button("Predict Risk"):
    try:
        patient_data = Patient(
            age, sex_val, cp_val, trestbps, chol, fbs_val,
            restecg_val, thalach, exang_val, oldpeak,
            slope_val, ca, thal_val
        )

        input_df = patient_data.to_dataframe()
        predictions = predict_model(estimator=model, data=input_df)

        probability = predictions['prediction_score'].iloc[0]
        threshold = 0.4
        risk_label = 1 if probability >= threshold else 0

        st.subheader("🔖 Prediction Result:")
        if risk_label == 1:
            st.error("⚠️ High Risk of Heart Disease Detected.")
            st.write(f"Confidence Score: {probability:.2%}")
        else:
            st.success("✅ Low Risk of Heart Disease Detected.")
            st.write(f"Confidence Score: {(1 - probability):.2%}")

        st.caption("⚠️ This prediction uses a 0.4 threshold for higher sensitivity. Always consult a medical professional.")
        
    except Exception as e:
        st.error(f"Prediction error: {e}")
