import streamlit as st
import pickle
import numpy as np

# -----------------------------
# Load model and scaler
# -----------------------------
with open("rf_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.title("🩺 Diabetes Prediction App")
st.write("Enter patient details to predict the likelihood of diabetes.")

# -----------------------------
# User inputs
# -----------------------------
Pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
Glucose = st.number_input("Glucose", min_value=0, max_value=300, value=120)
BloodPressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
SkinThickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
Insulin = st.number_input("Insulin", min_value=0, max_value=900, value=79)
BMI = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
DiabetesPedigreeFunction = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
Age = st.number_input("Age", min_value=1, max_value=120, value=33)

# Collect input as array
input_data = np.array([[Pregnancies, Glucose, BloodPressure, SkinThickness, 
                        Insulin, BMI, DiabetesPedigreeFunction, Age]])

# Scale input
input_data_scaled = scaler.transform(input_data)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict"):
    prediction = model.predict(input_data_scaled)[0]
    prob = model.predict_proba(input_data_scaled)[0][1] * 100  # convert to percentage

    if prediction == 1:
        st.error(f"⚠️ The model predicts this patient is **likely diabetic**. (Readmission Probability: {prob:.2f}%)")
    else:
        st.success(f"✅ The model predicts this patient is **not diabetic**. (Readmission Probability: {prob:.2f}%)")

