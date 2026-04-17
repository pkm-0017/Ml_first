import streamlit as st
import pandas as pd
import joblib

model = joblib.load('KNN_heart.pkl')
scaler = joblib.load('scaler.pkl')
expected_columns = joblib.load("columns.pkl")

st.title("Heart Disease Prediction")
st.markdown("Enter the following details to predict the likelihood of heart disease:")

age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("SEX", ['Male', 'Female'])
chest_pain_type = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
resting_bp = st.number_input("Resting Blood Pressure", 80, 200, 120)
cholestrol = st.number_input("Cholesterol", 100, 600, 200)
fasting_blood_sugar = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["True", "False"])
resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
max_heart_rate = st.number_input("Max Heart Rate", 60, 220, 150)
exercise_induced_angina = st.selectbox("Exercise Induced Angina", ["Yes", "No"])
oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
slope = st.selectbox("Slope", ["Up", "Flat", "Down"])
ca = st.number_input("Number of Major Vessels", 0, 4, 0)
thal = st.selectbox("Thalassemia", ["Normal", "Fixed Defect", "Reversible Defect"])

if st.button("Predict"):
    raw_input = {
        "age": age,
        "sex": sex,
        "chest_pain_type": chest_pain_type,
        "resting_bp": resting_bp,
        "cholestrol": cholestrol,
        "fasting_blood_sugar": fasting_blood_sugar,
        "resting_ecg": resting_ecg,
        "max_heart_rate": max_heart_rate,
        "exercise_induced_angina": exercise_induced_angina,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }

    input_df = pd.DataFrame([raw_input])

    # Add missing columns
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    input_df_scaled = scaler.transform(input_df)

    prediction = model.predict(input_df_scaled)[0]

    if prediction == 1:
        st.error("Likely to have heart disease. Consult a doctor.")
    else:
        st.success("Unlikely to have heart disease. Still consult a doctor for safety.")