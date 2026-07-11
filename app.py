import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load the scaler and models
try:
    with open('diabetes_scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)
    with open('diabetes_logistic_regression_model.pkl', 'rb') as file:
        model_lr = pickle.load(file)
    with open('diabetes_decision_tree_model.pkl', 'rb') as file:
        model_dt = pickle.load(file)
    with open('diabetes_prediction_model.pkl', 'rb') as file: # This is the Random Forest model
        model_rf = pickle.load(file)
except FileNotFoundError:
    st.error("Model files not found. Please ensure 'diabetes_scaler.pkl', 'diabetes_logistic_regression_model.pkl', 'diabetes_decision_tree_model.pkl', and 'diabetes_prediction_model.pkl' are in the same directory as app.py.")
    st.stop()


st.set_page_config(page_title="Diabetes Prediction App", layout="centered")
st.title("🧑🏻‍⚕️Diabetes 🩺Prediction App")
st.markdown("### Naye patient ki tafseelat darj karein diabetes ki prediction ke liye")

# Input fields for patient data
st.subheader("Patient Data Input")
pregnancies = st.slider("Number of Pregnancies", 0, 17, 2)
glucose = st.slider("Glucose Level", 0, 200, 110)
blood_pressure = st.slider("Blood Pressure", 0, 122, 70)
skin_thickness = st.slider("Skin Thickness", 0, 99, 30)
insulin = st.slider("Insulin Level", 0, 846, 0)
bmi = st.slider("BMI (Body Mass Index)", 0.0, 67.1, 30.0, step=0.1)
dpf = st.slider("Diabetes Pedigree Function", 0.078, 2.42, 0.5, step=0.001)
age = st.slider("Age", 21, 81, 35)

# Create a DataFrame from input
input_data = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]],
                          columns=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'])

# Scale the input data
scaled_input = scaler.transform(input_data)

# Make predictions
prediction_lr = model_lr.predict(scaled_input)
prediction_dt = model_dt.predict(scaled_input)
prediction_rf = model_rf.predict(scaled_input)

st.subheader("Prediction Results:")

def display_prediction(model_name, prediction):
    if prediction[0] == 1:
        st.error(f"**{model_name} Model Prediction:** 🤒Patient ko Diabetes hai (🚨Positive).")
    else:
        st.success(f"**{model_name} Model Prediction:** 🟢Patient ko Diabetes nahi hai🥳 (Negative).")

display_prediction("👪patient ki Report🏥", prediction_lr)

st.write("--- Jaruri baat: ---")
st.markdown("**Note:** Yeh sirf ek machine learning model ki prediction hai aur kisi bhi surat mein medical advice ki jagah nahi le sakti. Sahi (diagnosis) aur ilaaj ke liye hamesha doctor se ruju karein.")
st.markdown("**Disclaimer:** Yeh app sirf educational aur research purposes ke liye hai. Iska istemal karte waqt apni zimmedari khud uthayein.")
st.markdown("**Thank you:**.")