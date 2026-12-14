import pickle
import numpy as np
import streamlit as st

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="centered")

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------- Load model & scaler ----------
@st.cache_resource
def load_artifacts():
    with open(os.path.join(BASE_DIR, "model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(BASE_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    return model, scaler



try:
    model, scaler = load_artifacts()
except FileNotFoundError:
    st.error("model.pkl ya scaler.pkl nahi mili. Dono files app.py ke saath same folder mein rakhein.")
    st.stop()

# ---------- UI ----------
st.title("🩺 Diabetes Prediction Dashboard")
st.write("Patient ki details enter karein aur check karein ke diabetes ka risk hai ya nahi.")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1, step=1)
    glucose = st.number_input("Glucose", min_value=0, max_value=300, value=120)
    blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
    skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)

with col2:
    insulin = st.number_input("Insulin", min_value=0, max_value=900, value=80)
    bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
    age = st.number_input("Age", min_value=1, max_value=120, value=30, step=1)

if st.button("Predict", use_container_width=True):
    features = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                          insulin, bmi, dpf, age]])
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]

    st.subheader("Result")
    if prediction == 1:
        st.error("⚠️ Diabetes ka risk hai (Positive)")
    else:
        st.success("✅ Diabetes ka risk nahi hai (Negative)")

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features_scaled)[0][1]
        st.progress(float(proba))
        st.caption(f"Diabetes probability: {proba * 100:.1f}%")

st.caption("Note: Ye sirf ek ML model ki prediction hai, medical diagnosis nahi. Doctor se zaroor mashwara karein.")
