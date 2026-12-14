import os
import pickle

import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="centered")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "diabetes.csv")
PKL_PATH = os.path.join(BASE_DIR, "pipeline.pkl")

COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]


def train_from_csv():
    df = pd.read_csv(CSV_PATH)
    X, y = df.drop("Outcome", axis=1), df["Outcome"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5)),
        ]
    )
    pipe.fit(X_train, y_train)
    acc = accuracy_score(y_test, pipe.predict(X_test))
    return pipe, acc


@st.cache_resource
def load_pipeline():
    """Pehle pipeline.pkl load karta hai; na chale to diabetes.csv se train kar leta hai."""
    if os.path.exists(PKL_PATH):
        try:
            with open(PKL_PATH, "rb") as f:
                pipe = pickle.load(f)
            pipe.predict(pd.DataFrame([[1, 120, 70, 20, 80, 25.0, 0.5, 30]], columns=COLUMNS))
            return pipe, None, "pipeline.pkl"
        except Exception:
            pass  # version mismatch wagera -> CSV se train
    if not os.path.exists(CSV_PATH):
        return None, None, None
    pipe, acc = train_from_csv()
    return pipe, acc, "diabetes.csv"


pipe, accuracy, source = load_pipeline()
if pipe is None:
    st.error("pipeline.pkl ya diabetes.csv nahi mili. Inhein app.py ke saath same folder mein rakhein.")
    st.stop()

# ---------- UI ----------
st.title("🩺 Diabetes Prediction Dashboard")
st.write("Patient ki details enter karein aur check karein ke diabetes ka risk hai ya nahi.")

with st.sidebar:
    st.header("Model Info")
    st.write("Algorithm: KNN (k=5)")
    st.write(f"Loaded from: {source}")
    if accuracy is not None:
        st.metric("Test Accuracy", f"{accuracy * 100:.1f}%")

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
    values = [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]
    features = pd.DataFrame([values], columns=COLUMNS)

    prediction = pipe.predict(features)[0]
    proba = pipe.predict_proba(features)[0][1]

    st.subheader("Result")
    if prediction == 1:
        st.error("⚠️ Diabetes ka risk hai (Positive)")
    else:
        st.success("✅ Diabetes ka risk nahi hai (Negative)")

    st.progress(float(proba))
    st.caption(f"Diabetes probability: {proba * 100:.1f}%")

st.caption("Note: Ye sirf ek ML model ki prediction hai, medical diagnosis nahi. Doctor se zaroor mashwara karein.")
