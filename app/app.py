import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

# --- Page Config (must be first Streamlit command) ---
st.set_page_config(page_title="PredictDiabetes 🩺", page_icon="🩺", layout="centered")

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "final_model.pkl"
METRICS_PATH = BASE_DIR.parent / "results" / "metrics.json"


# --- Load Model ---
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# --- Load Metrics ---
def load_metrics():
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r") as f:
            return json.load(f)
    return []

metrics = load_metrics()

# --- UI ---
st.title("🩺 PredictDiabetes")
st.markdown("### *Early Detection of Diabetes Risk with Machine Learning*")
st.write("Fill in your health details in the sidebar to check your diabetes risk.")

# Sidebar Inputs
st.sidebar.header("📋 Input Features")

gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"])
age = st.sidebar.slider("Age", 1, 100, 30)
hypertension = st.sidebar.selectbox("Hypertension", ["No", "Yes"])
heart_disease = st.sidebar.selectbox("Heart Disease", ["No", "Yes"])
smoking_history = st.sidebar.selectbox(
    "Smoking History",
    ["never", "current", "former", "ever", "not current", "No Info"]
)
bmi = st.sidebar.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
hba1c = st.sidebar.number_input("HbA1c Level", min_value=3.0, max_value=15.0, value=5.5, step=0.1)
glucose = st.sidebar.number_input("Blood Glucose Level", min_value=50, max_value=300, value=120, step=1)

# --- Prediction ---
if st.sidebar.button("🔍 Predict"):
    input_data = pd.DataFrame([{
        "gender": gender,
        "age": age,
        "hypertension": 1 if hypertension == "Yes" else 0,
        "heart_disease": 1 if heart_disease == "Yes" else 0,
        "smoking_history": smoking_history,
        "bmi": bmi,
        "HbA1c_level": hba1c,
        "blood_glucose_level": glucose
    }])

    pred_class = model.predict(input_data)[0]
    pred_prob = model.predict_proba(input_data)[0][1] * 100

    st.subheader("🧾 Prediction Result")
    if pred_class == 1:
        st.error(f"🚨 High Risk of Diabetes (Confidence: {pred_prob:.2f}%)")
    else:
        st.success(f"✅ Low Risk of Diabetes (Confidence: {100 - pred_prob:.2f}%)")

# --- Metrics Section ---
st.markdown("---")
st.subheader("📊 Model Performance")

if metrics:
    df_metrics = pd.DataFrame(metrics)
    st.dataframe(df_metrics.style.highlight_max(axis=0, color="lightgreen"))
    best_model = max(metrics, key=lambda x: x["AUC"])
    st.info(f"🏆 Best Model: **{best_model['Model']}** with AUC = {best_model['AUC']:.3f}")
else:
    st.write("No metrics available.")
