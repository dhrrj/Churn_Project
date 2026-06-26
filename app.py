import pandas as pd
import numpy as np
import joblib
import streamlit as st
from pathlib import Path

MODEL_FILES = {
    "Random Forest": Path("Models/rf_model.pkl"),
    "Logistic Regression": Path("Models/logistic_model.pkl"),
    "XGBoost": Path("Models/xgb_model.pkl"),
}

NUMERIC_FEATURES = ["MonthlyCharges", "TotalCharges", "tenure"]
CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

CATEGORICAL_OPTIONS = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": [0, 1],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}


@st.cache_resource
def load_model(model_name: str):
    model_path = MODEL_FILES.get(model_name)
    if model_path is None or not model_path.exists():
        return None
    return joblib.load(model_path)


def build_input_data():
    st.sidebar.header("Customer Profile")

    tenure = st.sidebar.slider("tenure (months)", min_value=0, max_value=72, value=12)
    monthly_charges = st.sidebar.number_input("MonthlyCharges", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
    total_charges = st.sidebar.number_input("TotalCharges", min_value=0.0, max_value=10000.0, value=2000.0, step=10.0)

    inputs = {
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    for feature in CATEGORICAL_FEATURES:
        options = CATEGORICAL_OPTIONS.get(feature)
        if options is None:
            continue
        inputs[feature] = st.sidebar.selectbox(feature, options)

    return pd.DataFrame([inputs])


def risk_label(probability: float) -> str:
    if probability < 0.3:
        return "Low Risk"
    if probability < 0.6:
        return "Medium Risk"
    return "High Risk"


def main():
    st.set_page_config(page_title="Customer Churn Predictor", layout="wide")
    st.title("Customer Churn Prediction")
    st.write(
        "Use the form in the sidebar to enter customer attributes and get a churn probability prediction."
    )

    available_models = [name for name, p in MODEL_FILES.items() if p.exists()]
    if not available_models:
        st.error(
            "No saved model files were found in the Models folder. Please run training and save one of: rf_model.pkl, logistic_model.pkl, xgb_model.pkl"
        )
        return

    model_choice = st.selectbox("Choose model", available_models)
    model = load_model(model_choice)
    if model is None:
        st.error(f"Could not load model file for {model_choice}.")
        return

    input_df = build_input_data()
    st.subheader("Customer input")
    st.dataframe(input_df.transpose(), use_container_width=True)

    if st.button("Predict churn"):
        probability = float(model.predict_proba(input_df)[:, 1][0])
        prediction = int(model.predict(input_df)[0])
        label = "Yes" if prediction == 1 else "No"
        risk = risk_label(probability)

        st.metric("Churn prediction", label)
        st.metric("Churn probability", f"{probability:.2%}")
        st.metric("Risk level", risk)

        st.write("---")
        st.write("### Prediction details")
        st.write(
            {
                "Predicted churn": label,
                "Churn probability": f"{probability:.4f}",
                "Risk level": risk,
                "Selected model": model_choice,
            }
        )

        st.info(
            "Use the churn probability to decide whether to engage the customer with retention offers."
        )

    st.write("---")
    st.write(
        "If you do not have a saved model file yet, run the training notebook and export one of the models to Models/*.pkl."
    )


if __name__ == "__main__":
    main()
