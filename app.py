
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
import streamlit as st
import plotly.graph_objects as go

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# -----------------------------------
# LOAD MODEL
# -----------------------------------

@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load(
        "model/preprocessor.pkl"
    )

    model = joblib.load(
        "model/churn_model.pkl"
    )

    return preprocessor, model


preprocessor, model = load_artifacts()

# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 2rem;
}

h1 {
    color: #1e293b;
}

[data-testid="stMetric"] {
    background-color: blue;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}

.stButton>button {
    width: 100%;
    height: 50px;
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    font-weight: bold;
    border: none;
}

.stButton>button:hover {
    background-color: #1d4ed8;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------------
# HEADER
# -----------------------------------

st.title("📊 Customer Churn Prediction")
st.markdown(
    "### Machine Learning Based Customer Retention Analysis"
)

st.write(
    "Enter customer information below to predict "
    "whether the customer is likely to leave the company."
)

st.divider()

# -----------------------------------
# SIDEBAR INPUTS
# -----------------------------------

st.sidebar.title("👤 Customer Information")
st.sidebar.caption("Enter the customer's details")

st.sidebar.subheader("Personal Details")

gender = st.sidebar.selectbox(
    "Gender", ["Male", "Female"]
)

SeniorCitizen = st.sidebar.selectbox(
    "Senior Citizen", [0, 1]
)

Partner = st.sidebar.selectbox(
    "Partner", ["Yes", "No"]
)

Dependents = st.sidebar.selectbox(
    "Dependents", ["Yes", "No"]
)

st.sidebar.subheader("Service Details")

tenure = st.sidebar.slider(
    "Tenure (Months)", 0, 72, 12
)

PhoneService = st.sidebar.selectbox(
    "Phone Service", ["Yes", "No"]
)

MultipleLines = st.sidebar.selectbox(
    "Multiple Lines",
    ["Yes", "No", "No phone service"]
)

InternetService = st.sidebar.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

OnlineSecurity = st.sidebar.selectbox(
    "Online Security",
    ["Yes", "No", "No internet service"]
)

OnlineBackup = st.sidebar.selectbox(
    "Online Backup",
    ["Yes", "No", "No internet service"]
)

DeviceProtection = st.sidebar.selectbox(
    "Device Protection",
    ["Yes", "No", "No internet service"]
)

TechSupport = st.sidebar.selectbox(
    "Tech Support",
    ["Yes", "No", "No internet service"]
)

StreamingTV = st.sidebar.selectbox(
    "Streaming TV",
    ["Yes", "No", "No internet service"]
)

StreamingMovies = st.sidebar.selectbox(
    "Streaming Movies",
    ["Yes", "No", "No internet service"]
)

st.sidebar.subheader("Billing Details")

Contract = st.sidebar.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

PaperlessBilling = st.sidebar.selectbox(
    "Paperless Billing", ["Yes", "No"]
)

PaymentMethod = st.sidebar.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

MonthlyCharges = st.sidebar.number_input(
    "Monthly Charges",
    min_value=0.0,
    value=70.0
)

TotalCharges = st.sidebar.number_input(
    "Total Charges",
    min_value=0.0,
    value=500.0
)

# -----------------------------------
# MAIN DASHBOARD
# -----------------------------------

st.subheader("Customer Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Customer Tenure", f"{tenure} Months")
col2.metric("Monthly Charges", f"₹{MonthlyCharges:.2f}")
col3.metric("Total Charges", f"₹{TotalCharges:.2f}")

st.divider()

# -----------------------------------
# PREDICTION
# -----------------------------------

st.subheader("🔍 Churn Prediction")

if st.button("Predict Customer Churn"):

    input_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }])

    processed_data = preprocessor.transform(input_data)
    classifier = model.named_steps["classifier"]
    # Make prediction
    prediction = classifier.predict(processed_data)[0]
    # Get probability
    probabilities = classifier.predict_proba(processed_data)[0]

    churn_probability = probabilities[
        list(classifier.classes_).index(1)
    ]

    churn_percentage = churn_probability * 100

    st.divider()

    # Prediction result
    result_col1, result_col2 = st.columns(2)

    with result_col1:

        if prediction == 1:

            st.error("⚠️ Customer Likely to Churn")

            st.write(
                "The model predicts that this customer "
                "may discontinue the company's services."
            )

        else:

            st.success("✅ Customer Likely to Stay")

            st.write(
                "The model predicts that this customer "
                "is likely to continue using the services."
            )

    with result_col2:

        st.metric(
            "Churn Probability",
            f"{churn_percentage:.2f}%"
        )

    # Probability chart
    st.subheader("Prediction Probability")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=churn_percentage,
            title={"text": "Churn Probability"},
            number={"suffix": "%"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#2563eb"},
                "steps": [
                    {"range": [0, 50], "color": "#dcfce7"},
                    {"range": [50, 100], "color": "#fee2e2"}
                ]
            }
        )
    )

    fig.update_layout(height=300)

    st.plotly_chart(fig, use_container_width=True)

    # Customer summary
    st.subheader("Customer Details")

    st.dataframe(
        input_data,
        use_container_width=True
    )

st.divider()

st.caption(
    "Customer Churn Prediction System | "
    "Developed using Python, Scikit-learn and Streamlit"
)
