"""
Streamlit app for Customer Churn prediction.
Loads the artifacts saved by train_model.py (churn_model.pkl, encoders.pkl,
feature_columns.pkl) and builds an input form automatically from them, so it
doesn't matter exactly which categories are in your dataset.
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")

@st.cache_resource
def load_artifacts():
    model = joblib.load("churn_model.pkl")
    encoders = joblib.load("encoders.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, encoders, feature_columns

model, encoders, feature_columns = load_artifacts()

st.title("📉 Customer Churn Predictor")
st.write("Fill in the customer details below to predict churn risk.")

user_input = {}

with st.form("churn_form"):
    for col in feature_columns:
        if col in encoders:
            # categorical column -> dropdown of the original text labels
            options = list(encoders[col].classes_)
            user_input[col] = st.selectbox(col, options)
        else:
            # numeric column -> number input
            user_input[col] = st.number_input(col, value=0.0, step=1.0)

    submitted = st.form_submit_button("Predict Churn")

if submitted:
    row = {}
    for col in feature_columns:
        if col in encoders:
            row[col] = encoders[col].transform([user_input[col]])[0]
        else:
            row[col] = user_input[col]

    input_df = pd.DataFrame([row], columns=feature_columns)

    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]

    churn_prob = proba[1] if len(proba) > 1 else proba[0]

    st.subheader("Result")
    if pred == 1:
        st.error(f"⚠️ Likely to churn — probability: {churn_prob:.1%}")
    else:
        st.success(f"✅ Likely to stay — churn probability: {churn_prob:.1%}")

    st.progress(min(max(churn_prob, 0.0), 1.0))