import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Credit Card Fraud Detection")

st.title("💳 Credit Card Fraud Detection System")

model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")

st.write("Enter transaction details:")

time = st.number_input("⏱ Transaction Time", min_value=0.0)
amount = st.number_input("💰 Transaction Amount", min_value=0.0)

tx_count = st.slider("🔁 Transactions in Last Hour", 0, 50, 1)

international = st.selectbox(
    "🌍 International Transaction?",
    ["No", "Yes"]
)

online = st.selectbox(
    "💻 Online Transaction?",
    ["No", "Yes"]
)

risk = st.selectbox(
    "⚠️ Risk Level",
    ["Low", "Medium", "High"]
)

# Convert categorical to numeric
is_international = 1 if international == "Yes" else 0
is_online = 1 if online == "Yes" else 0

risk_mapping = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

risk_level = risk_mapping[risk]

if st.button("Check Transaction"):

    input_data = np.array([[
        time,
        amount,
        tx_count,
        is_international,
        is_online,
        risk_level
    ]])

    # 🔥 SCALE INPUT (IMPORTANT)
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("🚨 Fraudulent Transaction Detected!")
    else:
        st.success("✅ Legitimate Transaction")
