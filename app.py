import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("credit_card_fraud_model.pkl")

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳")

st.title("💳 Credit Card Fraud Detection")
st.write("Enter transaction details to check whether it is normal or fraudulent.")

st.info("Enter the transaction values below. Use the dataset's V1 to V28 and Amount columns.")

# Input fields
time = st.number_input("Time", min_value=0.0, value=0.0)
features = {}

for i in range(1, 29):
    features[f"V{i}"] = st.number_input(f"V{i}", value=0.0, format="%.6f")

features["Amount"] = st.number_input("Amount", min_value=0.0, value=100.0)

if st.button("Check Transaction"):
    input_data = pd.DataFrame(
        [[time] + [features[f"V{i}"] for i in range(1, 29)] + [features["Amount"]]],
        columns=["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    )

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("⚠️ Fraudulent Transaction Detected!")
    else:
        st.success("✅ Normal Transaction")

    st.caption("This is an educational prediction tool, not a guarantee of transaction safety.")