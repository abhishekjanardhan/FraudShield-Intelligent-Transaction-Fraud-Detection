import streamlit as st
import pickle
import numpy as np

# Load trained model
with open("models/fraud_model.pkl", "rb") as file:
    model = pickle.load(file)

st.title("FraudShield")
st.subheader("Intelligent Transaction Fraud Detection")

st.write("Enter transaction details")

amount = st.number_input("Transaction Amount", min_value=0.0)
time = st.number_input("Transaction Time", min_value=0.0)

if st.button("Predict"):

    # Dummy input (for demonstration)
    sample = np.zeros((1, 30))
    sample[0][0] = time
    sample[0][-1] = amount

    prediction = model.predict(sample)

    if prediction[0] == 1:
        st.error("Fraudulent Transaction Detected")
    else:
        st.success("Legitimate Transaction")