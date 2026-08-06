import streamlit as st
import numpy as np
import pandas as pd
import joblib

kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Customer Segmentation App")
st.write("Enter customer details to predict their segment.")

age = st.number_input("Age", min_value=18, max_value=100, value=35)
income = st.number_input(" Income ", min_value=0, max_value=200000, value=50000)
Total_Spending = st.number_input("Total Spending(sum of purchases)", min_value=0, max_value=5000, value=1000)
num_web_purchases = st.number_input("Number of purchases", min_value= 0, max_value=100, value=10)
num_store_purchases = st.number_input("Number of store purchases", min_value=0, max_value=100, value=10)
num_web_visits = st.number_input("Number of web visits per month", min_value=0, max_value=50, value=3)
recency = st.number_input("Recency (days since last purchases)", min_value=0, max_value=365, value=30)


input_data = pd.DataFrame({
    "Age": [age],
    "Income": [income],
    "Total_Spending": [Total_Spending],
    "NumWebPurchases": [num_web_purchases],
    "NumStorePurchases": [num_store_purchases],
    "NumWebVisitsMonth": [num_web_visits],
    "Response": [1]
})

input_scaled = scaler.transform(input_data)

if st.button("Predict Segment"):

    cluster = kmeans.predict(input_scaled)[0]

    st.success(f"Predicts customer segment: cluser {cluster}")
