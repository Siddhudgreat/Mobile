import streamlit as st
import pandas as pd
import pickle

# Load saved model & encoders
model = pickle.load(open("mobile_model.pkl", "rb"))
enc = pickle.load(open("encoders.pkl", "rb"))

le_brand = enc["brand"]
le_processor = enc["processor"]

st.title("📱 Mobile Price Prediction App (Linear Regression)")
st.write("Fill the details below to estimate the mobile phone price:")

# Input Fields
brand = st.selectbox("Brand", le_brand.classes_)
processor = st.selectbox("Processor", le_processor.classes_)
ram = st.selectbox("RAM (GB)", [2, 4, 6, 8, 12])
storage = st.selectbox("Storage (GB)", [32, 64, 128, 256])
camera = st.selectbox("Camera (MP)", [8, 12, 16, 32, 48, 64, 108])
battery = st.selectbox("Battery (mAh)", [3000, 4000, 4500, 5000, 6000])
screen = st.selectbox("Screen Size (inches)", [5.5, 6.0, 6.2, 6.5, 6.7])

# Prepare input data
input_df = pd.DataFrame({
    "Brand": [le_brand.transform([brand])[0]],
    "Processor": [le_processor.transform([processor])[0]],
    "RAM": [ram],
    "Storage": [storage],
    "CameraMP": [camera],
    "Battery": [battery],
    "ScreenSize": [screen]
})

if st.button("Predict Price"):
    pred_price = model.predict(input_df)[0]
    st.success(f"📱 Estimated Mobile Price: ₹ {int(pred_price)}")
