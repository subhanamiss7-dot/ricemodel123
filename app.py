!pip install streamlit
import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Rice Prediction System", page_icon="🌾")

st.title("🌾 Rice Prediction System")
st.write("Binary Classification: **Basmati vs Non-Basmati**")

# Load trained pipeline
model = joblib.load("rice_model.pkl")

area = st.number_input("Area", min_value=7000, max_value=15000, value=13000)
perimeter = st.number_input("Perimeter", min_value=350, max_value=520, value=480)
major = st.number_input("Major Axis Length", min_value=100, max_value=155, value=140)
minor = st.number_input("Minor Axis Length", min_value=70, max_value=110, value=80)
ecc = st.slider("Eccentricity", 0.6, 0.95, 0.9)
roundness = st.slider("Roundness", 0.45, 0.9, 0.5)

if st.button("Predict"):
    sample = np.array([[area, perimeter, major, minor, ecc, roundness]])
    prediction = model.predict(sample)

    if prediction[0] == 1:
        st.success("✅ **Basmati Rice**")
    else:
        st.warning("❌ **Non-Basmati Rice**")
