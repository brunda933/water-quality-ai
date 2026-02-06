
import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Load files
model = joblib.load('water_model.pkl')
scaler = joblib.load('scaler.pkl')
features = joblib.load('features.pkl')

st.set_page_config(page_title="Water Quality AI")

st.title("💧 AI Water Quality Assessment")

st.write("Enter Water Sensor Values:")

inputs = []

for f in features:
    val = st.number_input(f, min_value=0.0, format="%.3f")
    inputs.append(val)

# Convert
input_data = np.array(inputs).reshape(1, -1)

# Scale input
scaled_data = scaler.transform(input_data)

if st.button("Check Water Quality"):

    pred = model.predict(scaled_data)[0]
    prob = model.predict_proba(scaled_data)[0][1]

    health = round(prob * 100, 2)

    st.subheader("Result")

    if pred == 1:
        st.success("✅ Water is SAFE")
    else:
        st.error("❌ Water is UNSAFE")

    st.metric("Health Score", str(health) + " %")

    df = pd.DataFrame(input_data, columns=features)

    st.line_chart(df.T)
