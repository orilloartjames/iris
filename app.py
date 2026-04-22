import streamlit as st
import numpy as np
import joblib

# Page config (modern UI feel)
st.set_page_config(
    page_title="Iris Classifier",
    page_icon="🌸",
    layout="centered"
)

# Load model
model = joblib.load("iris_model.joblib")

classes = ["Setosa", "Versicolor", "Virginica"]

# Title
st.title("🌸 Iris Flower Classification App")
st.caption("Machine Learning model powered by Random Forest 🌳")

st.divider()

# Input section (clean layout using columns)
st.subheader("📏 Enter Measurements")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, step=0.1)
    petal_length = st.number_input("Petal Length (cm)", min_value=0.0, step=0.1)

with col2:
    sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, step=0.1)
    petal_width = st.number_input("Petal Width (cm)", min_value=0.0, step=0.1)

st.divider()

# Predict button centered
predict_btn = st.button("🌼 Predict Iris Species", use_container_width=True)

# Prediction
if predict_btn:
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)[0]
    predicted_class = classes[prediction]

    st.success(f"🌸 Predicted Species: **{predicted_class}**")

    # Optional extra UX info
    st.info("Prediction completed using trained ML model (Random Forest).")
