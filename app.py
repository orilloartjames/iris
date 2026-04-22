import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("iris_model.joblib")

# Class labels
classes = ["Setosa", "Versicolor", "Virginica"]

# UI Title
st.title("🌸 Iris Flower Classification App")
st.write("Enter the flower measurements below:")

# Input fields
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0)

# Predict button
if st.button("Predict"):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    
    prediction = model.predict(input_data)[0]
    predicted_class = classes[prediction]

    st.success(f"🌼 Predicted Iris Species: **{predicted_class}**")