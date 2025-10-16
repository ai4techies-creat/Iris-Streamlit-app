# app.py

import streamlit as st
import numpy as np
import pickle

# Load trained model
with open("iris_model.pkl", "rb") as f:
    model = pickle.load(f)

# App title
st.title("🌸 Iris Flower Species Predictor")

st.write("Enter the flower measurements below to predict the species:")

# Input sliders
sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.1)
sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.5)
petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 1.4)
petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 0.2)

# Predict button
if st.button("Predict"):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)[0]

    # Map prediction to species name
    species = ["Setosa", "Versicolor", "Virginica"]
    result = species[prediction]

    st.success(f"🌼 Predicted Species: {result}")
