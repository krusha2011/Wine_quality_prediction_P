import streamlit as st
import pickle

# Load the trained model
model = pickle.load(open('model.pkl', 'rb'))

st.title("Wine Quality Prediction App")

# Create number inputs for all 11 features
fixed_acidity = st.number_input("Fixed Acidity", min_value=0.0, max_value=20.0, value=7.4)
volatile_acidity = st.number_input("Volatile Acidity", min_value=0.0, max_value=5.0, value=0.7)
citric_acid = st.number_input("Citric Acid", min_value=0.0, max_value=5.0, value=0.0)
residual_sugar = st.number_input("Residual Sugar", min_value=0.0, max_value=20.0, value=1.9)
chlorides = st.number_input("Chlorides", min_value=0.0, max_value=1.0, value=0.076)
free_sulfur_dioxide = st.number_input("Free Sulfur Dioxide", min_value=0, max_value=100, value=11)
total_sulfur_dioxide = st.number_input("Total Sulfur Dioxide", min_value=0, max_value=300, value=34)
density = st.number_input("Density", min_value=0.9, max_value=1.1, value=0.9978)
pH = st.number_input("pH", min_value=0.0, max_value=14.0, value=3.51)
sulphates = st.number_input("Sulphates", min_value=0.0, max_value=2.0, value=0.56)
alcohol = st.number_input("Alcohol", min_value=0.0, max_value=20.0, value=9.4)

# Predict button
if st.button("Predict"):
    features = [
        fixed_acidity,
        volatile_acidity,
        citric_acid,
        residual_sugar,
        chlorides,
        free_sulfur_dioxide,
        total_sulfur_dioxide,
        density,
        pH,
        sulphates,
        alcohol
    ]
    
    result = model.predict([features])
    
    st.write(f"Predicted Wine Quality: {round(result[0], 2)}")