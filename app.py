# app.py

import streamlit as st
import pandas as pd
import joblib


# 1. Load the saved trained model
# @st.cache_resource helps load the model once and keep it in memory
@st.cache_resource
def load_model():
    return joblib.load('model/house_price_model.pkl')


model = load_model()

# 2. Build the Web GUI
st.title("🏡 House Price Prediction App")
st.write("Enter the house details below to get an estimated price.")

# create a form for user input
with st.form("prediction_form"):
    st.header("House Features")

    col1, col2 = st.columns(2)

    with col1:
        # Numeric inputs
        overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 5)
        gr_liv_area = st.number_input("Living Area (sq ft)", min_value=300, max_value=10000, value=1500)
        year_built = st.number_input("Year Built", min_value=1800, max_value=2025, value=2000)

    with col2:
        garage_cars = st.selectbox("Garage Car Capacity", [0, 1, 2, 3, 4])
        full_bath = st.selectbox("Full Bathrooms", [1, 2, 3, 4])

        # Categorical Input: Neighborhood
        # (Ideally, we fetch these from the dataset, but hardcoding common ones for simplicity here)
        # Note: The model handles unknown neighborhoods gracefully due to 'handle_unknown=ignore'
        neighborhood = st.selectbox("Neighborhood", [
            'CollgCr', 'Veenker', 'Crawfor', 'NoRidge', 'Mitchel', 'Somerst',
            'NWAmes', 'OldTown', 'BrkSide', 'Sawyer', 'NridgHt', 'NAmes',
            'SawyerW', 'IDOTRR', 'MeadowV', 'Edwards', 'Timber', 'Gilbert',
            'StoneBr', 'ClearCr', 'NPkVill', 'Blmngtn', 'BrDale', 'SWISU'
        ])

    submit_button = st.form_submit_button("Predict Price")

# 3. Send input to model & Display
if submit_button:
    # Create a dictionary of inputs matching the column names used in training exactly
    input_data = {
        'OverallQual': [overall_qual],
        'GrLivArea': [gr_liv_area],
        'GarageCars': [garage_cars],
        'FullBath': [full_bath],
        'YearBuilt': [year_built],
        'Neighborhood': [neighborhood]
    }

    # Convert to DataFrame
    input_df = pd.DataFrame(input_data)

    # Predict
    try:
        prediction = model.predict(input_df)[0]
        st.success(f"Estimated Sale Price: ${prediction:,.2f}")
    except Exception as e:
        st.error(f"Error during prediction: {e}")