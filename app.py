import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("data.csv")

# Features & Target
X = df[['Population', 'Hospitals', 'MRI_Centers', 'Avg_Income', 'Disease_Index']]
y = df['Demand_Score']

# Train model
model = LinearRegression()
model.fit(X, y)

# UI
st.title("🏥 MRI Demand Prediction System")

st.markdown("Predict which areas need more MRI machines based on healthcare and population data.")

st.markdown("---")

# Inputs
population = st.number_input("Population", value=1000000)
hospitals = st.number_input("Number of Hospitals", value=50)
mri_centers = st.number_input("Number of MRI Centers", value=10)
income = st.number_input("Average Income", value=20000)
disease_index = st.slider("Disease Index (0 to 1)", 0.0, 1.0, 0.5)

# Predict
if st.button("Predict Demand"):
    input_data = [[population, hospitals, mri_centers, income, disease_index]]
    prediction = model.predict(input_data)

    st.subheader(f"📊 Predicted Demand Score: {prediction[0]:.2f}")

    # Insight
    if prediction[0] > 100000:
        st.error("⚠️ High Demand Area — More MRI centers needed")
    else:
        st.success("✅ MRI availability is adequate")

st.markdown("---")
st.caption("Built by Preshita Sawant 🚀")