
import streamlit as st
import numpy as np
import pandas as pd
import torch
from model import HeartModel
from data_cleaning import load_and_clean

st.set_page_config(page_title="Heart Disease Predictor",
                   page_icon="",layout="wide")

@st.cache_resource
def load_model():
    mean  = np.load('scaler_mean.npy')
    std   = np.load('scaler_std.npy')
    model = HeartModel(input_dim=13)
    model.load_state_dict(torch.load('heart_model.pth', map_location='cpu'))
    model.eval()
    return model, mean, std

model, mean, std = load_model()


st.sidebar.title(" Heart Disease App")
page = st.sidebar.radio("Navigate", ["Home", " Predict", " Dashboard"])

if page == "Home":
    st.title("Heart Disease Prediction")
    st.markdown("""
    ### Built with PyTorch + NumPy + Pandas
    - **Model:** Deep Neural Network (PyTorch)
    - **No sklearn** – all metrics implemented from scratch
    - **Dataset:** Cleveland Heart Disease (UCI)
    """)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Framework", "PyTorch")
    col2.metric("Input Features", "13")
    col3.metric("Target Accuracy", "~91%+")
#  PREDICT 
elif page == " Predict":
    st.title(" Predict Heart Disease")

    col1, col2, col3 = st.columns(3)
    with col1:
        age      = st.slider("Age", 20, 80, 50)
        sex      = st.selectbox("Sex", [0,1], format_func=lambda x: "Female" if x==0 else "Male")
        cp       = st.selectbox("Chest Pain Type (0–3)", [0,1,2,3])
        trestbps = st.slider("Resting BP", 80, 200, 120)
        chol     = st.slider("Cholesterol", 100, 600, 240)
    with col2:
        fbs      = st.selectbox("Fasting Blood Sugar > 120", [0,1], format_func=lambda x: "No" if x==0 else "Yes")
        restecg  = st.selectbox("Resting ECG (0–2)", [0,1,2])
        thalach  = st.slider("Max Heart Rate", 60, 220, 150)
        exang    = st.selectbox("Exercise Angina", [0,1], format_func=lambda x: "No" if x==0 else "Yes")
    with col3:
        oldpeak  = st.slider("ST Depression", 0.0, 6.0, 1.0, 0.1)
        slope    = st.selectbox("Slope (0–2)", [0,1,2])
        ca       = st.selectbox("Major Vessels (0–3)", [0,1,2,3])
        thal     = st.selectbox("Thalassemia (0–3)", [0,1,2,3])

    if st.button(" Predict", use_container_width=True):
        raw = np.array([[age, sex, cp, trestbps, chol,
                         fbs, restecg, thalach, exang,
                         oldpeak, slope, ca, thal]], dtype=np.float32)
        scaled = (raw - mean) / (std + 1e-8)
        tensor = torch.tensor(scaled, dtype=torch.float32)

        with torch.no_grad():
            prob = model(tensor).item()

        st.markdown("---")
        if prob >= 0.5:
            st.error(f" High Risk of Heart Disease — {prob:.1%} probability")
        else:
            st.success(f" Low Risk of Heart Disease — {prob:.1%} probability")

        # Progress bar as gauge
        st.markdown(f"### Risk Score: {prob:.1%}")
        st.progress(prob)

        # Risk breakdown
        risk_level = " High" if prob > 0.7 else " Medium" if prob > 0.4 else " Low"
        st.info(f"**Risk Level:** {risk_level}")

# DASHBOARD 
elif page == " Dashboard":
    st.title(" Dataset Dashboard")

    @st.cache_data
    def get_data():
        return load_and_clean('heart.csv')

    df = get_data()
    st.write(f"Shape: **{df.shape[0]} rows × {df.shape[1]} cols**") 
    st.dataframe(df.head(20), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Target Distribution")
        counts = df['target'].value_counts()
        st.bar_chart(counts.rename({0:'No Disease', 1:'Disease'}))
    with col2:
        st.subheader("Feature Averages by Target")
        st.dataframe(df.groupby('target').mean().T, use_container_width=True)

    st.subheader("Correlation Matrix")
    st.dataframe(df.corr().style.background_gradient(cmap='RdYlGn'), use_container_width=True)