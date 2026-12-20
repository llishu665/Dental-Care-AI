import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title="DentalCare AI Prediction", layout="wide")

st.title("🦷 DentalCare AI Prediction")
st.write("This web application predicts dental symptom patterns using a K-Nearest Neighbors (KNN) machine learning model.")

# Dataset load karein
df = pd.read_csv("dental_symptoms_dataset.csv")

X = df.drop("Pattern", axis=1)
y = df["Pattern"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=3))
])
model.fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test)) * 100

# Model Performance Section
st.subheader("📊 Model Performance")
st.metric(label="KNN Model Accuracy", value=f"{accuracy:.2f}%")
st.write("**Algorithm:** K-Nearest Neighbors (KNN) | **Training Split:** 80% | **Testing Split:** 20%")

st.divider()

# User Input Section
st.subheader("📝 Enter Patient Information")
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Patient Age", min_value=5, max_value=90, value=25)
    pain = st.selectbox("Tooth Pain? (0 = No, 1 = Yes)", [0, 1])
    gum = st.selectbox("Gum Bleeding? (0 = No, 1 = Yes)", [0, 1])
    sensitivity = st.selectbox("Tooth Sensitivity? (0 = No, 1 = Yes)", [0, 1])

with col2:
    swelling = st.selectbox("Swelling? (0 = No, 1 = Yes)", [0, 1])
    cavity = st.selectbox("Previous Cavity? (0 = No, 1 = Yes)", [0, 1])
    hygiene = st.selectbox("Oral Hygiene (0 = Good, 1 = Average, 2 = Poor)", [0, 1, 2])

if st.button("Predict Dental Pattern", type="primary"):
    input_df = pd.DataFrame([{
        "Age": age,
        "Tooth_Pain": pain,
        "Gum_Bleeding": gum,
        "Sensitivity": sensitivity,
        "Swelling": swelling,
        "Cavity_History": cavity,
        "Oral_Hygiene": hygiene
    }])
    prediction = model.predict(input_df)[0]
    st.subheader("🎯 Prediction Result")
    st.success(f"**Predicted Pattern:** {prediction}")
    st.caption("Disclaimer: This is an educational project only and not a medical diagnosis.")

st.divider()

# Dataset & Chart Section
st.subheader("📂 Dental Symptoms Dataset")
st.write(f"**Total Records:** {len(df)}")
st.dataframe(df, use_container_width=True)

csv_data = df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Dental Dataset",
    data=csv_data,
    file_name="dental_symptoms_dataset.csv",
    mime="text/csv"
)
