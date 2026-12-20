import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
import streamlit as st

st.set_page_config(page_title="Diabetes Prediction System", layout="wide")

st.title("Diabetes Prediction System")
st.write(
    "This web application predicts whether a patient has diabetes using a"
    " K-Nearest Neighbors (KNN) machine learning model."
)

try:
    df = pd.read_csv("diabetes.csv")
except FileNotFoundError:
    st.error(
        "Error: 'diabetes.csv' not found! Please place 'diabetes.csv' in the"
        " same folder as app.py."
    )
    st.stop()

st.header("1. Dataset Overview")
col1, col2 = st.columns(2)
with col1:
    st.write("**First 10 Rows of the Dataset:**")
    st.dataframe(df.head(10))
with col2:
    st.write("**Statistical Summary:**")
    st.dataframe(df.describe())

st.header("2. Data Visualization")
viz_col1, viz_col2 = st.columns(2)

with viz_col1:
    st.subheader("Outcome Distribution (0 = No Diabetes, 1 = Diabetes)")
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x="Outcome", palette="Set2", ax=ax1)
    ax1.set_xlabel("Outcome")
    ax1.set_ylabel("Number of Patients")
    st.pyplot(fig1)

with viz_col2:
    st.subheader("Glucose vs. BMI by Outcome")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    if "Glucose" in df.columns and "BMI" in df.columns:
        sns.scatterplot(
            data=df, x="Glucose", y="BMI", hue="Outcome", palette="coolwarm", ax=ax2
        )
        st.pyplot(fig2)
    else:
        st.info("Glucose or BMI column not found for scatter plot.")

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

feature_names = list(X.columns)

encoders = {}
for col in X.columns:
    if X[col].dtype == "object":
        enc = LabelEncoder()
        X[col] = enc.fit_transform(X[col].astype("str"))
        encoders[col] = enc

imputer = SimpleImputer(strategy="mean")
X = imputer.fit_transform(X)

sc = StandardScaler()
X = sc.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

st.header("3. Model Performance (KNN)")
metric_col1, metric_col2 = st.columns(2)

with metric_col1:
    st.metric(label="Model Accuracy", value=f"{accuracy * 100:.2f}%")
    st.text("Classification Report:")
    st.text(classification_report(y_test, y_pred))

with metric_col2:
    st.write("**Confusion Matrix:**")
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax_cm)
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    st.pyplot(fig_cm)

st.header("4. Predict Diabetes for a New Patient")
st.write("Enter the patient's medical details below:")

with st.form("prediction_form"):
    input_cols = st.columns(2)
    user_inputs = []

    for i, col_name in enumerate(feature_names):
        with input_cols[i % 2]:
            default_val = float(df[col_name].mean())
            val = st.number_input(
                label=f"{col_name}", value=round(default_val, 2), step=0.1
            )
            user_inputs.append(val)

    submitted = st.form_submit_button("Predict Result")

if submitted:
    input_df = pd.DataFrame([user_inputs], columns=feature_names)

    input_imputed = imputer.transform(input_df)
    input_scaled = sc.transform(input_imputed)

    prediction = model.predict(input_scaled)[0]

    st.subheader("Prediction Result:")
    if prediction == 1:
        st.error(
            "**Positive (Outcome = 1):** The model predicts that the patient"
            " **has diabetes**."
        )
    else:
        st.success(
            "**Negative (Outcome = 0):** The model predicts that the patient"
            " **does NOT have diabetes**."
        )

st.caption("This is for informational purposes only. For medical advice or diagnosis, consult a professional. AI responses may include mistakes.")
