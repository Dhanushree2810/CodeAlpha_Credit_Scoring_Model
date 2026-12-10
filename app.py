
import streamlit as st
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

# Page configuration
st.set_page_config(
    page_title="Credit Risk Dashboard",
    page_icon="💳",
    layout="wide"
)

# Load saved model
@st.cache_resource
def load_model():
    return joblib.load("credit_scoring_model.pkl")

model = load_model()

# Load dataset for model performance information
@st.cache_data
def load_data():
    return pd.read_csv("dataset/cleaned_credit_risk_dataset.csv")

data = load_data()

# Calculate test metrics using the same split
X = data.drop("loan_status", axis=1)
y = data["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
roc_auc = roc_auc_score(y_test, probabilities)

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.block-container {
    padding-top: 2rem;
}
h1 {
    color: #17365d;
}
h2, h3 {
    color: #24476b;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5eaf1;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("💳 Credit Risk Analysis Dashboard")
st.write("Machine Learning Based Credit Default Prediction")
st.divider()

# Sidebar
st.sidebar.title("👤 Applicant Information")
st.sidebar.write("Enter the applicant's financial details.")

person_age = st.sidebar.number_input(
    "Age", 18, 100, 25
)

person_income = st.sidebar.number_input(
    "Annual Income", min_value=1, value=50000
)

person_home_ownership = st.sidebar.selectbox(
    "Home Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"]
)

person_emp_length = st.sidebar.number_input(
    "Employment Length (Years)", 0.0, 60.0, 2.0
)

loan_intent = st.sidebar.selectbox(
    "Loan Purpose",
    ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE",
     "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
)

loan_grade = st.sidebar.selectbox(
    "Loan Grade", ["A", "B", "C", "D", "E", "F", "G"]
)

loan_amnt = st.sidebar.number_input(
    "Loan Amount", min_value=500, value=10000
)

loan_int_rate = st.sidebar.number_input(
    "Interest Rate (%)", 0.0, 50.0, 10.0
)

cb_person_default_on_file = st.sidebar.selectbox(
    "Previous Default", ["Y", "N"]
)

cb_person_cred_hist_length = st.sidebar.number_input(
    "Credit History Length (Years)", 0, 60, 3
)

# Calculate feature
loan_percent_income = loan_amnt / person_income

# Main dashboard
st.subheader("📊 Model Performance")

m1, m2, m3, m4, m5 = st.columns(5)

m1.metric("Accuracy", f"{accuracy:.2%}")
m2.metric("Precision", f"{precision:.2%}")
m3.metric("Recall", f"{recall:.2%}")
m4.metric("F1 Score", f"{f1:.2%}")
m5.metric("ROC-AUC", f"{roc_auc:.2%}")

st.caption("Evaluation metrics are calculated on the held-out test dataset.")

st.divider()

# Applicant prediction
st.subheader("🔍 Credit Risk Prediction")
st.write("Enter applicant details in the sidebar and click below.")

if st.button("Predict Credit Risk", type="primary"):

    input_data = pd.DataFrame([{
        "person_age": person_age,
        "person_income": person_income,
        "person_home_ownership": person_home_ownership,
        "person_emp_length": person_emp_length,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": cb_person_default_on_file,
        "cb_person_cred_hist_length": cb_person_cred_hist_length
    }])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    col1, col2 = st.columns(2)

    with col1:
        if prediction == 1:
            st.error("⚠️ Higher Predicted Default Risk")
        else:
            st.success("✅ Lower Predicted Default Risk")

    with col2:
        st.metric("Predicted Default Probability", f"{probability:.2%}")

    st.write("### Default Probability")
    st.progress(float(probability))

    chart_data = pd.DataFrame({
        "Outcome": ["No Default", "Default"],
        "Probability": [
            1 - probability,
            probability
        ]
    })

    st.bar_chart(
        chart_data.set_index("Outcome"),
        y="Probability"
    )

    st.caption(
        "This prediction is an educational model estimate, "
        "not an actual lending decision or guarantee."
    )

st.divider()

# Dataset information
st.subheader("📁 Dataset Overview")

d1, d2, d3 = st.columns(3)

d1.metric("Total Records", f"{len(data):,}")
d2.metric("Total Features", len(X.columns))
d3.metric("Missing Values", int(data.isnull().sum().sum()))

st.write("### Dataset Preview")
st.dataframe(data.head(10), use_container_width=True)

st.divider()

st.caption("Credit Risk Analysis Project | Machine Learning | Python | Streamlit")
