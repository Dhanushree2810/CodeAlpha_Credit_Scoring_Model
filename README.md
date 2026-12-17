# 💳 Credit Scoring Model

 ## 🚀 Live Demo

Try the deployed Credit Scoring Model here:

[Credit Risk Analysis Dashboard](https://codealphacreditscoringmodel-tvz3zrlhvzp5flhgvqrj47.streamlit.app/)


### Machine Learning Based Credit Risk Analysis and Loan Default Prediction

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red?logo=streamlit)
![Status](https://img.shields.io/badge/Project-Completed-success)

---

## 📌 Project Overview

The **Credit Scoring Model** is a machine learning-based application designed to predict the creditworthiness of loan applicants by analyzing their financial information and loan-related details.

The project uses classification algorithms to identify whether an applicant is likely to default on a loan. It also provides an interactive dashboard built using Streamlit, allowing users to enter applicant details and view prediction results.

## 🎯 Objectives

- Predict the credit risk of loan applicants.
- Identify potential loan defaulters using machine learning.
- Analyze financial and loan-related information.
- Compare different machine learning algorithms.
- Develop an interactive dashboard for credit risk analysis.

## ✨ Key Features

- **Credit Risk Prediction:** Predicts whether an applicant is likely to default on a loan.
- **Default Probability:** Displays the estimated probability of loan default.
- **Interactive Dashboard:** Provides an easy-to-use Streamlit interface.
- **Model Evaluation:** Displays important performance metrics.
- **Data Visualization:** Presents dataset information and visual insights.
- **Multiple Algorithms:** Compares Logistic Regression, Decision Tree, and Random Forest.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Web application |
| Joblib | Model serialization |

## 🤖 Machine Learning Algorithms

Three classification algorithms were implemented and evaluated:

1. **Logistic Regression**
2. **Decision Tree Classifier**
3. **Random Forest Classifier**

The Random Forest model was selected as the final model based on its overall evaluation performance.

## 📊 Model Performance

The Random Forest model achieved the following results:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 93.37% |
| Precision | 97.05% |
| Recall | 71.80% |
| F1-Score | 82.54% |
| ROC-AUC | 92.92% |

## 📂 Project Structure

```text
CodeAlpha_Credit_Scoring_Model/
│
├── dataset/
│   ├── credit_risk_dataset.csv
│   └── cleaned_credit_risk_dataset.csv
│
├── .streamlit/
│   ├── config.toml
│   └── requirements.txt
│
├── app.py
├── load_data.py
├── preprocess.py
├── train_model.py
├── save_model.py
├── credit_scoring_model.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Dhanushree2810/CodeAlpha_Credit_Scoring_Model.git
```

### 2. Navigate to the Project Folder

```bash
cd CodeAlpha_Credit_Scoring_Model
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Required Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔮 Future Enhancements

- Integrate additional machine learning algorithms.
- Improve prediction performance through hyperparameter tuning.
- Add more interactive data visualizations.
- Develop advanced credit risk assessment techniques.
- Enhance the dashboard with additional analytical features.

## 👩‍💻 Author

**Dhanushree Arangaswmay**

