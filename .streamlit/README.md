
# Credit Scoring Model

## Project Overview
The Credit Scoring Model is a machine learning project that predicts an individual's credit risk based on their financial and loan-related information.

## Objective
To identify whether a loan applicant is likely to default on a loan using machine learning algorithms.

## Machine Learning Algorithms
- Logistic Regression
- Decision Tree
- Random Forest

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn

## Model Performance

The Random Forest model achieved:

- Accuracy: 93.37%
- Precision: 97.05%
- Recall: 71.80%
- F1-Score: 82.54%
- ROC-AUC: 92.92%

## Features
- Credit risk prediction
- Loan default probability
- Interactive Streamlit dashboard
- Dataset overview and visualization

## How to Run

1. Clone this repository.
2. Install dependencies:

   pip install -r requirements.txt

3. Run the application:

   streamlit run app.py

## Project Structure

- app.py – Streamlit application
- train_model.py – Model training and evaluation
- save_model.py – Saves the trained model
- preprocess.py – Data preprocessing
- load_data.py – Dataset loading
- dataset/ – Dataset files
- credit_scoring_model.pkl – Trained model
- requirements.txt – Project dependencies

## Author
**Dhanushree Arangaswamy**