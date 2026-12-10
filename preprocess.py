
import pandas as pd

# Load dataset
data = pd.read_csv("dataset/credit_risk_dataset.csv")

# Check missing values before cleaning
print("Missing values before cleaning:")
print(data.isnull().sum())

# Fill missing numerical values with median
data["person_emp_length"] = data["person_emp_length"].fillna(
    data["person_emp_length"].median()
)

data["loan_int_rate"] = data["loan_int_rate"].fillna(
    data["loan_int_rate"].median()
)

# Check missing values after cleaning
print("\nMissing values after cleaning:")
print(data.isnull().sum())

# Save cleaned dataset
data.to_csv("dataset/cleaned_credit_risk_dataset.csv", index=False)

print("\nCleaned dataset saved successfully!")
