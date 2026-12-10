
print("My Python file is running!")

import pandas as pd

data = pd.read_csv("dataset/credit_risk_dataset.csv")

print("Dataset loaded successfully!")
print("Shape:", data.shape)

print("\nFirst 5 rows:")
print(data.head())

print("\nColumn names:")
print(data.columns.tolist())

print("\nMissing values:")
print(data.isnull().sum())
