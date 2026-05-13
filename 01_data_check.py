import pandas as pd

# Load dataset
df = pd.read_csv("creditcard_2023.csv")

# First rows
print("First 5 Rows:")
print(df.head())

# Shape
print("\nDataset Shape:")
print(df.shape)

# Columns
print("\nColumns:")
print(df.columns)

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Fraud distribution
print("\nFraud Distribution:")
print(df["Class"].value_counts())