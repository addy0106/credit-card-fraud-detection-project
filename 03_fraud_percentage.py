import pandas as pd

# Load dataset
df = pd.read_csv("creditcard_2023.csv")

# Calculate fraud percentage
fraud_percentage = (df["Class"].mean()) * 100

print(f"Fraud Transaction Percentage: {fraud_percentage:.4f}%")

# Additional KPIs
total_transactions = len(df)
fraud_transactions = df["Class"].sum()
normal_transactions = total_transactions - fraud_transactions

print(f"Total Transactions: {total_transactions}")
print(f"Fraud Transactions: {fraud_transactions}")
print(f"Normal Transactions: {normal_transactions}")