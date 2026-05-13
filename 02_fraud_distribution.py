import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("creditcard_2023.csv")

# Fraud counts
fraud_counts = df["Class"].value_counts()

print(fraud_counts)

# Plot
plt.figure(figsize=(6,5))

sns.countplot(data=df, x="Class", palette="Set2")

plt.title("Fraud vs Non-Fraud Transactions")
plt.xlabel("Class (0 = Normal, 1 = Fraud)")
plt.ylabel("Count")

plt.tight_layout()

# Save chart
plt.savefig("fraud_distribution.png", dpi=300)

plt.show()