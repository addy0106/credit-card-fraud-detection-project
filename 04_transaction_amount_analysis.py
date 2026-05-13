import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("creditcard_2023.csv")

# Summary statistics
print(df["Amount"].describe())

# Plot transaction distributions
plt.figure(figsize=(10,6))

sns.histplot(
    data=df,
    x="Amount",
    hue="Class",
    bins=50,
    kde=True
)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.tight_layout()

# Save figure
plt.savefig("transaction_amount_distribution.png", dpi=300)

plt.show()