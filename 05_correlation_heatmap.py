import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("creditcard_2023.csv")

# Correlation matrix
correlation_matrix = df.corr()

# Plot heatmap
plt.figure(figsize=(18,12))

sns.heatmap(
    correlation_matrix,
    cmap="coolwarm",
    center=0
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()

# Save figure
plt.savefig("correlation_heatmap.png", dpi=300)

plt.show()