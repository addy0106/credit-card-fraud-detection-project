import pandas as pd
import matplotlib.pyplot as plt

results_df = pd.read_csv("model_comparison_results.csv")

plt.figure(figsize=(10, 6))

plt.bar(results_df["Model"], results_df["F1 Score"])

plt.xlabel("Model")
plt.ylabel("F1 Score")
plt.title("Model Comparison Based on F1 Score")

plt.ylim(0, 1)

plt.savefig("model_comparison_chart.png", dpi=300, bbox_inches="tight")
plt.show()

print("Saved chart as model_comparison_chart.png")