# Business Recommendations for Fraud Detection Project

recommendations = """
Business Recommendations:

1. Use the Random Forest model as the main fraud detection model if it gives the highest F1 score.

2. Focus more on F1 Score instead of only accuracy because fraud detection needs a balance between catching fraud and avoiding too many false alarms.

3. Transactions predicted as fraud should be sent for extra verification before approval.

4. The company should monitor high-risk transaction patterns regularly using dashboards.

5. Fraud detection should be updated over time because fraud behavior can change.

6. The final system can help reduce financial loss, improve customer trust, and support better risk management.
"""

print(recommendations)

with open("business_recommendations.txt", "w") as file:
    file.write(recommendations)

print("Saved as business_recommendations.txt")