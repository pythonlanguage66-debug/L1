# Step 1: Import the required libraries
import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
 
# Step 2: Load the dataset (advertisement_sales.csv must be in the working folder)
data = pd.read_csv("advertisement_sales.csv")
print(data)
 
# Step 3: Descriptive statistics of Sales
print("\nMean of Sales:", data['Sales'].mean())
print("Median of Sales:", data['Sales'].median())
print("Mode of Sales:\n", data['Sales'].mode())
print("Standard Deviation:", round(data['Sales'].std(), 2))
print("Variance:", round(data['Sales'].var(), 2))
print("Range:", data['Sales'].max() - data['Sales'].min())
 
# Step 4: Correlation analysis
# Research question: does advertisement spending affect sales?
corr, p_value = stats.pearsonr(data['Advertisement'], data['Sales'])
print(f"\nCorrelation Coefficient (r): {corr:.2f}")
print(f"P-value: {p_value:.6f}")
 
# Step 5: Scatter plot
plt.scatter(data['Advertisement'], data['Sales'], color='blue')
plt.title('Advertisement vs Sales')
plt.xlabel('Advertisement (Rs. thousands)')
plt.ylabel('Sales (Rs. thousands)')
plt.show()
 
# Step 6: Simple linear regression:  Sales = a + b * Advertisement
X = data[['Advertisement']]
y = data['Sales']
model = LinearRegression()
model.fit(X, y)
print(f"\nIntercept (a): {model.intercept_:.2f}")
print(f"Slope (b): {model.coef_[0]:.2f}")
 
# Step 7: Model evaluation
y_pred = model.predict(X)
print(f"R-squared (R2): {r2_score(y, y_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y, y_pred)):.2f}")
 
# Step 8: Prediction for an advertisement spend of Rs. 85,000
new_adv = pd.DataFrame({'Advertisement': [85]})
predicted_sales = model.predict(new_adv)
print(f"\nPredicted Sales for Rs. 85,000 Advertisement: "
      f"{predicted_sales[0]:.2f}")
 
# Step 9: Regression line visualization
plt.scatter(X, y, color='blue', label='Actual')
plt.plot(X, y_pred, color='red', linewidth=2, label='Regression line')
plt.title('Linear Regression: Advertisement vs Sales')
plt.xlabel('Advertisement (Rs. thousands)')
plt.ylabel('Sales (Rs. thousands)')
plt.legend()
plt.show()
