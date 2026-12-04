# Step 1: Import the required libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
 
# Step 2: Load the dataset (sales_data.csv must be in the working folder)
data = pd.read_csv("sales_data.csv")
print(data)
 
# Step 3: Descriptive statistics
print("\nDescriptive Statistics:")
print(data.describe())
 
# Step 4: Covariance and correlation matrix (numeric columns only)
num = data.select_dtypes(include='number')
print("\nCovariance Matrix:\n", num.cov())
corr = num.corr()
print("\nCorrelation Matrix:\n", corr)
 
# Step 5: Correlation heatmap
plt.figure(figsize=(6, 4))
sns.heatmap(corr, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Heatmap of Sales Data')
plt.show()
 
# Step 6: Univariate analysis - histogram of Sales
plt.figure(figsize=(6, 4))
plt.hist(data['Sales'], bins=5, color='skyblue', edgecolor='black')
plt.title('Distribution of Sales')
plt.xlabel('Sales (in Rs. 000)')
plt.ylabel('Frequency')
plt.show()
 
# Step 7: Univariate analysis - boxplot of Advertisement
plt.figure(figsize=(4, 5))
sns.boxplot(y='Advertisement', data=data, color='lightgreen')
plt.title('Boxplot of Advertisement Spend')
plt.show()
 
# Step 8: Bivariate analysis - scatter plot with regression line
plt.figure(figsize=(6, 4))
sns.regplot(x='Advertisement', y='Sales', data=data)
plt.title('Advertisement Spend vs Sales (with Regression Line)')
plt.show()
 
# Step 9: Multivariate analysis - pair plot
g = sns.pairplot(data[['Advertisement', 'Product_Price',
                       'Sales', 'Customer_Satisfaction']], diag_kind='kde')
g.figure.suptitle('Pairwise Relationships in Sales Data', y=1.02)
plt.show()
 
# Step 10: Region-wise analysis - average sales by region
plt.figure(figsize=(6, 4))
sns.barplot(x='Region', y='Sales', data=data, estimator=np.mean,
            errorbar=None, hue='Region', palette='cool', legend=False)
plt.title('Average Sales by Region')
plt.show()
