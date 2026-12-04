# Step 1: Import the required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
 
# Step 2: Load the dataset (student_data.csv must be in the working folder)
data = pd.read_csv("student_data.csv")
print("Dataset Overview:\n", data.head())
 
# Step 3: Descriptive statistics
print("\nDescriptive Statistics:\n", data.describe())
 
# Step 4: Check for missing values and duplicates
print("\nMissing Values:\n", data.isnull().sum())
print("\nDuplicate Records:", data.duplicated().sum())
 
# Step 5: Categorical variables - frequency count
print("\nParental Education:\n", data['Parental_Education'].value_counts())
 
# Step 6: Univariate analysis - histogram of Test_Score
plt.figure(figsize=(8, 5))
sns.histplot(data['Test_Score'], kde=True, bins=8, color='skyblue')
plt.title('Distribution of Test Scores')
plt.xlabel('Test Score')
plt.ylabel('Frequency')
plt.show()
 
# Step 7: Bivariate analysis - scatter plot
plt.figure(figsize=(6, 4))
sns.scatterplot(x='Study_Hours', y='Test_Score', data=data,
                hue='Gender', style='Gender', s=80)
plt.title('Study Hours vs Test Score')
plt.show()
 
# Step 8: Correlation matrix and heatmap
corr_matrix = data[['Age', 'Study_Hours', 'Attendance', 'Test_Score']].corr()
print("\nCorrelation Matrix:\n", corr_matrix)
plt.figure(figsize=(6, 5))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()
 
# Step 9: Box plot - spread and outliers
plt.figure(figsize=(6, 4))
sns.boxplot(x='Gender', y='Test_Score', data=data,
            hue='Gender', palette='pastel', legend=False)
plt.title('Gender-wise Test Score Distribution')
plt.show()
 
# Step 10: Outlier detection using the IQR rule
Q1 = data['Test_Score'].quantile(0.25)
Q3 = data['Test_Score'].quantile(0.75)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
outliers = data[(data['Test_Score'] < lower) | (data['Test_Score'] > upper)]
print(f"\nIQR = {IQR}, Lower limit = {lower}, Upper limit = {upper}")
print("Number of outliers in Test_Score:", len(outliers))
 
# Step 11: Multivariate analysis - pair plot
g = sns.pairplot(data[['Study_Hours', 'Attendance', 'Test_Score']],
                 diag_kind='kde')
g.figure.suptitle('Pairwise Relationships', y=1.02)
plt.show()
 
# Step 12: Top correlated variables with the target (Test_Score)
print("\nCorrelation with Test_Score:")
print(corr_matrix['Test_Score'].drop('Test_Score')
      .sort_values(ascending=False))
