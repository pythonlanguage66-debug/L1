
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("student_data.csv")

print(data.head())
print(data.describe())
print(data.isnull().sum())
print(data.duplicated().sum())

print(data["Parental_Education"].value_counts())

sns.histplot(data["Test_Score"], kde=True)
plt.show()

sns.scatterplot(x="Study_Hours", y="Test_Score", data=data, hue="Gender")
plt.show()

corr = data[["Age","Study_Hours","Attendance","Test_Score"]].corr()
print(corr)

sns.heatmap(corr, annot=True)
plt.show()

sns.boxplot(x="Gender", y="Test_Score", data=data)
plt.show()

Q1 = data["Test_Score"].quantile(0.25)
Q3 = data["Test_Score"].quantile(0.75)
IQR = Q3 - Q1

outliers = data[(data["Test_Score"] < Q1-1.5*IQR) | (data["Test_Score"] > Q3+1.5*IQR)]
print(outliers)

sns.pairplot(data[["Study_Hours","Attendance","Test_Score"]])
plt.show()

print(corr["Test_Score"].sort_values(ascending=False))
