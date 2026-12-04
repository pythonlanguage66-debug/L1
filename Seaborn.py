
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

data = pd.read_csv("sales_data.csv")

print(data)
print(data.describe())

num = data.select_dtypes(include="number")
print(num.cov())

corr = num.corr()
print(corr)

sns.heatmap(corr, annot=True)
plt.show()

plt.hist(data["Sales"], bins=5)
plt.show()

sns.boxplot(y=data["Advertisement"])
plt.show()

sns.regplot(x="Advertisement", y="Sales", data=data)
plt.show()

sns.pairplot(data[["Advertisement","Product_Price","Sales","Customer_Satisfaction"]])
plt.show()

sns.barplot(x="Region", y="Sales", data=data, estimator=np.mean, errorbar=None)
plt.show()
