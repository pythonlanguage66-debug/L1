
import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

data = pd.read_csv("advertisement_sales.csv")
print(data)

print(data["Sales"].mean())
print(data["Sales"].median())
print(data["Sales"].mode())
print(data["Sales"].std())
print(data["Sales"].var())
print(data["Sales"].max() - data["Sales"].min())

r, p = stats.pearsonr(data["Advertisement"], data["Sales"])
print("Correlation:", r)
print("P-value:", p)

plt.scatter(data["Advertisement"], data["Sales"])
plt.show()

X = data[["Advertisement"]]
y = data["Sales"]

model = LinearRegression()
model.fit(X, y)

print("Intercept:", model.intercept_)
print("Slope:", model.coef_[0])

pred = model.predict(X)

print("R2:", r2_score(y, pred))
print("RMSE:", np.sqrt(mean_squared_error(y, pred)))

new = pd.DataFrame({"Advertisement": [85]})
print("Predicted Sales:", model.predict(new)[0])

plt.scatter(X, y)
plt.plot(X, pred, color="red")
plt.show()
