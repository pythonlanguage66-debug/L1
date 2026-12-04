import pandas as pd
import numpy as np

data = pd.DataFrame({
    "ID": [1,2,3,4,5],
    "Name": ["Asha","Ravi","Meena","Ravi","John"],
    "Age": [25,np.nan,28,np.nan,30],
    "Salary": [35000,42000,np.nan,42000,40000]
})

print(data)

print(data.isnull().sum())

print(data.duplicated().sum())

data = data.drop_duplicates()

data["Age"] = data["Age"].fillna(data["Age"].mean())
data["Salary"] = data["Salary"].fillna(data["Salary"].median())

print("\nCleaned Data:")
print(data)

data.to_csv("cleaned_data.csv", index=False)
