
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

data = pd.DataFrame({
    "Gender": ["Male","Female","Female","Male","Female","Male","Female"],
    "Study_Hours": [3.5,5,2.5,6,4,5.5,3],
    "Attendance": [78,88,65,90,85,92,70],
    "Marks": [55,72,45,80,68,75,50]
})

print(data)

le = LabelEncoder()
data["Gender_Label"] = le.fit_transform(data["Gender"])

print(data["Gender_Label"])

onehot = pd.get_dummies(data["Gender"], dtype=int)
print(onehot)

cols = ["Study_Hours","Attendance","Marks"]

data[cols] = MinMaxScaler().fit_transform(data[cols])
print(data)

data[cols] = StandardScaler().fit_transform(data[cols])
print(data)

data = pd.concat([data, onehot], axis=1)
data.to_csv("student_scores_transformed.csv", index=False)
