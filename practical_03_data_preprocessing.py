# Step 1: Import the required libraries
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
 
# Step 2: Load the dataset (student_scores.csv must be in the working folder)
data = pd.read_csv("student_scores.csv")
print("---- Original Dataset ----")
print(data)
 
# Step 3: Check the data types
print("\n---- Data Types ----")
print(data.dtypes)
 
# Step 4: Label Encoding of the categorical column 'Gender'
le = LabelEncoder()
data["Gender_Label"] = le.fit_transform(data["Gender"])
print("\n---- After Label Encoding ----")
print(data[["Gender", "Gender_Label"]])
print("Classes (0, 1, ...):", list(le.classes_))
 
# Step 5: One-Hot Encoding of 'Gender' using get_dummies()
onehot = pd.get_dummies(data["Gender"], prefix="Gender", dtype=int)
print("\n---- After One-Hot Encoding ----")
print(onehot)
 
# Step 6: Min-Max Normalization (scales the data between 0 and 1)
num_cols = ["Study_Hours", "Attendance", "Marks"]
minmax = MinMaxScaler()
data[["Study_Hours_Norm", "Attendance_Norm", "Marks_Norm"]] = \
    minmax.fit_transform(data[num_cols])
print("\n---- After Min-Max Normalization ----")
print(data[["Study_Hours_Norm", "Attendance_Norm", "Marks_Norm"]])
 
# Step 7: Standardization (Z-score: mean = 0, standard deviation = 1)
std = StandardScaler()
data[["Study_Hours_Std", "Attendance_Std", "Marks_Std"]] = \
    std.fit_transform(data[num_cols])
print("\n---- After Standardization ----")
print(data[["Study_Hours_Std", "Attendance_Std", "Marks_Std"]])
 
# Step 8: Verify - mean should be ~0 and std ~1 after standardization
print("\nMean after standardization:\n",
      data[["Study_Hours_Std", "Attendance_Std", "Marks_Std"]].mean().round(2))
 
# Step 9: Save the transformed dataset
data = pd.concat([data, onehot], axis=1)
data.to_csv("student_scores_transformed.csv", index=False)
print("\nTransformed dataset saved as 'student_scores_transformed.csv'")
