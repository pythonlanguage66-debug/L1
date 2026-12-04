# Step 1: Import the required libraries
import pandas as pd
import numpy as np
 
# Step 2: Load the dataset (employee_data.csv must be in the working folder)
raw = pd.read_csv("employee_data.csv")
data = raw.copy()
print("---- Original Dataset ----")
print(data)
 
# Step 3: Basic information about the dataset
print("\n---- Dataset Info ----")
data.info()
 
# Step 4: Identify missing values
print("\n---- Missing Values Count ----")
print(data.isnull().sum())
 
# Step 5: Identify duplicate rows
# ID is a unique key, so duplicates are checked on all the other columns
cols = [c for c in data.columns if c != "ID"]
print("\n---- Duplicate Rows (ignoring ID) ----")
print(data[data.duplicated(subset=cols, keep=False)])
print("Number of duplicate records:", data.duplicated(subset=cols).sum())
 
# Step 6: Remove duplicate records first, so that repeated rows
# do not distort the mean / median used for imputation
data = data.drop_duplicates(subset=cols, keep="first").reset_index(drop=True)
 
# Step 7: Handle missing values using different strategies
data["Age"] = data["Age"].fillna(data["Age"].mean())               # mean
data["Salary"] = data["Salary"].fillna(data["Salary"].median())    # median
data["Experience"] = data["Experience"].fillna(
    data["Experience"].mode()[0])                                  # mode
 
# Step 8: Verify the data after cleaning
print("\n---- Cleaned Dataset ----")
print(data)
print("\n---- Missing Values After Cleaning ----")
print(data.isnull().sum())
 
# Step 9: Compare with the deletion approach (dropna)
print("\nRows left if all rows with NaN are deleted:", len(raw.dropna()))
print("Rows kept after imputation + duplicate removal:", len(data))
 
# Step 10: Save the cleaned data
data.to_csv("employee_data_cleaned.csv", index=False)
