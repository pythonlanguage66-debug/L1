# Step 1: Import the required library
import pandas as pd
 
# Step 2: Load the dataset (Iris.csv must be in the working folder)
try:
    data = pd.read_csv("Iris.csv")
except FileNotFoundError:
    # Fallback: build the same dataset from scikit-learn if the CSV is missing
    from sklearn.datasets import load_iris
    iris = load_iris(as_frame=True)
    data = iris.frame.drop(columns="target")
    data.columns = ["SepalLengthCm", "SepalWidthCm",
                    "PetalLengthCm", "PetalWidthCm"]
    data.insert(0, "Id", range(1, len(data) + 1))
    data["Species"] = ["Iris-" + iris.target_names[i] for i in iris.target]
 
# Step 3: View the first 5 rows
print("----- First Five Rows -----")
print(data.head())
 
# Step 4: View the last 5 rows
print("\n----- Last Five Rows -----")
print(data.tail())
 
# Step 5: Shape of the dataset (rows, columns)
print("\nShape of dataset:", data.shape)
 
# Step 6: Column names
print("\nColumns in dataset:", data.columns.tolist())
 
# Step 7: Structural information (data types, non-null counts, memory)
print("\n----- Dataset Information -----")
data.info()
 
# Step 8: Statistical summary of the numeric columns
print("\n----- Statistical Summary -----")
print(data.describe())
 
# Step 9: Missing (null) values in each column
print("\n----- Missing Values in Each Column -----")
print(data.isnull().sum())
 
# Step 10: Data type of each column
print("\n----- Data Types -----")
print(data.dtypes)
 
# Step 11: Number of unique values in each column
print("\n----- Unique Values per Column -----")
print(data.nunique())
 
# Step 12: Class distribution of the target column
print("\n----- Records per Species -----")
print(data["Species"].value_counts())
