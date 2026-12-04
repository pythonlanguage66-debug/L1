# Step 1: Import the required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import classification_report
 
# Step 2: Load the dataset (breast_cancer.csv must be in the working folder)
df = pd.read_csv("breast_cancer.csv")
df = df.rename(columns={'target': 'diagnosis'})   # 0 = malignant, 1 = benign
print("Shape:", df.shape)
print(df['diagnosis'].value_counts())
 
# Step 3: Separate features (X) and target (y)
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']
 
# Step 4: Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
 
# Step 5: Feature scaling (fit on training data only)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
 
# Step 6: Initialize the models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5)
}
 
# Step 7: Train and evaluate every model
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results[name] = accuracy_score(y_test, y_pred)
    print(f"\n===== {name} =====")
    print(f"Accuracy: {results[name]:.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred,
          target_names=['Malignant', 'Benign']))
 
# Step 8: Visualization - accuracy comparison
plt.figure(figsize=(8, 5))
sns.barplot(x=list(results.keys()), y=list(results.values()),
            hue=list(results.keys()), palette='viridis', legend=False)
plt.ylim(0.85, 1.0)
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy')
plt.show()
 
# Step 9: Best model
best = max(results, key=results.get)
print("Best model on this split:", best, "->", round(results[best], 4))
