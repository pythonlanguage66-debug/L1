# Step 1: Import the required libraries
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import classification_report
 
# Step 2: Load the Iris dataset (Iris.csv must be in the working folder)
data = pd.read_csv("Iris.csv")
X = data.drop(columns=["Id", "Species"]).values
y = data["Species"].astype("category").cat.codes.values
class_names = ["setosa", "versicolor", "virginica"]
 
# Step 3: Split and scale the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
 
# Step 4: Create and train the models
svm_model = SVC(kernel='rbf')
nb_model = GaussianNB()
svm_model.fit(X_train, y_train)
nb_model.fit(X_train, y_train)
 
# Step 5: Predictions
y_pred_svm = svm_model.predict(X_test)
y_pred_nb = nb_model.predict(X_test)
 
# Step 6: Evaluation reports
print("SVM Accuracy:", round(accuracy_score(y_test, y_pred_svm), 4))
print("\nSVM Classification Report:\n",
      classification_report(y_test, y_pred_svm,
                            target_names=class_names))
print("Naive Bayes Accuracy:", round(accuracy_score(y_test, y_pred_nb), 4))
print("\nNaive Bayes Classification Report:\n",
      classification_report(y_test, y_pred_nb,
                            target_names=class_names))
 
# Step 7: Confusion matrices
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred_svm), annot=True, fmt='d',
            cmap='Blues', xticklabels=class_names,
            yticklabels=class_names)
plt.title("SVM Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
 
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred_nb), annot=True, fmt='d',
            cmap='Greens', xticklabels=class_names,
            yticklabels=class_names)
plt.title("Naive Bayes Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
 
# Step 8: Decision boundaries (using only petal length and petal width)
X2 = StandardScaler().fit_transform(X[:, 2:4])
 
def plot_boundary(model, title):
    model.fit(X2, y)
    xx, yy = np.meshgrid(
        np.linspace(X2[:, 0].min() - 0.5, X2[:, 0].max() + 0.5, 300),
        np.linspace(X2[:, 1].min() - 0.5, X2[:, 1].max() + 0.5, 300))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    plt.figure(figsize=(6, 4))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
    plt.scatter(X2[:, 0], X2[:, 1], c=y, edgecolor='k', cmap='viridis')
    plt.xlabel("Petal length (scaled)")
    plt.ylabel("Petal width (scaled)")
    plt.title(title)
    plt.show()
 
plot_boundary(SVC(kernel='rbf'), "SVM (RBF kernel) - Decision Boundary")
plot_boundary(GaussianNB(), "Naive Bayes - Decision Boundary")
