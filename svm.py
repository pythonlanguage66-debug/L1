
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = pd.read_csv("Iris.csv")

X = data.drop(columns=["Id", "Species"]).values
y = data["Species"].astype("category").cat.codes.values
names = ["setosa", "versicolor", "virginica"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

svm = SVC(kernel="rbf")
nb = GaussianNB()

svm.fit(X_train, y_train)
nb.fit(X_train, y_train)

p1 = svm.predict(X_test)
p2 = nb.predict(X_test)

print("SVM Accuracy:", accuracy_score(y_test, p1))
print(classification_report(y_test, p1, target_names=names))

print("Naive Bayes Accuracy:", accuracy_score(y_test, p2))
print(classification_report(y_test, p2, target_names=names))

sns.heatmap(confusion_matrix(y_test, p1), annot=True, fmt="d")
plt.title("SVM Confusion Matrix")
plt.show()

sns.heatmap(confusion_matrix(y_test, p2), annot=True, fmt="d")
plt.title("Naive Bayes Confusion Matrix")
plt.show()

X2 = StandardScaler().fit_transform(X[:, 2:4])

def plot_boundary(model, title):
    model.fit(X2, y)
    xx, yy = np.meshgrid(
        np.linspace(X2[:,0].min()-0.5, X2[:,0].max()+0.5, 300),
        np.linspace(X2[:,1].min()-0.5, X2[:,1].max()+0.5, 300))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X2[:,0], X2[:,1], c=y)
    plt.title(title)
    plt.show()

plot_boundary(SVC(kernel="rbf"), "SVM Decision Boundary")
plot_boundary(GaussianNB(), "Naive Bayes Decision Boundary")
