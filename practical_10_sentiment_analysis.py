# Step 1: Import the required libraries
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import classification_report
 
# Step 2: Load the preprocessed data saved in Practical No. 9
df = pd.read_csv("movie_reviews_cleaned.csv")
print(df[["Cleaned_Review", "Sentiment"]].head())
 
# Step 3: Feature extraction using TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["Cleaned_Review"])
 
# Step 4: Encode the sentiment labels
label_map = {"Negative": 0, "Neutral": 1, "Positive": 2}
y = df["Sentiment"].map(label_map)
 
# Step 5: Split the data (70% training, 30% testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
 
# Step 6: Train the Multinomial Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)
 
# Step 7: Prediction on the test data
y_pred = model.predict(X_test)
 
# Step 8: Evaluation - accuracy and classification report
names = ["Negative", "Neutral", "Positive"]
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("\nClassification Report:\n",
      classification_report(y_test, y_pred, labels=[0, 1, 2],
                            target_names=names, zero_division=0))
 
# Step 9: Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='coolwarm',
            xticklabels=['Neg', 'Neu', 'Pos'],
            yticklabels=['Neg', 'Neu', 'Pos'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix for Sentiment Model")
plt.show()
 
# Step 10: Predict the sentiment of a new review
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english')) - {"not", "no", "nor"}
 
def preprocess_text(text):
    words = nltk.word_tokenize(text.lower())
    words = [stemmer.stem(w) for w in words
             if w.isalpha() and w not in stop_words]
    return " ".join(words)
 
new_review = "What a fantastic and brilliant movie!"
vec = vectorizer.transform([preprocess_text(new_review)])
pred = model.predict(vec)[0]
print("\nNew review :", new_review)
print("Predicted  :", names[pred])
