
import pandas as pd
import nltk
import seaborn as sns
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("movie_reviews_cleaned.csv")
print(df.head())

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["Cleaned_Review"])

y = df["Sentiment"].map({"Negative":0, "Neutral":1, "Positive":2})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

model = MultinomialNB()
model.fit(X_train, y_train)

pred = model.predict(X_test)

names = ["Negative", "Neutral", "Positive"]

print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred, labels=[0,1,2],
      target_names=names, zero_division=0))

sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d")
plt.show()

stemmer = PorterStemmer()
stop_words = set(stopwords.words("english")) - {"not","no","nor"}

def preprocess(text):
    words = nltk.word_tokenize(text.lower())
    return " ".join(stemmer.stem(w) for w in words
                    if w.isalpha() and w not in stop_words)

new_review = "What a fantastic and brilliant movie!"
vec = vectorizer.transform([preprocess(new_review)])
result = model.predict(vec)[0]

print("Review:", new_review)
print("Predicted Sentiment:", names[result])
