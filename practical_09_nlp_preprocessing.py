
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import matplotlib.pyplot as plt
from wordcloud import WordCloud

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")

reviews = [
    "I love this movie, it was fantastic!",
    "Amazing storyline and brilliant acting!",
    "A wonderful film with a heartwarming story.",
    "Excellent direction and superb performances.",
    "Absolutely loved the music and the visuals.",
    "One of the best movies I have ever seen.",
    "The film was terrible and boring.",
    "Worst movie I have ever seen.",
    "Poor acting and a very weak storyline.",
    "I hated the ending, it was a waste of time.",
    "Dull, predictable and way too long.",
    "Awful script and terrible direction.",
    "It was okay, not the best but not bad.",
    "An average movie with a few good scenes.",
    "The film was fine, nothing special.",
    "Some parts were good and some were boring.",
    "A decent one-time watch.",
    "Neither great nor terrible, just average."
]

sentiments = ["Positive"]*6 + ["Negative"]*6 + ["Neutral"]*6
df = pd.DataFrame({"Review": reviews, "Sentiment": sentiments})

stemmer = PorterStemmer()
stop_words = set(stopwords.words("english")) - {"not", "no", "nor"}

def preprocess(text):
    words = nltk.word_tokenize(text.lower())
    words = [stemmer.stem(w) for w in words if w.isalpha() and w not in stop_words]
    return " ".join(words)

df["Cleaned_Review"] = df["Review"].apply(preprocess)
print(df.head())

cv = CountVectorizer()
bow = cv.fit_transform(df["Cleaned_Review"])
print(bow.toarray())

tfidf = TfidfVectorizer()
tf = tfidf.fit_transform(df["Cleaned_Review"])
print(tf.toarray())

top = pd.DataFrame(bow.toarray(), columns=cv.get_feature_names_out()).sum().sort_values(ascending=False).head(10)
top.plot(kind="bar")
plt.show()

wc = WordCloud(background_color="white").generate(" ".join(df["Cleaned_Review"]))
plt.imshow(wc)
plt.axis("off")
plt.show()

df.to_csv("movie_reviews_cleaned.csv", index=False)
