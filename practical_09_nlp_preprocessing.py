# Step 1: Import the required libraries
# (install once, if needed:  pip install nltk wordcloud)
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import matplotlib.pyplot as plt
 
# Step 2: Download the required NLTK resources (run once)
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
 
# Step 3: Create the dataset (18 movie reviews)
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
    "Neither great nor terrible, just average.",
]
sentiments = ["Positive"] * 6 + ["Negative"] * 6 + ["Neutral"] * 6
df = pd.DataFrame({"Review": reviews, "Sentiment": sentiments})
 
# Step 4: Text preprocessing function
stemmer = PorterStemmer()
# keep negation words, because they change the meaning of a sentence
stop_words = set(stopwords.words('english')) - {"not", "no", "nor"}
 
def preprocess_text(text):
    words = nltk.word_tokenize(text.lower())          # tokenization + lowercase
    words = [stemmer.stem(w) for w in words           # stemming
             if w.isalpha() and w not in stop_words]  # remove punctuation/stopwords
    return " ".join(words)
 
# Step 5: Apply preprocessing
df["Cleaned_Review"] = df["Review"].apply(preprocess_text)
print(df[["Review", "Cleaned_Review"]].head(8).to_string())
 
# Step 6: Bag-of-Words (word counts)
cv = CountVectorizer()
bow = cv.fit_transform(df["Cleaned_Review"])
bow_df = pd.DataFrame(bow.toarray(), columns=cv.get_feature_names_out())
print("\nBag-of-Words matrix shape:", bow_df.shape)
print(bow_df.head())
 
# Step 7: TF-IDF (word importance)
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(df["Cleaned_Review"])
tfidf_df = pd.DataFrame(tfidf_matrix.toarray(),
                        columns=tfidf.get_feature_names_out())
print("\nTF-IDF matrix (first 3 reviews):")
print(tfidf_df.head(3).round(2))
 
# Step 8: Visualization - 10 most frequent words
top_words = bow_df.sum().sort_values(ascending=False).head(10)
plt.figure(figsize=(8, 4))
top_words.plot(kind="bar", color="steelblue", edgecolor="black")
plt.title("Top 10 Most Frequent Words")
plt.xlabel("Word (stemmed)")
plt.ylabel("Frequency")
plt.show()
 
# Step 9: Word cloud (optional - needs: pip install wordcloud)
from wordcloud import WordCloud
all_words = " ".join(df["Cleaned_Review"])
wc = WordCloud(width=600, height=400,
               background_color="white").generate(all_words)
plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.title("Most Frequent Words")
plt.show()
 
# Step 10: Save the preprocessed data (used in Practical No. 10)
df.to_csv("movie_reviews_cleaned.csv", index=False)
