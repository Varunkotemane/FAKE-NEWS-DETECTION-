# fake_news_simple_fixed.py - Fully Corrected Version
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
import os
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

print("🚀 STARTING FAKE NEWS DETECTION USING CSV FILES...")

# Download NLTK data
try:
    nltk.download('stopwords')
    nltk.download('punkt')
    print("✅ NLTK data downloaded successfully!")
except:
    print("⚠️  NLTK download failed, but continuing...")


# -------------------------
# LOAD Fake.csv and True.csv
# -------------------------

print("\n📂 LOADING Fake.csv AND True.csv...")

base_path = os.path.dirname(os.path.abspath(__file__))

fake_path = os.path.join(base_path, "Fake.csv")
true_path = os.path.join(base_path, "True.csv")

fake_df = pd.read_csv(fake_path)
true_df = pd.read_csv(true_path)

print("\n📑 COLUMNS DETECTED:")
print("Fake.csv:", fake_df.columns.tolist())
print("True.csv:", true_df.columns.tolist())


# -----------------------------------
# AUTO-DETECT TEXT COLUMN
# -----------------------------------
def get_text_column(df):
    possible_cols = ["text", "content", "article", "body"]
    for col in possible_cols:
        if col in df.columns:
            return col
    raise ValueError("❌ No text/content column found in dataset!")


fake_text_col = get_text_column(fake_df)
true_text_col = get_text_column(true_df)

# Keep selected column and rename
fake_df = fake_df[[fake_text_col]].rename(columns={fake_text_col: "text"})
true_df = true_df[[true_text_col]].rename(columns={true_text_col: "text"})


# Add labels
fake_df["label"] = 0
true_df["label"] = 1

df = pd.concat([fake_df, true_df], ignore_index=True)

print("\n✅ Dataset loaded successfully!")
print(df.head())


# -------------------------
# TEXT PREPROCESSING
# -------------------------

print("\n🔧 PREPROCESSING TEXT...")

def preprocess_text(text):
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"[^a-z0-9,.?!\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


df["cleaned_text"] = df["text"].apply(preprocess_text)

print("✅ Text preprocessing completed!")


# -------------------------
# TRAIN/TEST SPLIT
# -------------------------

X = df["cleaned_text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\n📈 DATA SPLIT:")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")


# -------------------------
# TF-IDF Vectorizer
# -------------------------

print("\n⚙️ CREATING FEATURES...")

vectorizer = TfidfVectorizer(
    max_features=8000,
    stop_words="english",
    ngram_range=(1, 1)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print(f"Feature matrix shape: {X_train_tfidf.shape}")


# -------------------------
# TRAIN MODEL
# -------------------------

print("\n🤖 TRAINING MODEL...")

model = LogisticRegression(random_state=42, max_iter=2000)
model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print("\n📊 MODEL PERFORMANCE:")
print(f"Accuracy: {accuracy:.2%}")
print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))

cm = confusion_matrix(y_test, y_pred)
print("\n🎯 CONFUSION MATRIX:")
print(cm)


# -------------------------
# VISUALIZATIONS
# -------------------------

plt.figure(figsize=(15, 5))

# Confusion Matrix
plt.subplot(1, 3, 1)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Fake", "Real"],
            yticklabels=["Fake", "Real"])
plt.title("Confusion Matrix")

# Class Distribution
plt.subplot(1, 3, 2)
df["label"].value_counts().plot(kind="bar", color=["red", "green"])
plt.title("News Distribution (0=Fake, 1=Real)")
plt.xlabel("Label")
plt.ylabel("Count")

# Text Length Distribution
plt.subplot(1, 3, 3)
df["text_length"] = df["text"].apply(lambda x: len(str(x)))
df[df["label"] == 0]["text_length"].hist(alpha=0.7, label="Fake")
df[df["label"] == 1]["text_length"].hist(alpha=0.7, label="Real")
plt.title("Text Length Distribution")
plt.legend()

plt.tight_layout()
plt.show()


# -------------------------
# TESTING NEW ARTICLES
# -------------------------

print("\n🔮 TESTING ON NEW ARTICLES...")

new_articles = [
    "Breaking news: Revolutionary technology will change everything tomorrow",
    "Government announces new economic stimulus package for small businesses",
    "Exclusive: U.S. memo weakens guidelines for protecting immigrant children in court",
    "Imran Khan refused any talks with the government or military, calling them unconstitutional",
    "Imran Khan Is Alive: Lawmaker Says Regime Pressuring Him To Leave Pakistan",
    "The Reports That Imran Khan Has Died Or Been Killed In Jail Recently Or False",
    "Breaking News The American Prime Minister Donald Trump Is Not Alive"

]

for i, article in enumerate(new_articles):
    cleaned = preprocess_text(article)
    article_vec = vectorizer.transform([cleaned])
    prediction = model.predict(article_vec)[0]
    proba = model.predict_proba(article_vec)[0]

    result = "FAKE NEWS" if prediction == 0 else "REAL NEWS"
    confidence = proba[prediction]

    print(f"\n📰 Article {i+1}:")
    print(f"   {article}")
    print(f"   Prediction: {result}")
    print(f"   Confidence: {confidence:.2%}")

print("\n=========================================")
print("✅ FAKE NEWS DETECTION COMPLETED SUCCESSFULLY!")
print("=========================================")
