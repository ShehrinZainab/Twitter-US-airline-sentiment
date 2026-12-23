"""
NLP Semester Project - Airline Tweet Sentiment (Multiclass)
Run:  python train.py
Outputs: model/best_model.joblib, model/vectorizer.joblib, model/label_encoder.joblib,
         results/model_comparison.csv, results/classification_report_*.txt,
         results/confusion_matrix_*.png, results/class_distribution.png
"""
import os
import re
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from preprocess import clean_text
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

DATA_PATH = "Tweets.csv"
TEXT_COL, TARGET_COL = "text", "airline_sentiment"
os.makedirs("model", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------------- 1. LOAD
df = pd.read_csv(DATA_PATH)[[TEXT_COL, TARGET_COL]]
print("Shape:", df.shape)
print(df.info())
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("Duplicate texts:", df[TEXT_COL].duplicated().sum())
print("\nClass distribution:\n", df[TARGET_COL].value_counts())

plt.figure(figsize=(9, 5))
sns.countplot(y=TARGET_COL, data=df, order=df[TARGET_COL].value_counts().index)
plt.title("Class Distribution (before cleaning)")
plt.tight_layout()
plt.savefig("results/class_distribution.png", dpi=150)
plt.close()

# ---------------------------------------------------------------- 2. CLEAN DATA
df = df.dropna(subset=[TEXT_COL, TARGET_COL])
df = df.drop_duplicates()                       # exact duplicate rows
df = df.drop_duplicates(subset=[TEXT_COL], keep=False)  # same text, conflicting labels -> drop all
print("\nShape after removing duplicates/conflicts:", df.shape)

# ---------------------------------------------------------------- 3. PREPROCESS
df["clean_text"] = df[TEXT_COL].apply(clean_text)
df = df[df["clean_text"].str.strip() != ""]
print("Shape after preprocessing:", df.shape)
print(df[[TEXT_COL, "clean_text"]].head())

# ---------------------------------------------------------------- 4. SPLIT + ENCODE
le = LabelEncoder()
y = le.fit_transform(df[TARGET_COL])
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], y, test_size=0.2, random_state=42, stratify=y)
print("\nTrain:", len(X_train), " Test:", len(X_test))

# ---------------------------------------------------------------- 5. TF-IDF
vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, min_df=2, sublinear_tf=True)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
print("TF-IDF matrix:", X_train_vec.shape)

# ---------------------------------------------------------------- 6. MODELS
models = {
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.3),
    "Logistic Regression": LogisticRegression(max_iter=1000, C=5, solver="lbfgs"),
    "Linear SVM": LinearSVC(C=0.5),
}

rows, trained = [], {}
for name, model in models.items():
    print(f"\nTraining {name} ...")
    model.fit(X_train_vec, y_train)
    pred = model.predict(X_test_vec)
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision (weighted)": precision_score(y_test, pred, average="weighted", zero_division=0),
        "Recall (weighted)": recall_score(y_test, pred, average="weighted", zero_division=0),
        "F1 (weighted)": f1_score(y_test, pred, average="weighted", zero_division=0),
        "F1 (macro)": f1_score(y_test, pred, average="macro", zero_division=0),
    })
    trained[name] = model
    report = classification_report(y_test, pred, target_names=le.classes_, zero_division=0)
    print(report)
    tag = name.replace(" ", "_")
    with open(f"results/classification_report_{tag}.txt", "w") as f:
        f.write(report)

    cm = confusion_matrix(y_test, pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"results/confusion_matrix_{tag}.png", dpi=150)
    plt.close()

results = pd.DataFrame(rows).sort_values("F1 (weighted)", ascending=False)
results.to_csv("results/model_comparison.csv", index=False)
print("\n=== MODEL COMPARISON ===\n", results.round(4).to_string(index=False))

# ---------------------------------------------------------------- 7. SAVE
# The Streamlit app shows probabilities, so the saved model must support predict_proba.
# Choose the best model among those that support it (NB, Logistic Regression).
prob_models = results[results["Model"] != "Linear SVM"]
best_name = prob_models.iloc[0]["Model"]
print("\nBest overall:", results.iloc[0]["Model"], "| Saved for the app (has probabilities):", best_name)
joblib.dump(trained[best_name], "model/best_model.joblib")
joblib.dump(vectorizer, "model/vectorizer.joblib")
joblib.dump(le, "model/label_encoder.joblib")
print("Saved model, vectorizer and label encoder in /model")
