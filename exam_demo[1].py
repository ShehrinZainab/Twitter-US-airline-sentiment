"""Exam demo, Tasks 1-5. Run from the project folder: python exam_demo.py"""
import joblib, nltk, spacy
import pandas as pd
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from preprocess import clean_text

for r in ["punkt", "punkt_tab", "wordnet", "averaged_perceptron_tagger_eng"]:
    nltk.download(r, quiet=True)

text = "Sarah was SO happy when she visited Google in London on Monday!!! https://google.com"

print("\n=== TASK 1: Preprocessing ===")
cleaned = clean_text(text)   # lowercase, regex, punctuation and stop-word removal
tokens = nltk.word_tokenize(cleaned)
lem = WordNetLemmatizer()
pos = {"V": "v", "J": "a", "R": "r"}
print("Original  :", text)
print("Cleaned   :", cleaned)
print("Tokens    :", tokens)
print("Lemmatized:", [lem.lemmatize(w, pos.get(t[0], "n")) for w, t in nltk.pos_tag(tokens)])

print("\n=== TASK 2: BoW and TF-IDF ===")
docs = [clean_text(d) for d in ["I am happy today", "I am not happy", "Today is a sad day"]]
for name, vec in [("Bag of Words", CountVectorizer()), ("TF-IDF", TfidfVectorizer())]:
    m = vec.fit_transform(docs)
    print(f"\n{name}:")
    print(pd.DataFrame(m.toarray(), columns=vec.get_feature_names_out()).round(2).to_string())

print("\n=== TASK 3: POS tagging and NER ===")
doc = spacy.load("en_core_web_sm")(text)   # original text: capitals help NER
for t in doc:
    print(f"{t.text:20}{t.pos_:8}{t.tag_}")
print("\nNamed entities:")
for e in doc.ents:
    print(f"{e.text:20}{e.label_}")

print("\n=== TASK 4: Predictions on new text ===")
model = joblib.load("model/best_model.joblib")
vectorizer = joblib.load("model/vectorizer.joblib")
encoder = joblib.load("model/label_encoder.joblib")
new = ["Great flight, thank you!", "Worst service ever, my bag is lost", "What time is the flight to Boston?"]
pred = encoder.inverse_transform(model.predict(vectorizer.transform([clean_text(t) for t in new])))
for t, p in zip(new, pred):
    print(f"{p:12}<- {t}")

print("\n=== TASK 5: Evaluation on the test set ===")
# same cleaning and split as train.py
df = pd.read_csv("Tweets.csv").dropna(subset=["text", "airline_sentiment"])[["text", "airline_sentiment"]].drop_duplicates()
df = df.drop_duplicates(subset=["text"], keep=False)
df["clean"] = df["text"].apply(clean_text)
df = df[df["clean"].str.strip() != ""]
y = encoder.transform(df["airline_sentiment"])
_, X_test, _, y_test = train_test_split(df["clean"], y, test_size=0.2, random_state=42, stratify=y)
p = model.predict(vectorizer.transform(X_test))
print("Test samples:", len(y_test), "| Accuracy:", round(accuracy_score(y_test, p), 4))
print(classification_report(y_test, p, target_names=encoder.classes_))
print(pd.DataFrame(confusion_matrix(y_test, p), index=encoder.classes_,
                   columns=encoder.classes_).to_string())
