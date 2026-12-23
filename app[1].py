"""
Streamlit app - Airline Tweet Sentiment
Run locally:  streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st
from preprocess import clean_text

st.set_page_config(page_title="Sentiment Classifier", page_icon="🎭", layout="centered")

EMOJI = {"negative": "😠", "neutral": "😐", "positive": "😊"}


@st.cache_resource
def load_artifacts():
    model = joblib.load("model/best_model.joblib")
    vectorizer = joblib.load("model/vectorizer.joblib")
    encoder = joblib.load("model/label_encoder.joblib")
    return model, vectorizer, encoder


model, vectorizer, encoder = load_artifacts()

# ------------------------------------------------------------------ UI
st.title("🎭 Airline Tweet Sentiment Classifier")
st.write("Type a sentence and the model will predict the **sentiment** it expresses.")

with st.sidebar:
    st.header("About")
    st.write("**Task:** Multiclass sentiment classification (3 classes)")
    st.write("**Features:** TF-IDF (unigrams + bigrams)")
    st.write("**Model:** Logistic Regression")
    st.write("**Classes:**")
    st.write(", ".join(encoder.classes_))

examples = {
    "-- choose an example --": "",
    "Positive": "Thank you for the great flight, the crew was amazing!",
    "Negative": "My flight was cancelled and nobody is helping me.",
    "Neutral": "What time does the flight to Boston leave?",
}
choice = st.selectbox("Try an example (optional)", list(examples.keys()))
user_text = st.text_area("Enter your text here:", value=examples[choice], height=140,
                         placeholder="e.g. My bag was lost again")

if st.button("Predict Sentiment", type="primary"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(user_text)
        if not cleaned:
            st.warning("Text has no usable words after cleaning. Please write a longer sentence.")
        else:
            X = vectorizer.transform([cleaned])
            probs = model.predict_proba(X)[0]
            order = probs.argsort()[::-1]
            top = encoder.classes_[order[0]]

            st.success(f"Predicted sentiment: **{top.upper()}** {EMOJI.get(top, '')}")
            st.metric("Confidence", f"{probs[order[0]] * 100:.1f}%")

            st.subheader("Probability of every class")
            prob_df = pd.DataFrame({
                "Sentiment": encoder.classes_[order],
                "Probability": probs[order],
            })
            st.bar_chart(prob_df.set_index("Sentiment"))
            prob_df["Probability"] = (prob_df["Probability"] * 100).round(2).astype(str) + " %"
            st.dataframe(prob_df, hide_index=True, width="stretch")

            with st.expander("Show preprocessed text"):
                st.code(cleaned)
