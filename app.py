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
        model = joblib.load("best_model[1]")
    vectorizer = joblib.load("vectorizer[1]")
    encoder = joblib.load("label_encoder[1]")
    return model, vectorizer, encoder


model, vectorizer, encoder = load_artifacts()

# ------------------------------------------------------------------ UI
st.title("🎭 Airline Twee
