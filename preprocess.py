"""Shared text-cleaning function (used by BOTH train.py and app.py so they never differ)."""
import re

# Negations (not, no, never, don't ...) are deliberately KEPT:
# "not happy" must not become "happy".
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "at", "by", "for", "with", "about",
    "to", "from", "in", "on", "is", "are", "was", "were", "be", "been", "being", "am",
    "it", "its", "this", "that", "these", "those", "as", "so", "than", "then", "there",
    "do", "does", "did", "have", "has", "had", "will", "would", "can", "could", "just",
}


def clean_text(text: str) -> str:
    text = str(text).lower()                          # 1. lowercase
    text = re.sub(r"http\S+|www\.\S+", " ", text)     # 2. remove URLs
    text = re.sub(r"@\w+|#", " ", text)               # 3. remove mentions / hashtag symbol
    text = re.sub(r"<.*?>", " ", text)                # 4. remove HTML tags
    text = re.sub(r"[^a-z\s']", " ", text)            # 5. remove digits, punctuation, emojis
    text = re.sub(r"'", "", text)                     # 6. remove apostrophes
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]  # 7. stopwords
    return " ".join(tokens)
