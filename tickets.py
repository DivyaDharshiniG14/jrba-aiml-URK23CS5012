"""NLP support-ticket classification for Malligai Fibernet."""

from pathlib import Path
import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]


def clean_text(text):
    """Lowercase text, keep only a-z/0-9/spaces, and collapse extra whitespace."""
    cleaned = re.sub(r"[^a-z0-9 ]", " ", str(text).lower())
    return re.sub(r" +", " ", cleaned).strip()


def build_text_model():
    """Build the TF-IDF + Multinomial Naive Bayes ticket classification pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2),
        )),
        ("nb", MultinomialNB(alpha=0.1)),
    ])


# AI-assisted (Antigravity), checked by me
def train_and_evaluate(df):
    """Train on 75% stratified split and return model, metrics, X_test, y_test."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42,
    )
    model = build_text_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 3),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 3),
    }
    return model, metrics, X_test, y_test


# AI-assisted (Antigravity), checked by me
def top_words(model, category, n=5):
    """Return top n n-grams for category by MultinomialNB log probability."""
    tfidf = model.named_steps["tfidf"]
    nb = model.named_steps["nb"]
    class_idx = list(nb.classes_).index(category)
    scores = nb.feature_log_prob_[class_idx]
    features = tfidf.get_feature_names_out()
    ranked = sorted(zip(features, scores), key=lambda item: (-item[1], item[0]))
    return [word for word, _ in ranked[:n]]


# AI-assisted (Antigravity), checked by me
def predict_ticket(model, text, min_confidence=0.5):
    """Predict category and confidence; return 'needs_human' below threshold."""
    probs = model.predict_proba([text])[0]
    best_idx = int(probs.argmax())
    best_prob = round(float(probs[best_idx]), 2)
    category = str(model.classes_[best_idx])
    if probs[best_idx] < min_confidence:
        return "needs_human", best_prob
    return category, best_prob


# AI-assisted (Antigravity), checked by me
def main(argv=None):
    """Train ticket classifier on data/tickets.csv and classify CLI input text."""
    args = sys.argv[1:] if argv is None else list(argv)
    text = " ".join(args).strip()
    if not text:
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1

    data_path = Path("data/tickets.csv")
    df = pd.read_csv(data_path)
    model = build_text_model()
    model.fit(df["text"], df["category"])

    category, prob = predict_ticket(model, text)
    if category == "needs_human":
        print(f"needs_human ({prob:.2f}) - send to a support agent")
    else:
        print(f"{category} ({prob:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
