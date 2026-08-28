"""
End-to-end spam email classifier.

Run ``python spam_classifier.py`` to train and evaluate both models, or run
``python spam_classifier.py --predict "..."`` after training to classify text.
"""

import argparse
import re
import string
import sys
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from dataset import build_dataset

MODEL_DIR = Path(__file__).resolve().parent / "models"
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be", "been",
    "to", "of", "in", "on", "for", "with", "at", "by", "from", "up", "about", "into",
    "over", "after", "this", "that", "these", "those", "it", "its", "as", "your",
    "you", "i", "we", "our", "will", "can", "if", "so", "just", "not", "have", "has",
    "do", "does", "did", "my", "me", "he", "she", "they", "them", "his", "her",
}


def preprocess(text: str) -> str:
    """Lowercase text, normalize links/numbers, and remove light stopwords."""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " url ", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), " ", text)
    text = re.sub(r"\d+", " num ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [token for token in text.split() if token not in STOPWORDS and len(token) > 1]
    return " ".join(tokens)


def evaluate(name, model, X_test, y_test):
    """Print and return standard binary classification metrics."""
    predictions = model.predict(X_test)
    metrics = {
        "name": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
    }

    print(f"\n=== {name} ===")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}  (of emails flagged spam, how many really were)")
    print(f"Recall   : {metrics['recall']:.4f}  (of actual spam, how many were caught)")
    print(f"F1 score : {metrics['f1']:.4f}")
    print("Confusion matrix [[TN FP] [FN TP]]:")
    print(confusion_matrix(y_test, predictions))
    print(classification_report(y_test, predictions, target_names=["ham", "spam"], zero_division=0))
    return metrics


def train_and_evaluate():
    """Train both models, evaluate them, and persist all inference artifacts."""
    print("Building dataset...")
    texts, labels = build_dataset(n_spam=350, n_ham=350)
    print(f"Total emails: {len(texts)}  (spam={sum(labels)}, ham={len(labels) - sum(labels)})")

    print("Preprocessing text...")
    clean_texts = [preprocess(text) for text in texts]
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        clean_texts, labels, test_size=0.25, random_state=42, stratify=labels
    )

    print("Vectorizing with TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)

    print("Training Multinomial Naive Bayes...")
    naive_bayes = MultinomialNB(alpha=0.5).fit(X_train, y_train)
    print("Training Linear SVM...")
    svm = LinearSVC(C=1.0, random_state=42).fit(X_train, y_train)

    results = [
        evaluate("Multinomial Naive Bayes", naive_bayes, X_test, y_test),
        evaluate("Linear SVM", svm, X_test, y_test),
    ]
    best = max(results, key=lambda result: result["f1"])
    best_model = naive_bayes if best["name"].startswith("Multinomial") else svm
    print(f"\nBest model by F1 score: {best['name']} (F1={best['f1']:.4f})")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, MODEL_DIR / "vectorizer.joblib")
    joblib.dump(naive_bayes, MODEL_DIR / "naive_bayes.joblib")
    joblib.dump(svm, MODEL_DIR / "svm.joblib")
    joblib.dump(best["name"], MODEL_DIR / "best_model_name.joblib")
    print(f"\nSaved vectorizer + models to '{MODEL_DIR}'")
    return vectorizer, naive_bayes, svm, results


def load_artifacts():
    """Load the vectorizer and model selected during training."""
    vectorizer = joblib.load(MODEL_DIR / "vectorizer.joblib")
    best_name = joblib.load(MODEL_DIR / "best_model_name.joblib")
    model_filename = "naive_bayes.joblib" if best_name.startswith("Multinomial") else "svm.joblib"
    model = joblib.load(MODEL_DIR / model_filename)
    return vectorizer, model, best_name


def predict(text: str):
    """Classify one raw email and print its label plus model confidence signal."""
    vectorizer, model, model_name = load_artifacts()
    clean = preprocess(text)
    if not clean:
        raise ValueError("Email text must contain at least one usable word.")

    vector = vectorizer.transform([clean])
    prediction = model.predict(vector)[0]
    label = "SPAM" if prediction == 1 else "HAM (not spam)"

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(vector)[0]
        confidence = f" (confidence: {max(probabilities):.2%})"
    else:
        score = model.decision_function(vector)[0]
        confidence = f" (decision score: {score:.3f}, further from 0 = more confident)"

    print(f"Model used : {model_name}")
    print(f"Prediction : {label}{confidence}")
    return label


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Spam email classifier")
    parser.add_argument("--predict", help="Classify one email instead of retraining")
    args = parser.parse_args()

    if args.predict is not None:
        try:
            predict(args.predict)
        except FileNotFoundError:
            print("No trained model found - run without --predict first to train the model.")
            sys.exit(1)
        except ValueError as error:
            print(f"Invalid email: {error}")
            sys.exit(2)
    else:
        train_and_evaluate()
