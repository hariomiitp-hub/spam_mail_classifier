# Spam Email Classifier

A complete, runnable pipeline that trains and compares **Multinomial Naive
Bayes** and **Linear SVM** classifiers to detect spam emails from their text
content, using TF-IDF features.

## Files

| File | Purpose |
|---|---|
| `dataset.py` | Generates a labeled synthetic corpus of spam/ham emails (350 each) from realistic template fragments, so the project runs offline with no external downloads. |
| `spam_classifier.py` | Preprocessing, TF-IDF vectorization, model training, evaluation, model persistence, and a `predict()` function for new emails. |
| `models/` | Created after training — holds the saved vectorizer and both trained models (`joblib` files). |

## How it works

1. **Data** — `build_dataset()` produces emails labeled `1` (spam) or `0`
   (ham), covering common spam patterns (lottery scams, phishing, fake
   prescriptions, get-rich-quick offers, account-suspension phishing, etc.)
   and typical legitimate work/academic correspondence.
2. **Preprocessing** — lowercases text, strips punctuation, normalizes URLs
   and numbers to placeholder tokens (`url`, `num`), and removes a small
   stopword list.
3. **Feature extraction** — `TfidfVectorizer` with unigrams + bigrams
   (`ngram_range=(1,2)`), capped at 5000 features, `sublinear_tf=True`.
4. **Models**
   - `MultinomialNB(alpha=0.5)` — classic, fast, strong baseline for text.
   - `LinearSVC(C=1.0)` — linear SVM, typically very strong on sparse
     high-dimensional TF-IDF features.
5. **Evaluation** — accuracy, precision, recall, F1, and a confusion matrix
   on a stratified 25% held-out test split. The model with the higher F1 is
   saved as the "best" model for inference.
6. **Inference** — `predict(text)` loads the saved vectorizer + best model
   and classifies a new raw email string, printing a confidence score
   (predicted probability for Naive Bayes, or decision-function margin for
   SVM).

## Running it

```bash
# Train both models, print evaluation metrics, save to models/
python3 spam_classifier.py

# Classify a new email once a model has been trained
python3 spam_classifier.py --predict "Congratulations! You've won a free cruise, click here to claim now!"
```

## Using a real-world dataset instead of synthetic data

The synthetic data here is template-generated so the whole project runs with
zero external dependencies. For production use, swap `build_dataset()` in
`dataset.py` for a loader over a real corpus, for example:

- **SMS Spam Collection** (UCI) — ~5,500 labeled SMS messages, tab-separated
  `label \t message` format.
- **SpamAssassin public corpus** — raw `.eml` files split into `spam/`,
  `easy_ham/`, `hard_ham/` folders (use Python's `email` module to parse
  headers/body).
- **Enron-Spam dataset** — large labeled corpus of real emails.

For any of these, the rest of the pipeline (`preprocess`, `TfidfVectorizer`,
`MultinomialNB`, `LinearSVC`, evaluation, `predict`) works unchanged — you
only need a function that returns `(texts, labels)` in the same shape as
`build_dataset()`.

## Notes on the synthetic demo results

Because the synthetic spam/ham templates are fairly distinct in vocabulary,
both models score at or near 100% accuracy on the held-out split — this is
an artifact of the clean synthetic data, not a claim that real-world spam
detection is this easy. Real email corpora have much more vocabulary overlap
(e.g. legitimate marketing emails vs. spam), so expect precision/recall in
the 90s%, not 100%, and expect to need feature engineering (headers, sender
reputation, URL analysis) beyond body text alone for production-grade
filtering.

## Extending this project

- Add header/metadata features (sender domain, reply-to mismatch, SPF/DKIM
  results) alongside text features.
- Try `HashingVectorizer` for memory-efficient online learning on large
  corpora.
- Add hyperparameter tuning (`GridSearchCV`) over `alpha` (Naive Bayes) and
  `C` (SVM).
- Wrap `predict()` in a small Flask/FastAPI endpoint for real-time filtering.
