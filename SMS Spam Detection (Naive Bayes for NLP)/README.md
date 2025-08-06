##  .\.venv\Scripts\Activate
python -m uvicorn app.main:app --reload



# SMS Spam Detection — Naive Bayes (End‑to‑End, VS Code Ready)

A complete supervised ML project using **Naive Bayes** on the Kaggle dataset **"SMS Spam Collection"**.
Download the dataset from Kaggle and place it at `data/raw/sms_spam.csv`.

Typical Kaggle files come as `spam.csv`, or columns named `v1` (label) and `v2` (text). The prep script auto‑detects and renames them to `label` and `text`.

## Goal
Train and evaluate **MultinomialNB / ComplementNB / BernoulliNB** with TF‑IDF features, then serve predictions via **FastAPI** with a simple web UI (textarea or CSV upload).

## Stack
- Python 3.9+
- scikit‑learn (TfidfVectorizer, NB models, GridSearchCV)
- FastAPI + Uvicorn
- Matplotlib (ROC/PR curves), joblib, pandas, numpy

## Structure
