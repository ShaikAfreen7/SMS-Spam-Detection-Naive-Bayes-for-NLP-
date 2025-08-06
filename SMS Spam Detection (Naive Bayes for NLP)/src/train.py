import argparse, os, json
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB, BernoulliNB
from sklearn.metrics import make_scorer, f1_score
from sklearn.base import BaseEstimator
from joblib import dump


def _jsonable_params(params: dict) -> dict:
    """
    Converts sklearn estimator objects in params to strings for JSON serialization.
    """
    out = {}
    for k, v in params.items():
        if isinstance(v, BaseEstimator):
            out[k] = v.__class__.__name__   # e.g. BernoulliNB
        else:
            try:
                json.dumps(v)
                out[k] = v
            except TypeError:
                out[k] = str(v)
    return out


def main(args):
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df = pd.read_csv("data/processed/train.csv")
    X_train = train_df['text'].values
    y_train = train_df['label'].values

    pipe = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english')),
        ('clf', MultinomialNB())
    ])

    param_grid = [
        {
            'tfidf__ngram_range': [(1, 1), (1, 2)],
            'tfidf__min_df': [1, 2, 5],
            'clf': [MultinomialNB()],
            'clf__alpha': [0.1, 0.5, 1.0]
        },
        {
            'tfidf__ngram_range': [(1, 1), (1, 2)],
            'tfidf__min_df': [1, 2, 5],
            'clf': [ComplementNB()],
            'clf__alpha': [0.1, 0.5, 1.0]
        },
        {
            'tfidf__ngram_range': [(1, 1), (1, 2)],
            'tfidf__min_df': [1, 2, 5],
            'clf': [BernoulliNB()],
            'clf__alpha': [0.1, 0.5, 1.0],
            'tfidf__binary': [True]   # Bernoulli pairs well with binary features
        }
    ]

    scorer = make_scorer(f1_score, pos_label=1)
    cv = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=42)

    gs = GridSearchCV(
        pipe,
        param_grid=param_grid,
        cv=cv,
        n_jobs=-1,
        scoring=scorer,
        verbose=1
    )
    gs.fit(X_train, y_train)

    # Save best model
    best_model = gs.best_estimator_
    dump(best_model, "models/best_model.joblib")

    # Convert best_params for JSON
    best_params_jsonable = _jsonable_params(gs.best_params_)

    # Save full CV results to CSV for reference
    cv_df = pd.DataFrame(gs.cv_results_)
    cv_df.to_csv("reports/gridsearch_results.csv", index=False)

    # Save results
    results = {
        "best_params": best_params_jsonable,
        "best_f1": float(gs.best_score_),
        "cv_folds": args.cv
    }
    with open("reports/metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Best params:", best_params_jsonable)
    print("Best CV F1:", gs.best_score_)
    print("Saved model to models/best_model.joblib and metrics to reports/metrics.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--scorer", type=str, default="f1")
    args = parser.parse_args()
    main(args)
