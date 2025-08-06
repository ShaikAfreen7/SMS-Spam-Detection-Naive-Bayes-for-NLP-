import argparse
import os
import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_standardize(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1")  # Kaggle file often latin-1
    # Try to identify label/text columns
    cols = {c.lower(): c for c in df.columns}
    label_col = None
    text_col = None
    # Common cases: 'v1' (label), 'v2' (text) OR 'label','text'
    if 'v1' in cols and 'v2' in cols:
        label_col, text_col = cols['v1'], cols['v2']
    elif 'label' in cols and 'text' in cols:
        label_col, text_col = cols['label'], cols['text']
    else:
        # Try best guess: first two columns
        label_col, text_col = df.columns[0], df.columns[1]
    df = df[[label_col, text_col]].rename(columns={label_col: 'label', text_col: 'text'})
    # Normalize labels
    df['label'] = df['label'].str.lower().map({'ham': 0, 'spam': 1}).fillna(df['label'])
    # Drop NA and cast text to string
    df = df.dropna(subset=['text']).copy()
    df['text'] = df['text'].astype(str)
    return df

def main(args):
    os.makedirs("data/processed", exist_ok=True)
    df = load_and_standardize(args.input)

    # If labels are still strings not in {0,1}, try to coerce
    if df['label'].dtype == object:
        # map any variant of 'ham'/'spam'
        df['label'] = df['label'].astype(str).str.lower().map({'ham': 0, 'spam': 1})
    # Keep only rows with valid labels {0,1}
    df = df[df['label'].isin([0,1])].copy()

    train_df, test_df = train_test_split(
        df, test_size=args.test_size, random_state=args.random_state, stratify=df['label']
    )

    train_df.to_csv("data/processed/train.csv", index=False)
    test_df.to_csv("data/processed/test.csv", index=False)
    print("Saved data/processed/train.csv and data/processed/test.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to raw SMS Spam CSV (e.g., data/raw/sms_spam.csv)")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    main(args)
