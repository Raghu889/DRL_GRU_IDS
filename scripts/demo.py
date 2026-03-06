import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

from configs.config import Config
from src.agent.gru_dqn_agent import GRU_DQN_Agent


def preprocess(df):
    label_col = Config.LABEL_COL or [c for c in df.columns if df[c].nunique() == 2][0]

    # Extract y — if only one unique label value (e.g. zero-day dataset is all attacks),
    # LabelEncoder would wrongly map the single class to 0, so we read the raw value directly.
    raw_labels = df[label_col].astype(str).unique()
    if len(raw_labels) == 1:
        # All samples belong to one class; determine if it's attack (1) or normal (0)
        # by checking if the value looks like a positive/attack label
        single_val = raw_labels[0].strip().lower()
        y = np.ones(len(df), dtype=int) if single_val not in ("0", "normal", "benign") else np.zeros(len(df), dtype=int)
    else:
        le = LabelEncoder()
        y = le.fit_transform(df[label_col].astype(str))

    drop_cols = [c for c in [label_col, Config.ATTACK_COL] if c in df.columns]
    X = df.drop(columns=drop_cols).copy()

    for col in X.select_dtypes(include="object").columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    return X.values.astype(np.float32), y


def print_metrics(title, y, preds):
    print(f"\n{'=' * 10} {title} {'=' * 10}")
    print(f"Total samples     : {len(y)}")
    print(f"Actual attacks    : {y.sum()} | Normal: {(y == 0).sum()}")
    print(f"Predicted attacks : {preds.sum()} | Normal: {(preds == 0).sum()}")

    print("\n---------- Core Metrics ----------")
    print(f"Accuracy  : {accuracy_score(y, preds):.4f}")
    print(f"Precision : {precision_score(y, preds, zero_division=0):.4f}")
    print(f"Recall    : {recall_score(y, preds, zero_division=0):.4f}")
    print(f"F1 Score  : {f1_score(y, preds, zero_division=0):.4f}")

    cm = confusion_matrix(y, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    print("\n---------- Confusion Matrix ----------")
    print(f"              Predicted Normal  Predicted Attack")
    print(f"Actual Normal       {tn:<10}   {fp}")
    print(f"Actual Attack       {fn:<10}   {tp}")

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    print("\n---------- Detection Rates ----------")
    print(f"Detection Rate (TPR/Recall): {tp / (tp + fn):.4f}" if (tp + fn) > 0 else "Detection Rate: N/A")
    print(f"False Positive Rate        : {fpr:.4f}")
    print(f"False Negative Rate        : {fnr:.4f}")

    print("\n---------- Classification Report ----------")
    print(classification_report(y, preds, target_names=["Normal", "Attack"], zero_division=0))


def main():

    scaler = joblib.load("data/scaler/scaler.pkl")

    # --- Train dataset ---
    train_df = pd.read_csv("data/processed/train_dataset.csv")
    X_train, y_train = preprocess(train_df)
    X_train = scaler.transform(X_train)

    # --- Zero-day dataset ---
    zd_df = pd.read_excel("data/processed/zero_day_dataset.xlsx")
    X_zd, y_zd = preprocess(zd_df)
    X_zd = scaler.transform(X_zd)

    agent = GRU_DQN_Agent(X_train.shape[1], Config)
    agent.load(Config.MODEL_PATH)

    preds_train = agent.predict_batch(X_train)
    preds_zd = agent.predict_batch(X_zd)

    print_metrics("Train Dataset Results", y_train, preds_train)
    print_metrics("Zero-Day Dataset Results", y_zd, preds_zd)


if __name__ == "__main__":
    main()