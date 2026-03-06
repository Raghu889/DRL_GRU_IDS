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
    # Derive binary label:
    # If a dedicated Label column exists, use it.
    # Otherwise derive from Attack column: Benign=0, anything else=1.
    if Config.LABEL_COL and Config.LABEL_COL in df.columns:
        raw_labels = df[Config.LABEL_COL].astype(str).unique()
        if len(raw_labels) == 1:
            single_val = raw_labels[0].strip().lower()
            y = np.ones(len(df), dtype=int) if single_val not in ("0", "normal", "benign") else np.zeros(len(df), dtype=int)
        else:
            le = LabelEncoder()
            y = le.fit_transform(df[Config.LABEL_COL].astype(str))
    elif Config.ATTACK_COL and Config.ATTACK_COL in df.columns:
        y = (df[Config.ATTACK_COL].str.strip().str.lower() != "benign").astype(int).values
    else:
        raise ValueError("No label or attack column found in dataframe.")

    drop_cols = [c for c in Config.DROP_COLS + [Config.LABEL_COL, Config.ATTACK_COL] if c and c in df.columns]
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

    # --- Test samples ---
    test_df = pd.read_csv("data/processed/test_samples.csv")
    X_test, y_test = preprocess(test_df)
    X_test = scaler.transform(X_test)

    # --- Zero-day dataset ---
    zd_df = pd.read_excel("data/processed/zero_day_dataset.xlsx")
    X_zd, y_zd = preprocess(zd_df)
    X_zd = scaler.transform(X_zd)

    agent = GRU_DQN_Agent(X_test.shape[1], Config)
    agent.load(Config.MODEL_PATH)

    preds_test = agent.predict_batch(X_test)
    preds_zd = agent.predict_batch(X_zd)

    print_metrics("Test Samples Results", y_test, preds_test)
    print_metrics("Zero-Day Dataset Results", y_zd, preds_zd)


if __name__ == "__main__":
    main()