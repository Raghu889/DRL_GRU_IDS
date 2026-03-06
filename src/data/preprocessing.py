import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
from configs.config import Config


def load_dataset():
    """
    Loads dataset and removes unwanted columns.
    """

    df = pd.read_csv(Config.DATASET_PATH)

    print("Dataset loaded")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    # Drop unnecessary columns if present
    drop_cols = [c for c in Config.DROP_COLS if c in df.columns]

    if drop_cols:
        df.drop(columns=drop_cols, inplace=True)
        print("Dropped columns:", drop_cols)

    return df


def split_zero_day(df):
    """
    Removes selected attack types from training
    and stores them for zero-day evaluation.
    """

    # If attack column is missing skip
    if Config.ATTACK_COL is None or Config.ATTACK_COL not in df.columns:
        print("Attack column not found. Skipping zero-day split.")
        return df, None

    print("\nAvailable attack types:")
    print(df[Config.ATTACK_COL].unique())

    mask = df[Config.ATTACK_COL].isin(Config.ZERO_DAY_ATTACKS)

    zero_day_df = df[mask].copy()
    train_df = df[~mask].copy()

    print("\nZero-day attacks removed:", Config.ZERO_DAY_ATTACKS)
    print("Zero-day samples:", len(zero_day_df))
    print("Training samples:", len(train_df))

    # Save datasets
    zero_day_df.to_excel(
        "data/processed/zero_day_dataset.xlsx",
        index=False
    )

    train_df.to_csv(
        "data/processed/train_dataset.csv",
        index=False
    )

    return train_df, zero_day_df


def encode_dataset(df):
    """
    Encodes categorical columns and scales features.
    """

    label_col = Config.LABEL_COL

    # Auto detect label column if not specified
    if label_col is None:
        for c in df.columns:
            if df[c].nunique() == 2:
                label_col = c
                print("Detected label column:", label_col)
                break

    if label_col not in df.columns:
        raise ValueError("Label column not found in dataset")

    # Encode label column
    le = LabelEncoder()
    df[label_col] = le.fit_transform(df[label_col].astype(str))

    # Encode categorical columns (excluding attack column)
    for col in df.select_dtypes(include="object").columns:

        if col not in [label_col, Config.ATTACK_COL]:
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    # Drop label and attack columns from features
    drop_cols = [label_col]

    if Config.ATTACK_COL in df.columns:
        drop_cols.append(Config.ATTACK_COL)

    X = df.drop(columns=drop_cols).values.astype(np.float32)
    y = df[label_col].values.astype(int)

    print("\nFeature matrix shape:", X.shape)

    # Normalize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Save scaler for inference
    joblib.dump(scaler, "data/scaler/scaler.pkl")

    print("Scaler saved to data/scaler/scaler.pkl")

    return X, y