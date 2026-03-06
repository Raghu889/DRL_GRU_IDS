import pandas as pd
from configs.config import Config

INPUT_PATH  = "data/raw/random_10k_sample.csv"
OUTPUT_PATH = "data/processed/test_samples.csv"

# Number of samples per class to extract
SAMPLES_PER_CLASS = 500


def main():
    df = pd.read_csv(INPUT_PATH)

    # Group by Attack type for diverse, representative samples
    group_col = Config.ATTACK_COL if Config.ATTACK_COL and Config.ATTACK_COL in df.columns else Config.LABEL_COL

    # Exclude zero-day attacks so test samples don't overlap with zero-day evaluation
    df = df[~df[group_col].isin(Config.ZERO_DAY_ATTACKS)].reset_index(drop=True)

    print(f"Total rows (zero-day excluded): {len(df)}")
    print(f"Distribution by '{group_col}':\n{df[group_col].value_counts()}\n")

    # Stratified sample — equal samples from each attack/class group
    groups = [
        grp.sample(n=min(SAMPLES_PER_CLASS, len(grp)), random_state=Config.RANDOM_STATE)
        for _, grp in df.groupby(group_col)
    ]
    sampled = pd.concat(groups).reset_index(drop=True)

    sampled.to_csv(OUTPUT_PATH, index=False)

    print(f"Extracted {len(sampled)} samples -> {OUTPUT_PATH}")
    print(f"Sample distribution:\n{sampled[group_col].value_counts()}")


if __name__ == "__main__":
    main()
