import pandas as pd
import joblib

from configs.config import Config
from src.agent.gru_dqn_agent import GRU_DQN_Agent


def main():

    scaler = joblib.load("data/scaler/scaler.pkl")

    df = pd.read_excel("data/processed/zero_day_dataset.xlsx")

    label_col = [c for c in df.columns if df[c].nunique()==2][0]

    X = df.drop(columns=[label_col]).values

    y = df[label_col].values

    X = scaler.transform(X)

    agent = GRU_DQN_Agent(X.shape[1], Config)

    agent.load(Config.MODEL_PATH)

    preds = agent.predict_batch(X)

    print("Predictions:", preds)


if __name__ == "__main__":
    main()