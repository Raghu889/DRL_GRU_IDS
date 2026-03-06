from configs.config import Config

from src.data.preprocessing import *
from src.data.balancing import *

from src.agent.gru_dqn_agent import GRU_DQN_Agent
from src.training.trainer import train_agent


def main():

    df = load_dataset()

    train_df, zd_df = split_zero_day(df)

    X, y = encode_dataset(train_df)

    X, y = balance_data(X, y)

    agent = GRU_DQN_Agent(X.shape[1], Config)

    train_agent(agent, X, y, Config)

    agent.save(Config.MODEL_PATH)

    print("Model saved to:", Config.MODEL_PATH)


if __name__ == "__main__":
    main()















    