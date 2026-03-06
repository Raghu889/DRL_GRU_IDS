import numpy as np
import random
from src.utils.reward import compute_reward


def train_agent(agent, X, y, cfg):

    n = len(X)

    for ep in range(cfg.EPISODES):

        idx = np.random.choice(n,
                               size=cfg.STEPS_PER_EP,
                               replace=False)

        for i in idx:

            state = X[i]

            action = agent.act(state)

            reward = compute_reward(action, y[i])

            next_state = X[(i+1) % n]

            done = False

            agent.remember(state,
                           action,
                           reward,
                           next_state,
                           done)

            agent.replay()

        print(f"Episode {ep+1}/{cfg.EPISODES}")

        agent.save(cfg.MODEL_PATH)