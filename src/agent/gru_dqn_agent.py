import numpy as np
import random
import collections
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, GRU, Reshape
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2


class GRU_DQN_Agent:

    def __init__(self, state_size, cfg):

        self.state_size = state_size
        self.action_size = cfg.ACTION_SIZE

        self.memory = collections.deque(maxlen=cfg.MEMORY_SIZE)

        self.gamma = cfg.GAMMA

        self.epsilon = cfg.EPSILON
        self.epsilon_min = cfg.EPSILON_MIN
        self.epsilon_decay = cfg.EPSILON_DECAY

        self.batch_size = cfg.BATCH_SIZE
        self.tau = cfg.TAU

        self.model = self._build(cfg)
        self.target_model = self._build(cfg)

        self.target_model.set_weights(self.model.get_weights())

    def _build(self, cfg):

        model = Sequential([

            Dense(64, activation="relu",
                  input_shape=(self.state_size,)),

            Dropout(cfg.DROPOUT_RATE),

            Reshape((1, 64)),

            GRU(cfg.GRU_UNITS_1, return_sequences=True),

            GRU(cfg.GRU_UNITS_2),

            Dense(cfg.DENSE_UNITS, activation="relu",
                  kernel_regularizer=l2(0.01)),

            Dropout(cfg.DROPOUT_RATE),

            Dense(self.action_size, activation="softmax")

        ])

        model.compile(
            optimizer=Adam(cfg.LEARNING_RATE),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

        return model

    def remember(self, state, action, reward, next_state, done):

        self.memory.append(
            (state, action, reward, next_state, done)
        )

    def act(self, state):

        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)

        q = self.model.predict(state.reshape(1, -1), verbose=0)

        return np.argmax(q[0])

    def replay(self):

        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)

        states = np.array([e[0] for e in batch])
        actions = np.array([e[1] for e in batch])
        rewards = np.array([e[2] for e in batch])
        next_states = np.array([e[3] for e in batch])
        dones = np.array([e[4] for e in batch])

        q_current = self.model.predict(states, verbose=0)
        q_next = self.target_model.predict(next_states, verbose=0)

        targets = q_current.copy()

        for i in range(self.batch_size):

            if dones[i]:
                targets[i, actions[i]] = rewards[i]
            else:
                targets[i, actions[i]] = rewards[i] + \
                    self.gamma * np.max(q_next[i])

        self.model.fit(states, targets,
                       epochs=1,
                       verbose=0)

    def save(self, path):
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save_weights(path)

    def load(self, path):

        self.model.load_weights(path)

    def predict_batch(self, X):

        q = self.model.predict(X, verbose=0)

        return np.argmax(q, axis=1)