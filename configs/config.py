class Config:

    # Dataset
    DATASET_PATH = "data/raw/dataset.csv"

    LABEL_COL = "Label"
    ATTACK_COL = "Attack"

    # Zero-day attacks (editable)
    ZERO_DAY_ATTACKS = ["scanning"]

    DROP_COLS = [
        "L4_SRC_PORT",
        "DNS_QUERY_ID",
        "DNS_QUERY_TYPE",
        "DNS_TTL_ANSWER",
        "FTP_COMMAND_RET_CODE",
        "DURATION_IN",
        "DURATION_OUT"
    ]

    # Training
    TEST_SIZE = 0.2
    RANDOM_STATE = 42

    # RL Hyperparameters
    LEARNING_RATE = 0.001
    GAMMA = 0.97
    BATCH_SIZE = 128
    MEMORY_SIZE = 3000
    EPSILON = 1.0
    EPSILON_MIN = 0.05
    EPSILON_DECAY = 0.99
    EPISODES = 20
    STEPS_PER_EP = 500

    ACTION_SIZE = 2

    # Network
    GRU_UNITS_1 = 64
    GRU_UNITS_2 = 32
    DENSE_UNITS = 32
    DROPOUT_RATE = 0.2
    TAU = 0.01

    # Balancing
    BALANCE_METHOD = "smote"

    # Model save path
    MODEL_PATH = "models/gru_dqn.weights.h5"