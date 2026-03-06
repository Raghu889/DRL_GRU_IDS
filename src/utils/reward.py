def compute_reward(action, true_label):

    if action == true_label:
        return 1.0

    elif true_label == 1 and action == 0:
        return -2.0

    else:
        return -1.0