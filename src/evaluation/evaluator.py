from sklearn.metrics import accuracy_score, classification_report


def evaluate(agent, X, y):

    preds = agent.predict_batch(X)

    print("Accuracy:", accuracy_score(y, preds))

    print(classification_report(y, preds))