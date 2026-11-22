from .retrieval import evaluate

def evaluate_cross_action(samples, features):
    return evaluate(samples, features, cross_action=True)
