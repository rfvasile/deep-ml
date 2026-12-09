import numpy as np


def thanksgiving_dish_predictor(preference_scores: list[float]) -> list[float]:
    """
    Predict the probability of choosing each Thanksgiving dish using softmax.

    Args:
        preference_scores: List of preference scores for each dish
        (e.g., [turkey_score, stuffing_score, cranberry_score, pie_score])

    Returns:
        List of probabilities for each dish
    """
    array = np.array(preference_scores)
    exp = array - np.max(array)
    return np.exp(exp) / np.sum(np.exp(exp))

