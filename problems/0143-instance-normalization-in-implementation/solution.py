import numpy as np


def instance_normalization(X: np.ndarray, gamma: np.ndarray, beta: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    """
    Perform Instance Normalization over a 4D tensor X of shape (B, C, H, W).
    gamma: scale parameter of shape (C,)
    beta: shift parameter of shape (C,)
    epsilon: small value for numerical stability
    Returns: normalized array of same shape as X
    """
    B, C, H, W = X.shape
    mean = X.sum(axis=(2, 3), keepdims=True) / (H * W)
    variance = np.sum((X - mean) ** 2, axis=(2, 3), keepdims=True) / (H * W)
    norm = (X - mean) / (np.sqrt(variance + epsilon))
    assert norm.ndim == 4
    y = gamma * norm + beta
    return y
