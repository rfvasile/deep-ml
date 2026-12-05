import numpy as np


def Swish(x: np.ndarray) -> np.ndarray:
    return x * (1 / (1 + np.exp(-x)))


def SwiGLU(x: np.ndarray) -> np.ndarray:
    """
    Args:
        x: np.ndarray of shape (batch_size, 2d)
    Returns:
        np.ndarray of shape (batch_size, d)
    """

    x1, x2 = np.split(x, 2, axis=-1)
    return x1 * Swish(x2)
