import numpy as np


def relu(x: np.ndarray):
    return np.where(x > 0, x, 0)


def ffn(
    x: list[float],
    W1: list[list[float]],
    b1: list[float],
    W2: list[list[float]],
    b2: list[float],
    dropout_p: float = 0.1,
    seed: int = 42,
) -> list[float]:
    """
    Implement a position-wise feed-forward block with residual and dropout.

    Args:
        x: input vector
        W1, b1: first linear layer parameters
        W2, b2: second linear layer parameters
        dropout_p: dropout probability
        seed: random seed for reproducibility

    Returns:
        Output vector after FFN block (rounded to 4 decimals)
    """
    _x = np.array(x).reshape(1, -1)
    _W1 = np.array(W1)
    _b1 = np.array(b1)
    _W2 = np.array(W2)
    _b2 = np.array(b2)

    z = _x @ _W1.mT + _b1
    h = relu(z)

    y = h @ _W2.mT + _b2
    np.random.seed(seed)
    mask = np.random.rand(y.shape[0] * y.shape[1])
    mask = np.where(mask > dropout_p, 1.0, 0.0)
    y = y * mask * 1 / (1 - dropout_p)
    return y + x
