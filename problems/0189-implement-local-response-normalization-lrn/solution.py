import numpy as np


def local_response_normalization(
    x: np.ndarray, n: int = 5, k: float = 2.0, alpha: float = 1e-4, beta: float = 0.75
) -> np.ndarray:
    """
    Applies Local Response Normalization across the channel dimension.

    Args:
        x: Input tensor of shape (N, C, H, W)
        n: Local window size
        k: Additive constant
        alpha: Scaling parameter
        beta: Exponent parameter

    Returns:
        Normalized tensor of same shape as input.
    """
    h = n // 2
    N, C, H, W = x.shape

    # Square activations
    sq = np.square(x)

    # Build cumulative sum zero-padded prefix table
    csum = np.cumsum(sq, axis=1)
    pad = np.zeros((N, 1, H, W))
    csum = np.concatenate([pad, csum], axis=1)

    # Extract local sum
    idx = np.arange(C)
    lower = np.maximum(0, idx - h)
    upper = np.minimum(C, idx + h + 1)
    # Mental model for this:
    # out[:, i, :, :] = csum[:, upper[i], :, :] for i in 0..C-1
    local_sq_sum = np.take(csum, upper, axis=1) - np.take(csum, lower, axis=1)

    # Compute the determinator
    scale = (k + alpha * local_sq_sum) ** beta

    return np.round(x / scale, 4)
