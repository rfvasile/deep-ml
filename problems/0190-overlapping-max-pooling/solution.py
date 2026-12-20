import numpy as np


def overlapping_max_pool2d(x: np.ndarray, kernel_size: int = 3, stride: int = 2) -> np.ndarray:
    """
    Applies overlapping max pooling to a 4D tensor (N, C, H, W).
    Uses ceil mode for output dimensions (allows partial windows at boundaries).

    Args:
        x: Input array of shape (N, C, H, W)
        kernel_size: Size of pooling window (int)
        stride: Stride between pooling windows (int), must be < kernel_size

    Returns:
        A 4D tensor after overlapping pooling with ceil mode.
    """
    N, C, H, W = x.shape
    k_size = kernel_size

    out_h = (np.ceil((H - k_size) / stride) + 1).astype(int)
    out_w = (np.ceil((W - k_size) / stride) + 1).astype(int)
    out = np.zeros((N, C, out_h, out_w))
    for n in range(N):
        for c in range(C):
            for i in range(out_h):
                for j in range(out_w):
                    idx_w = i * stride
                    idx_h = j * stride
                    inp = x[n, c, idx_w : idx_w + k_size, idx_h : idx_h + k_size]
                    out[n, c, i, j] = inp.max()

    return out
