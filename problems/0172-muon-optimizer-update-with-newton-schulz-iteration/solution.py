import numpy as np


def newtonschulz5(G: np.ndarray, steps=5, eps=1e-7) -> np.ndarray:
    """
    Apply the Newton-Schulz (quintic) iteration for 5 steps to matrix G.
    Args:
        G: 2D NumPy array
        steps: Number of iteration steps (default 5)
        eps: Small constant for stability
    Returns:
        Matrix after Newton-Schulz iteration
    """
    H, W = G.shape
    if H > W:
        G = G.T

    X = G / (np.linalg.norm(G, ord="fro") + eps)

    a = 3.4445
    b = -4.7750
    c = 2.0315
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X

    if H > W:
        X = X.T

    return X


def muon_update(theta: np.ndarray, grad: np.ndarray, B: np.ndarray, mu: float, lr: float) -> tuple:
    """
    Performs one Muon optimizer update. Returns the updated parameter, new B, and the preconditioned update.
    Args:
        theta: Parameter matrix (2D NumPy array)
        grad: Gradient matrix (same shape)
        B: Previous B matrix (momentum)
        mu: Momentum factor (0 <= mu < 1)
        lr: Learning rate (step size)
    Returns:
        theta: Updated parameter matrix
        B: Updated B matrix
        O: Preconditioned update
    """

    # Step 1: Compute B_t
    B = mu * B + grad
    assert grad.all() == B.all(), "Gradient and B must have the same shape."

    # Step 2: Precondition with Newton-Schulz5
    O = newtonschulz5(B)

    # Step 3: Update theta
    theta = theta - lr * O

    return theta, B, O
