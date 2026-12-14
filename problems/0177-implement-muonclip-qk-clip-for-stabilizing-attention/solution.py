import numpy as np


def muonclip_qk_clip(W_q: np.ndarray, W_k: np.ndarray, x: np.ndarray, t: float, alpha: float = 0.5, eps: float = 1e-7):
    """
    Apply MuonClip qk-clip to (W_q, W_k).

    Args:
        W_q: (d_head, d_model) query projection weights
        W_k: (d_head, d_model) key  projection weights
        x: (batch, seq, d_model) input features
        t: threshold for max QK score (after 1/sqrt(d_head) scaling)
        alpha: fraction of rescaling applied to W_q (remainder to W_k)
        eps: small epsilon to avoid division by zero

    Returns:
        W_q_new (list[list[float]]), W_k_new (list[list[float]]), clipped (bool), max_post (float rounded to 4 dp)
    """
    W_q = np.array(W_q)
    W_k = np.array(W_k)
    q = x @ W_q.T  # (batch, seq, d_head)
    k = x @ W_k.T  # (batch, seq, d_head)

    scores = q @ k.mT / np.sqrt(W_q.shape[0])

    M = np.max(scores)
    if M > t:
        nu = np.min(t / (M + eps))
        W_q = W_q * nu**alpha
        W_k = W_k * nu ** (1 - alpha)

        scores_new = (x @ W_q.T) @ (x @ W_k.T).transpose(0, 2, 1) / np.sqrt(W_q.shape[0])
        return W_q.round(4).tolist(), W_k.round(4).tolist(), True, round(float(np.max(scores_new)), 4)

    return W_q.round(4).tolist(), W_k.round(4).tolist(), False, round(float(np.max(scores)), 4)
