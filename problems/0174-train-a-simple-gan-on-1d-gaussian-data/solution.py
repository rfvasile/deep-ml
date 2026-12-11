import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, x, np.zeros_like(x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


class Discriminator:
    def __init__(self, hidden_dim, lr):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lr = lr

        self.W1 = np.random.normal(0, 0.01, (1, hidden_dim))
        self.W1_bias = np.zeros(hidden_dim)
        self.W2 = np.random.normal(0, 0.01, (hidden_dim, 1))
        self.W2_bias = np.zeros(1)

        self.ys = []
        self.zs = []
        self.input = None

    def __call__(self, X):
        self.ys = []
        self.zs = []
        self.input = None

        assert X.ndim == 2 and X.shape[1] == 1
        y1 = X @ self.W1 + self.W1_bias
        z1 = relu(y1)
        y2 = z1 @ self.W2 + self.W2_bias
        z2 = sigmoid(y2)

        self.input = X
        self.ys.append(y1)
        self.ys.append(y2)
        self.zs.append(z1)
        self.zs.append(z2)

        return z2

    def backward(self, dz2):
        assert self.input is not None

        dy2 = sigmoid(self.ys[1]) * (1 - sigmoid(self.ys[1])) * dz2

        dW2 = self.zs[0].T @ dy2
        dW2_bias = dy2.T.sum(axis=-1)

        dz1 = dy2 @ self.W2.T
        dy1 = (self.ys[0] > 0).astype(float) * dz1
        dW1 = self.input.T @ dy1
        dW1_bias = dy1.T.sum(axis=-1)
        dx = dy1 @ self.W1.T

        return (dW1, dW1_bias, dW2, dW2_bias), dx

    def step(self, dW1, dW1_bias, dW2, dW2_bias):
        self.W1 = self.W1 - self.lr * dW1
        self.W1_bias = self.W1_bias - self.lr * dW1_bias
        self.W2 = self.W2 - self.lr * dW2
        self.W2_bias = self.W2_bias - self.lr * dW2_bias


class Generator:
    def __init__(self, latent_dim, hidden_dim, lr):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.lr = lr

        self.W1 = np.random.normal(0, 0.01, (latent_dim, hidden_dim))
        self.W1_bias = np.zeros(hidden_dim)
        self.W2 = np.random.normal(0, 0.01, (hidden_dim, 1))
        self.W2_bias = np.zeros(1)

        self.ys = []
        self.zs = []
        self.input = None

    def __call__(self, X):
        latent_dim = self.latent_dim
        self.ys = []
        self.zs = []
        self.input = None

        assert X.ndim == 2 and X.shape[1] == latent_dim
        y1 = X @ self.W1 + self.W1_bias
        z1 = relu(y1)
        y2 = z1 @ self.W2 + self.W2_bias

        self.input = X
        self.ys.append(y1)
        self.ys.append(y2)
        self.zs.append(z1)

        return y2

    def backward(self, dy2):
        assert self.input is not None

        dW2 = self.zs[0].T @ dy2
        dW2_bias = dy2.T.sum(axis=-1)

        dz1 = dy2 @ self.W2.T
        dy1 = (self.ys[0] > 0).astype(float) * dz1
        dW1 = self.input.T @ dy1
        dW1_bias = dy1.T.sum(axis=-1)

        return dW1, dW1_bias, dW2, dW2_bias

    def step(self, dW1, dW1_bias, dW2, dW2_bias):
        self.W1 = self.W1 - self.lr * dW1
        self.W1_bias = self.W1_bias - self.lr * dW1_bias
        self.W2 = self.W2 - self.lr * dW2
        self.W2_bias = self.W2_bias - self.lr * dW2_bias


def train_gan(
    mean_real: float,
    std_real: float,
    latent_dim: int = 1,
    hidden_dim: int = 16,
    learning_rate: float = 0.001,
    epochs: int = 5000,
    batch_size: int = 128,
    seed: int = 42,
):
    """
    Train a simple GAN to learn a 1D Gaussian distribution.

    Args:
        mean_real: Mean of the target Gaussian
        std_real: Std of the target Gaussian
        latent_dim: Dimension of the noise input to the generator
        hidden_dim: Hidden layer size for both networks
        learning_rate: Learning rate for gradient descent
        epochs: Number of training epochs
        batch_size: Training batch size
        seed: Random seed for reproducibility

    Returns:
        gen_forward: A function that takes z and returns generated samples
    """
    np.random.seed(seed)

    G = Generator(latent_dim, hidden_dim, learning_rate)
    D = Discriminator(hidden_dim, learning_rate)

    for epoch in range(epochs):
        # The discriminator makes a first prediction
        x_real = np.random.normal(mean_real, std_real, (batch_size, 1))
        z = np.random.normal(0, 1, (batch_size, latent_dim))

        pred_real = D(x_real)
        grads_real, _ = D.backward(-1 / (batch_size * pred_real))

        x_fake = G(z)
        pred_fake = D(x_fake)
        grads_fake, _ = D.backward(1 / (batch_size * (1 - pred_fake)))

        D.step(*[a + b for a, b in zip(grads_real, grads_fake)])

        # The generator improves by trying to fool the discriminator
        z = np.random.normal(0, 1, (batch_size, latent_dim))
        x_fake = G(z)
        pred_fake = D(x_fake)
        (_, dx) = D.backward(-1 / (batch_size * pred_fake))
        G.step(*G.backward(dx))

    def gen_forward(z: np.ndarray):
        x_gen = G(z)
        return x_gen, G.zs[0], G.ys[0]

    return gen_forward
