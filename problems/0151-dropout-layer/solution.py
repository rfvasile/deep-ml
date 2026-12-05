import numpy as np


class DropoutLayer:
    def __init__(self, p: float):
        """Initialize the dropout layer.

        Attributes to set:
            self.p: the dropout rate
            self.mask: stores the dropout mask (initially None)
        """

        if p < 0 or p >= 1.0:
            raise ValueError()

        self.p = p
        self.mask = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        """Forward pass of the dropout layer.

        Generate a new mask on each training forward pass and store it in self.mask.
        """
        if training:
            dropout = np.random.binomial(1, 1 - self.p, x.shape)
            self.mask = dropout

            # The division by (1-p) ensures that the distribution expected
            # by the next layer doesn't change w.r.t. training vs inference
            x = x * self.mask / (1 - self.p)
            return x
        else:
            return x

    def backward(self, grad: np.ndarray) -> np.ndarray:
        """Backward pass of the dropout layer.

        Use the stored self.mask from the most recent forward pass.
        """
        if self.mask is None:
            raise ValueError()

        return grad * self.mask / (1 - self.p)
