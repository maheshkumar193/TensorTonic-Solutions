import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """

    #number of examples: m
    #number of features: n
    m, n = X.shape

    W = np.zeros((1, n))
    b = 0.0

    X_ = X.T # array of shape (n, m)
    y_ = y.reshape(1, m) # array of shape (1, m)

    # Write code here
    for step in range(steps):
        Z = np.dot(W, X_) + b # shape is (1, m)
        A = _sigmoid(Z)

        dZ = A - y_

        dW = np.dot(dZ, X_.T) / m
        db = np.sum(dZ) / m

        W = W - lr * dW
        b = b - lr * db

    return (W.ravel(), b)