import numpy as np

def rmsprop_step(
    w: list,
    g: list,
    s: list,
    lr: float = 0.001,
    beta: float = 0.9,
    eps: float = 1e-8,
) -> tuple[list, list]:
    """
    Returns (new_w, new_s) with the same shapes as the inputs.
    """
    # Write code here
    new_w = np.asarray(w, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    new_s = np.asarray(s, dtype=np.float64)

    new_s = beta * new_s + (1 - beta) * g ** 2

    new_w = new_w - lr * g / np.sqrt(new_s + eps)


    return (new_w, new_s)
    