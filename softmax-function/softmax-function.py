import numpy as np

def softmax(x: list) -> np.ndarray:
    x_arr = np.asarray(x, dtype=float)
    shifted = x_arr - np.max(x_arr, axis=-1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=-1, keepdims=True)