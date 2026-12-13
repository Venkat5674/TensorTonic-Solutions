import numpy as np

def minmax_scale(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(X, dtype = float)

    x_min = np.min(x, axis=axis, keepdims=True)
    x_max = np.max(x, axis = axis, keepdims=True)

    data_range = x_max - x_min
    safe_denom = np.where(data_range > eps, data_range, 1.0)

    scaled = (x - x_min) / safe_denom
    result = np.where(data_range > eps, scaled, 0.0)

    return result
    