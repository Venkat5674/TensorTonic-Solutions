import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    
    # Write code here
    arr = np.asarray(X, dtype=np.float64)
    mean = np.mean(arr, axis=axis, keepdims=True)
    std = np.std(arr, axis=axis, keepdims=True)

    valid = std > eps
    safe_std = np.where(valid, std, 1.0)

    return np.where(valid, (arr-mean) / safe_std, 0.0)