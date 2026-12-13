import numpy as np

def batch_generator(X: list, y: list, batch_size: int, seed: int = 42, drop_last: bool = False):
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    rng = np.random.default_rng(seed)
    indices = np.arange(len(X_arr))
    rng.shuffle(indices)

    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start:start + batch_size]
        if drop_last and len(batch_idx) < batch_size:
            break
        yield (X_arr[batch_idx], y_arr[batch_idx])