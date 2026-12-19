import numpy as np


def stratified_split(
    X: list, y: list, test_size: float = 0.2, seed: int = 42
) -> dict:
  """
    Returns a dictionary with X_train, X_test, y_train, and y_test.
    """
  X_arr = np.asarray(X)
  y_arr = np.asarray(y)
  rng = np.random.default_rng(seed)

  train_parts = []
  test_parts = []

  for label in np.unique(y_arr):
    idx = np.flatnonzero(y_arr == label)
    n_c = len(idx)
    n_test = int(round(n_c * test_size))
    if n_c > 1:
      n_test = min(n_test, n_c - 1)

    shuffled = rng.permutation(idx)
    test_parts.append(shuffled[:n_test])
    train_parts.append(shuffled[n_test:])

  train_idx = (
      np.sort(np.concatenate(train_parts))
      if train_parts
      else np.array([], dtype=int)
  )
  test_idx = (
      np.sort(np.concatenate(test_parts))
      if test_parts
      else np.array([], dtype=int)
  )

  return {
      "X_train": X_arr[train_idx],
      "X_test": X_arr[test_idx],
      "y_train": y_arr[train_idx],
      "y_test": y_arr[test_idx],
  }