import numpy as np


def bag_of_words_vector(tokens: list, vocab: list) -> np.ndarray:
  """
    Returns a NumPy array with length len(vocab).
    """
  word_to_idx = {word: idx for idx, word in enumerate(vocab)}
  counts = [0] * len(vocab)

  for token in tokens:
    if token in word_to_idx:
      counts[word_to_idx[token]] += 1

  return np.array(counts, dtype=int)