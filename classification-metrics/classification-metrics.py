import numpy as np


def classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    average: str = "micro",
    pos_label: int = 1,
) -> dict:
  """
    Returns a dictionary containing accuracy, precision, recall, and f1.
    Rounding to six decimals is optional.
    """
  y_true_arr = np.asarray(y_true)
  y_pred_arr = np.asarray(y_pred)

  accuracy = float(np.mean(y_true_arr == y_pred_arr))

  def safe_div(num: float, den: float) -> float:
    return float(num / den) if den != 0 else 0.0

  def prf_from_counts(
      tp: float, fp: float, fn: float
  ) -> tuple[float, float, float]:
    p = safe_div(tp, tp + fp)
    r = safe_div(tp, tp + fn)
    f1 = safe_div(2 * p * r, p + r)
    return p, r, f1

  if average == "binary":
    tp = int(np.sum((y_true_arr == pos_label) & (y_pred_arr == pos_label)))
    fp = int(np.sum((y_true_arr != pos_label) & (y_pred_arr == pos_label)))
    fn = int(np.sum((y_true_arr == pos_label) & (y_pred_arr != pos_label)))
    precision, recall, f1 = prf_from_counts(tp, fp, fn)
  else:
    classes = np.unique(np.concatenate([y_true_arr, y_pred_arr]))
    tps, fps, fns, supports = [], [], [], []
    precisions, recalls, f1s = [], [], []

    for c in classes:
      tp = int(np.sum((y_true_arr == c) & (y_pred_arr == c)))
      fp = int(np.sum((y_true_arr != c) & (y_pred_arr == c)))
      fn = int(np.sum((y_true_arr == c) & (y_pred_arr != c)))
      support = tp + fn

      tps.append(tp)
      fps.append(fp)
      fns.append(fn)
      supports.append(support)

      p, r, f = prf_from_counts(tp, fp, fn)
      precisions.append(p)
      recalls.append(r)
      f1s.append(f)

    if average == "micro":
      precision, recall, f1 = prf_from_counts(sum(tps), sum(fps), sum(fns))
    elif average == "macro":
      precision = float(np.mean(precisions))
      recall = float(np.mean(recalls))
      f1 = float(np.mean(f1s))
    elif average == "weighted":
      total_support = sum(supports)
      precision = safe_div(
          sum(p * s for p, s in zip(precisions, supports)), total_support
      )
      recall = safe_div(
          sum(r * s for r, s in zip(recalls, supports)), total_support
      )
      f1 = safe_div(sum(f * s for f, s in zip(f1s, supports)), total_support)
    else:
      raise ValueError(f"Unsupported average mode: {average}")

  return {
      "accuracy": accuracy,
      "precision": precision,
      "recall": recall,
      "f1": f1,
  }