import numpy as np

def auc(fpr: list, tpr: list) -> float:
    """
    Returns the area as a float.
    """
    fpr_arr = np.asarray(fpr, dtype=float)
    tpr_arr = np.asarray(tpr, dtype=float)

    widths = np.diff(fpr_arr)
    heights = 0.5 * (tpr_arr[:-1] + tpr_arr[1:])

    return float(np.sum(widths * heights))