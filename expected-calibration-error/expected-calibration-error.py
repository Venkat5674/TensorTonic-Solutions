def expected_calibration_error(y_true: list, y_pred: list, n_bins: int) -> float:
    """
    Returns the calibration error as a float.
    """
    n = len(y_true)
    bin_targets = [0.0] * n_bins
    bin_probs = [0.0] * n_bins
    bin_counts = [0] * n_bins

    for y, p in zip(y_true, y_pred):
        bin_idx = min(int(p * n_bins), n_bins - 1)
        bin_targets[bin_idx] += y
        bin_probs[bin_idx] += p
        bin_counts[bin_idx] += 1

    ece = 0.0
    for m in range(n_bins):
        count = bin_counts[m]
        if count > 0:
            acc = bin_targets[m] / count
            conf = bin_probs[m] / count
            ece += (count / n) * abs(acc - conf)

    return float(ece)