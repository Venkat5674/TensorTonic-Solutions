def f1_micro(y_true: list[int], y_pred: list[int]) -> float:
    """
    Returns the micro-averaged F1 score as a Python float. Rounding to four decimals is optional.
    """
    # Write code here
    tp = sum(actual == predicted for actual, predicted in zip(y_true, y_pred))
    fp = len(y_true) - tp
    fn = len(y_true) - tp
    return float((2 * tp) / (2 * tp + fp + fn))
   