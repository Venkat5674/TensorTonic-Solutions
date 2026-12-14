import math

def log_loss(y_true: list, y_pred: list, eps: float = 1e-15) -> list:
    """
    Returns a list of loss values.
    """
    losses = []

    for y,p in zip(y_true, y_pred):
        p_hat = max(eps, min(1.0 - eps, p))
        loss = -(y*math.log(p_hat)+(1 - y) * math.log(1.0 - p_hat))
        losses.append(float(loss) if loss != 0.0 else 0.0)
    return losses