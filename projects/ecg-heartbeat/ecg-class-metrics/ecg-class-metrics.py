import torch

def per_class_metrics(predicted: torch.Tensor, truth: torch.Tensor, num_classes: int) -> dict:
    """
    Returns {"confusion", "sensitivity", "precision"} as Python lists.
    """
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    
    if truth.numel() > 0:
        t_idx = truth.reshape(-1).to(torch.long)
        p_idx = predicted.reshape(-1).to(torch.long)
        ones = torch.ones_like(t_idx, dtype=torch.int64)
        confusion.index_put_((t_idx, p_idx), ones, accumulate=True)
        
    hits = torch.diag(confusion).to(torch.float64)
    row_sums = confusion.sum(dim=1).to(torch.float64)
    col_sums = confusion.sum(dim=0).to(torch.float64)
    
    sensitivity = torch.where(row_sums > 0, hits / row_sums, torch.zeros_like(hits))
    precision = torch.where(col_sums > 0, hits / col_sums, torch.zeros_like(hits))
    
    return {
        "confusion": confusion.tolist(),
        "sensitivity": sensitivity.tolist(),
        "precision": precision.tolist(),
    }