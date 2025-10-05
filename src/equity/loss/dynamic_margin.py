import torch


def calc_dynamic_margin(pred_left: torch.Tensor, pred_right: torch.Tensor, margin: float = 0.15) -> torch.Tensor:
    """
    How: Calculate dynamic margin for each sample
    Args:
        y_pred: predicted value
        y_true: true value
        margin: initial margin value
    """
    score_diff = (pred_left - pred_right).abs()
    return torch.clamp(margin / (1 + score_diff), min=0.1)
