import torch


def cox_ph_loss(
        risk_scores: torch.Tensor,
        survival_times: torch.Tensor,
        events: torch.Tensor,
)-> torch.Tensor:
    """
    How: Cox Proportional Hazard Loss
    Args:
        risk_scores: predicted risk scores
        survival_times: survival times
        events: event indicators
    """
    # sort by risk_scores
    order = torch.argsort(survival_times, descending=True)
    risk_scores = risk_scores[order]
    events = events[order]

    exp_scores = torch.exp(risk_scores)
    cumsum_exp_scores = torch.cumsum(exp_scores, dim=0)
    log_likelihood = risk_scores - torch.log(cumsum_exp_scores)
    loss:torch.Tensor = -torch.sum(log_likelihood * events) / events.sum()

    return loss
