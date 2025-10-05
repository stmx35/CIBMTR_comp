import torch
import torch.nn as nn


class TukeyBiweightLoss(nn.Module):
    def __init__(self, c: float = 4.685) -> None:
        super().__init__()
        self.c = c

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        error = y_true - y_pred
        scaled_error = error / self.c
        condition = torch.abs(scaled_error) < 1
        loss = torch.where(condition, (self.c ** 2 / 6) * (1 - (1 - scaled_error ** 2) ** 3), self.c ** 2 / 6)
        return loss
