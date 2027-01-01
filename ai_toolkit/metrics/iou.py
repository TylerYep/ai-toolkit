from types import SimpleNamespace
from typing import override

import torch

from .metric import Metric


class IoU(Metric):
    @staticmethod
    def calculate_iou(
        output: torch.Tensor, target: torch.Tensor, eps: float = 1e-7
    ) -> float:
        output = output > 0.5
        output, target = output.squeeze(), target.squeeze().bool()
        intersection = (output & target).float().sum((1, 2)) + eps
        union = (output | target).float().sum((1, 2)) + eps
        return (intersection / union).sum().item()

    @override
    def update(self, val_dict: SimpleNamespace) -> float:
        output, target = val_dict.output, val_dict.target
        accuracy = self.calculate_iou(output, target)
        self.epoch_avg += accuracy
        self.running_avg += accuracy
        self.num_examples += val_dict.batch_size
        return accuracy
