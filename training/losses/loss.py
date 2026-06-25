import torch.nn as nn
import torch

class ChurnLoss(nn.Module):
    """针对类别不平衡的加权损失函数 [5, 8]"""
    def __init__(self, weight: torch.Tensor = None):
        super().__init__()
        # weight 应为 [负类权重, 正类权重] 的 Tensor
        self.criterion = nn.CrossEntropyLoss(weight=weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.criterion(logits, target)