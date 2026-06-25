import torch
import torch.nn as nn
from abc import ABC, abstractmethod


class BaseModel(nn.Module, ABC):

    def __init__(self, config):
        super().__init__()
        self.config = config

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播必须由子类实现"""
        pass

    def save(self, path: str):
        """保存模型"""
        torch.save({
            'state_dict': self.state_dict(),
            'config': self.config
        }, path)
