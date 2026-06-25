import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Any, Dict

class BaseModel(nn.Module, ABC):
    """所有模型的基类"""
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass

    def save(self, path: str):
        """【关键纠正】以字典格式保存权重和配置"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': self.config
        }, path)

    @classmethod
    def load(cls, path: str):
        """【关键纠正】从字典格式加载模型"""
        checkpoint = torch.load(path)
        # 自动提取配置初始化模型，再加载权重
        model = cls(checkpoint['config'])
        model.load_state_dict(checkpoint['model_state_dict'])
        return model