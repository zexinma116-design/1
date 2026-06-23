import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from models.base_model import BaseModel

class ChurnMLP(BaseModel):

    def __init__(self, config):
        super().__init__(config)
        self.net = nn.Sequential(
            nn.Linear(config['model']['input_dim'], 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, config['model']['num_classes'])
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)