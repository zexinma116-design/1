import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple


class ChurnDataset(Dataset):
    """电信客户流失自定义数据集类"""
    def __init__(self,features: np.ndarray,labels: np.ndarray):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]
