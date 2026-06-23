import torch
from typing import Dict

def get_parameter_number(model: torch.nn.Module) -> Dict[str, int]:
    """统计模型参数量 [6]"""
    total_num = sum(p.numel() for p in model.parameters())
    trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'Total': total_num, 'Trainable': trainable_num}

def select_device() -> torch.device:
    """自动选择运行设备 (GPU 或 CPU)"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")