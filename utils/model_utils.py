<<<<<<< Updated upstream
=======
import torch
from typing import Dict
import json
import os

class ExperimentLogger:
    """实验日志记录器，负责生成 config.json 和 metrics.json [7]"""
    def __init__(self, experiment_dir: str):
        self.experiment_dir = experiment_dir
        if not os.path.exists(experiment_dir):
            os.makedirs(experiment_dir)
        self.metrics = {}

    def log_config(self, config: dict):
        """记录配置到 config.json"""
        with open(f'{self.experiment_dir}/config.json', 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    def log_metrics(self, epoch: int, metrics: dict):
        """记录每轮指标到 metrics.json"""
        self.metrics[epoch] = metrics
        with open(f'{self.experiment_dir}/metrics.json', 'w', encoding='utf-8') as f:
            json.dump(self.metrics, f, indent=2)

def get_parameter_number(model: torch.nn.Module) -> Dict[str, int]:
    """统计模型参数量 [6]"""
    total_num = sum(p.numel() for p in model.parameters())
    trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'Total': total_num, 'Trainable': trainable_num}

def select_device() -> torch.device:
    """自动选择运行设备 (GPU 或 CPU)"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
>>>>>>> Stashed changes
