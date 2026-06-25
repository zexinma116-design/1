import torch
import yaml
import numpy as np
from models.churn_model import ChurnMLP
from torch.utils.data import DataLoader


def evaluate_model(config_path: str, model_path: str):
    # 1. 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 2. 加载模型 (第 15 行)
    # 【修正】确保此行前面只有 4 个空格，与上面的 with 对齐
    model = ChurnMLP.load(model_path)
    model.eval()

    # 后续评估逻辑...
    print("模型加载成功，开始评估...")


if __name__ == "__main__":
    evaluate_model('./configs/default.yaml', './models/best_model.pth')
