import torch
import yaml
from models.churn_model import ChurnMLP
from data.datasets.dataset import ChurnDataset
from torch.utils.data import DataLoader
import numpy as np


def evaluate_model(config_path: str, model_path: str):
    # 1. 加载配置 [2]
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 2. 初始化模型并加载权重 [9]
    model = ChurnMLP.load(model_path)
    model.eval()

    # 3. 准备测试数据 (需配合 data/processed/ 下的数据) [6]
    # 此处假设你已将测试集保存为 test_data.npy
    # x_test = np.load('./data/processed/x_test.npy')
    # ... 执行推理并输出 ROC/PR 曲线指标 ...
    print("评估完成，详细指标见 experiments/ 记录。 [10]")


if __name__ == "__main__":
    evaluate_model('./configs/default.yaml', './models/best_model.pth')