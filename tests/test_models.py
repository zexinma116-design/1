import torch
import pytest
import yaml
from models.churn_model import ChurnMLP

def test_model_forward():
    """测试模型前向传播维度"""
    # 模拟一个简单的配置
    config = {
        'model': {
            'input_dim': 45,
            'num_classes': 2
        }
    }
    model = ChurnMLP(config)
    dummy_input = torch.randn(8, 45)  # 8个样本
    output = model(dummy_input)

    # 检查输出维度是否为 [Batch, Classes]
    assert output.shape == (8, 2)

def test_config_loading():
    """测试 YAML 配置读取"""
    with open('./configs/default.yaml', 'r', encoding='utf-8') as f: # 添加 encoding='utf-8'
        config = yaml.safe_load(f)
    assert 'data' in config
    assert 'training' in config