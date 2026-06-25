import yaml
import torch
import argparse
from torch.utils.data import DataLoader, TensorDataset
from utils.data_utils import prepare_loaders
from models.churn_model import ChurnMLP
from training.trainers.trainers import ChurnTrainer
from utils.model_utils import ExperimentLogger, select_device

if __name__ == "__main__":
    # 1. 加载配置（修正：强制 utf-8）[对话历史]
    # 【新增】解析命令行参数
    parser = argparse.ArgumentParser(description="电信流失预测训练脚本")
    parser.add_argument('--config', type=str, default='./configs/default.yaml', help='配置文件路径')
    args = parser.parse_args()

    # 【修改】使用 args.config 代替硬编码的字符串路径
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    print(f"成功加载配置文件: {args.config}")  # 打印一下以确保正确

    device = select_device()

    # 2. 准备数据
    X_train, X_test, y_train, y_test = prepare_loaders(config)

    # 修正：确保 input_dim 在实例化模型前同步，防止维度不匹配 [对话历史]
    config['model']['input_dim'] = X_train.shape[1]
    print(f"检测到特征维度: {config['model']['input_dim']}")

    # 3. 创建加载器
    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    val_ds = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))

    train_loader = DataLoader(train_ds, batch_size=config['data']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config['data']['batch_size'])

    # 4. 初始化
    model = ChurnMLP(config).to(device)
    logger = ExperimentLogger(config['logging']['log_dir'])
    logger.log_config(config)

    trainer = ChurnTrainer(model, train_loader, val_loader, device, config, logger)
    trainer.train()
