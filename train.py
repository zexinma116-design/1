import yaml
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from models.churn_model import ChurnMLP
from utils.data_utils import prepare_loaders
from training.trainers.trainers import ChurnTrainer


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True  # [10]


if __name__ == "__main__":
    with open('./configs/default.yaml', 'r') as f:
        config = yaml.safe_load(f)

    set_seed(config['training']['random_seed'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载数据并转换为 Tensor
    X_train, X_test, y_train, y_test = prepare_loaders(config)
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=config['data']['batch_size'], shuffle=True)

    # 初始化模型与训练器
    model = ChurnMLP(config).to(device)
    trainer = ChurnTrainer(model, train_loader, None, config, device)

    trainer.train()
    model.save('./models/best_model.pth')  # [6]
    print("模型训练完成并已保存。")