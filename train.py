<<<<<<< Updated upstream
=======
import yaml
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from models.churn_model import ChurnMLP
from utils.data_utils import prepare_loaders
from training.trainers.trainers import ChurnTrainer
from utils.model_utils import ExperimentLogger

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True  # [10]


if __name__ == "__main__":
    # 第一步：必须先读取并定义 config 变量
    config_path = './configs/default.yaml'
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)  # 这里完成了 config 的定义

    # 第二步：设置随机种子（确保实验可复现） [3]
    set_seed(config['training']['random_seed'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_dir = config['logging']['log_dir']
    logger = ExperimentLogger(log_dir)
    logger.log_config(config)  # 这一步会生成 config.json
    # 第三步：现在才能把定义好的 config 传给数据加载器
    X_train, X_test, y_train, y_test = prepare_loaders(config)
    print(f"训练集维度: {X_train.shape}, 测试集维度: {X_test.shape}")

    # 2. 创建训练集 Dataset 和 Loader
    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    train_loader = DataLoader(train_ds, batch_size=config['data']['batch_size'], shuffle=True)

    # 3. 【新增】创建验证集（测试集） Dataset 和 Loader
    val_ds = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long)
    )
    val_loader = DataLoader(val_ds, batch_size=config['data']['batch_size'], shuffle=False)

    # 4. 初始化模型
    model = ChurnMLP(config).to(device)

    # 5. 【修正】将 val_loader 传递给训练器，而不是传 None
    trainer = ChurnTrainer(model, train_loader, val_loader, device, config, logger)
    trainer.train()
    model.save('./models/best_model.pth')  # [6]
    print("模型训练完成并已保存。")
>>>>>>> Stashed changes
