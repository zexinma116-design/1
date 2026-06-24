import logging
from tqdm import tqdm
import torch

class ChurnTrainer:
<<<<<<< Updated upstream
    """训练器类"""
    def __init__(self,model,train_loader,val_loader,device,config):
=======
    """执行电信流失模型的完整训练逻辑 [7]"""

    def __init__(self, model, train_loader, val_loader, device, config,logger=None):
>>>>>>> Stashed changes
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
        self.criterion = torch.nn.CrossEntropyLoss()
<<<<<<< Updated upstream
=======
        self._setup_logging()
        self.logger_tool = logger  # 接收记录器

    def _setup_logging(self):
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
>>>>>>> Stashed changes
        self.logger = logging.getLogger(__name__)

    def train(self):
<<<<<<< Updated upstream
        """训练一个epoch"""
        self.logger.info("电信流失预测模型开始训练...")
        for epoch in range(self.config['training']['epochs']):
            self.model.train()
            total_loss = 0
            for data, target in tqdm(self.train_loader, desc=f"Epoch {epoch}"):
                data, target = data.to(self.device).float(), target.to(self.device).long()
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
            # 此处应调用 validate() 并记录指标到 experiments/
=======
        self.logger.info("开始训练...")
        best_acc = 0.0

        for epoch in range(self.config['training']['epochs']):
            train_loss = self.train_epoch()
            val_loss, val_acc = self.validate()

            self.logger.info(
                f"Epoch {epoch + 1:03d}: "
                f"Train Loss: {train_loss:.4f}, "
                f"Val Loss: {val_loss:.4f}, "
                f"Val Acc: {val_acc:.2f}%"
            )

            # 记录日志 (如果集成了记录器)
            if hasattr(self, 'logger_tool') and self.logger_tool:
                self.logger_tool.log_metrics(epoch + 1, {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc
                })

            # 现在这里就不会报错了
            if val_acc > best_acc:
                best_acc = val_acc
                self.model.save('./models/best_model.pth')
                self.logger.info(f"新的最佳模型已保存，准确率: {val_acc:.2f}%")
>>>>>>> Stashed changes
