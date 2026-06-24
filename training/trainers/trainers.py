import logging
from tqdm import tqdm
import torch
from typing import Tuple, Dict, Any


class ChurnTrainer:
    """执行电信流失模型的完整训练逻辑 [7]"""

    def __init__(self, model, train_loader, val_loader, device, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
        self.criterion = torch.nn.CrossEntropyLoss()
        self._setup_logging()

    def _setup_logging(self):
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger(__name__)

    def train_epoch(self) -> float:
        """训练一个轮次 [8]"""
        self.model.train()
        total_loss = 0.0
        for data, target in tqdm(self.train_loader, desc="Training"):
            data, target = data.to(self.device).float(), target.to(self.device).long()
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self.train_loader)

    def validate(self) -> Tuple[float, float]:
        """验证模型准确率 [9]"""
        self.model.eval()
        val_loss, correct = 0.0, 0
        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device).float(), target.to(self.device).long()
                output = self.model(data)
                val_loss += self.criterion(output, target).item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
        acc = 100. * correct / len(self.val_loader.dataset)
        return val_loss / len(self.val_loader), acc

    def train(self):
        """完整的训练流程 [10]"""
        best_acc = 0.0
        for epoch in range(self.config['training']['epochs']):
            train_loss = self.train_epoch()
            val_loss, val_acc = self.validate()
            self.logger.info(f"Epoch {epoch + 1}: Train Loss {train_loss:.4f}, Val Acc {val_acc:.2f}%")

            if val_acc > best_acc:
                best_acc = val_acc
                self.model.save('./models/best_model.pth')  # 保存最佳模型 [4]