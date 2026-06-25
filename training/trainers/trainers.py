import logging
from tqdm import tqdm
import torch
from typing import Tuple, Dict, Any

class ChurnTrainer:
    def __init__(self, model, train_loader, val_loader, device, config, logger_tool=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config
        self.logger_tool = logger_tool

        # 1. 设置标准日志格式 [3]
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

        self.optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
        self.criterion = torch.nn.CrossEntropyLoss()

    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        # 2. 使用 tqdm 生成进度条 [4]
        pbar = tqdm(self.train_loader, desc="Training")
        for data, target in pbar:
            data, target = data.to(self.device).float(), target.to(self.device).long()
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            # 动态更新进度条后缀 [4]
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        return total_loss / len(self.train_loader)

    def validate(self) -> Tuple[float, float]:
        """
        验证模型在验证集上的性能 [1]
        返回: (平均损失, 准确率)
        """
        self.model.eval()  # 设置模型为评估模式
        total_loss = 0.0
        correct = 0

        with torch.no_grad():  # 验证阶段不计算梯度
            # 使用 tqdm 显示验证进度 [1]
            for data, target in tqdm(self.val_loader, desc="Validation"):
                data, target = data.to(self.device).float(), target.to(self.device).long()
                output = self.model(data)

                # 计算验证损失
                total_loss += self.criterion(output, target).item()

                # 统计正确预测数
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()

        # 计算平均指标
        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / len(self.val_loader.dataset)
        return avg_loss, accuracy

    def train(self):
        self.logger.info("开始训练流程...")
        best_acc = 0.0  # [修正] 必须初始化，防止 UnboundLocalError [9]

        for epoch in range(self.config['training']['epochs']):
            train_loss = self.train_epoch()
            val_loss, val_acc = self.validate()

            # [修正] 按照规范要求的清晰格式输出 [10]
            self.logger.info(
                f"Epoch {epoch + 1:03d}: Train Loss: {train_loss:.4f}, Val Acc: {val_acc:.2f}%"
            )

            if val_acc > best_acc:
                best_acc = val_acc
                self.model.save('./models/best_model.pth')
                self.logger.info(f"新的最佳模型已保存，准确率: {val_acc:.2f}%")