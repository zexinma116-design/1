import logging
from tqdm import tqdm
import torch

class ChurnTrainer:
    """训练器类"""
    def __init__(self,model,train_loader,val_loader,device,config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
        self.criterion = torch.nn.CrossEntropyLoss()
        self.logger = logging.getLogger(__name__)

    def train(self):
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