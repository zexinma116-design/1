"""
模型模块初始化文件
按照规范，将核心模型类暴露在包级别，方便外部调用
"""

# 从当前目录下的 base_model.py 导入基类
from .base_model import BaseModel

# 从具体的实现文件导入你的模型类
# 如果你使用的是 MLP 模型实现：
from models.churn_model import ChurnMLP

# 如果你后续增加了其他模型（如 CNN），也在这里添加导出
# from .cnn_model import ChurnCNN

# 定义 __all__ 变量，规范导出内容
__all__ = ['BaseModel', 'ChurnMLP']