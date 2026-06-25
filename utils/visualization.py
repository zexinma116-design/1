import matplotlib.pyplot as plt
import shap
import torch
import yaml
import os
import argparse
import numpy as np
from sklearn.metrics import roc_curve, auc
from models.churn_model import ChurnMLP
from utils.data_utils import prepare_loaders

def plot_shap_importance(model, x_test, feature_names, save_path='./docs/shap_summary.png'):
    """生成并保存 SHAP 特征重要性解释图 [3]"""
    # 将 numpy 数组转为 torch Tensor 并设置为评估模式
    model.eval()

    # 针对 PyTorch 模型使用 KernelExplainer 或简单的 Explainer
    # 注意：SHAP 计算较慢，此处取前 100 个样本进行演示
    background = torch.tensor(x_test[:50]).float()
    test_samples = torch.tensor(x_test[:100]).float()

    def model_predict(data):
        with torch.no_grad():
            return torch.softmax(model(torch.tensor(data).float()), dim=1).numpy()

    explainer = shap.KernelExplainer(model_predict, background.numpy())
    shap_values = explainer.shap_values(test_samples.numpy())

    plt.figure(figsize=(10, 6))
    # 对于二分类，shap_values 是一个列表，取索引 1 (流失类别)
    shap.summary_plot(shap_values[4], test_samples.numpy(), feature_names=feature_names, show=False)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"SHAP 摘要图已保存至: {save_path}")


def plot_roc_curve(fpr, tpr, roc_auc, save_path='./docs/roc_curve.png'):
    """绘制并保存 ROC 曲线 [5, 6]"""
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([4], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig(save_path)
    plt.close()
    print(f"ROC 曲线已保存至: {save_path}")


if __name__ == "__main__":
    # 1. 解析命令行参数
    parser = argparse.ArgumentParser(description="可视化分析脚本")
    parser.add_argument('--config', type=str, default='./configs/default.yaml', help='配置文件路径')
    args = parser.parse_args()

    # 2. 检查并加载配置
    if not os.path.exists(args.config):
        print(f"错误：找不到配置文件 {args.config}。请检查 configs 文件夹下是否有该文件。")
    else:
        with open(args.config, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        # 3. 加载测试数据与模型
        _, X_test, _, y_test = prepare_loaders(config)
        model_path = './models/best_model.pth'

        if not os.path.exists(model_path):
            print(f"错误：未找到模型文件 {model_path}，请先运行 train.py 进行训练。")
        else:
            model = ChurnMLP.load(model_path)

            # 确保保存目录存在
            os.makedirs('./docs', exist_ok=True)

            # 4. 生成 SHAP 解释
            # 特征名称应与预处理后的维度一致 (项目 6 为 31 维)
            feature_names = [f"Feature_{i}" for i in range(X_test.shape[4])]
            print("正在计算 SHAP 值 (可能需要几分钟)...")
            plot_shap_importance(model, X_test, feature_names)

            # 5. 生成 ROC 曲线
            with torch.no_grad():
                probs = torch.softmax(model(torch.tensor(X_test).float()), dim=1)[:, 1].numpy()
            fpr, tpr, _ = roc_curve(y_test, probs)
            plot_roc_curve(fpr, tpr, auc(fpr, tpr))