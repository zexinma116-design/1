import os
import sys
import yaml
import torch
import pandas as pd
from utils.data_utils import preprocess_telco_data
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import roc_curve, auc

# 将项目根目录加入路径，解决 ModuleNotFoundError
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.churn_model import ChurnMLP
from utils.data_utils import prepare_loaders


def plot_shap_importance(model, x_test, feature_names, save_path='./docs/shap_summary.png'):
    """生成 SHAP 解释图"""
    model.eval()
    # 为提高速度，取前50个样本作为背景，前100个样本进行解释
    background = torch.tensor(x_test[:50]).float()
    test_samples = torch.tensor(x_test[:100]).float()

    def model_predict(data):
        with torch.no_grad():
            return torch.softmax(model(torch.tensor(data).float()), dim=1).numpy()

    explainer = shap.KernelExplainer(model_predict, background.numpy())
    shap_values = explainer.shap_values(test_samples.numpy())

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, test_samples.numpy(), feature_names=feature_names, show=False)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()


def plot_roc_curve(fpr, tpr, roc_auc, save_path='./docs/roc_curve.png'):
    """绘制 ROC 曲线"""
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([4], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig(save_path)
    plt.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/default.yaml')
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 1. 加载数据
    _, X_test, _, y_test = prepare_loaders(config)

    # 加载原始 CSV 并执行与训练时完全一致的预处理 [2, 3]
    raw_df = pd.read_csv(config['data']['raw_path'])
    df_processed = preprocess_telco_data(raw_df)  # [1]

    # 移除目标列 'Churn'，剩下的列名就是模型输入的特征名称 [1, 3]
    feature_names = df_processed.drop('Churn', axis=1).columns.tolist()
    model = ChurnMLP.load('./models/best_model.pth')
    print(f"正在使用 {len(feature_names)} 个业务特征生成 SHAP 图...")
    plot_shap_importance(model, X_test, feature_names)
    print("正在生成 ROC 曲线...")
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(X_test).float()), dim=1)[:, 1].numpy()
    fpr, tpr, _ = roc_curve(y_test, probs)
    plot_roc_curve(fpr, tpr, auc(fpr, tpr))
    print("可视化完成，请查看 ./docs 文件夹")